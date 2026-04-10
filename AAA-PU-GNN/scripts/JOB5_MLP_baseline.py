"""
JOB 5 — Feature-only MLP Baseline (no graph structure)
Answers: Editor comment 5 (baseline comparisons) and Editor comment 6 (ablation)

TIME: ~4 hours to run (same as model scripts)
LAUNCH: Tonight alongside main re-run
OUTPUT: ../Results/MLP_results_combined.xlsx

WHY: Shows what embeddings alone can do WITHOUT graph message passing.
If PU-GNN AUPRC >> MLP AUPRC -> graph structure adds real value.
"""

import warnings
warnings.filterwarnings("ignore", message="An issue occurred while importing 'pyg-lib'")
warnings.filterwarnings("ignore", message="An issue occurred while importing 'torch-sparse'")

import torch
import pandas as pd
import numpy as np
import os
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from torch_geometric.nn import BatchNorm
from transformers import AutoTokenizer, AutoModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')

# ============================================================
# Load data — identical to your existing scripts
# ============================================================
nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
edges_df.insert(0, 'EdgeIndex', range(1, 1 + len(edges_df)))
nodes_df.drop(columns=['PAD', 'AMI', 'Stroke', 'HeartFailure', 'UniProt ID', 'Label'],
              inplace=True)

scaler = StandardScaler()
numeric_features = ['Molecular Weight', 'AASEQ Length', 'NTSEQ Length']
nodes_df[numeric_features] = scaler.fit_transform(nodes_df[numeric_features])
numeric_tensor = torch.tensor(nodes_df[numeric_features].values, dtype=torch.float)

# Load saved embeddings
aaseq_embeddings = torch.tensor(np.load('aaseq_embeddings.npy'), dtype=torch.float).squeeze(1)
ntseq_embeddings = torch.tensor(np.load('ntseq_embeddings.npy'), dtype=torch.float).squeeze(1)
function_embeddings = torch.tensor(np.load('function_embeddings.npy'), dtype=torch.float).squeeze(1)

x = torch.cat([aaseq_embeddings, ntseq_embeddings, function_embeddings, numeric_tensor], dim=1)
embedding_dim = x.shape[1]
print(f"Feature dimensions: {embedding_dim}")

# Labels
labels_df = nodes_df[['AAA']].copy()
labels_df.replace(0, np.nan, inplace=True)
labels = labels_df.apply(lambda x: x.notna().astype(int), axis=1).values
labels = torch.tensor(labels, dtype=torch.float)

known_labels = labels_df.notna().any(axis=1)
known_labels_indices = np.where(known_labels)[0]
train_indices = known_labels_indices
train_mask = np.zeros(len(labels_df), dtype=bool)
train_mask[train_indices] = True
test_mask = ~known_labels
test_indices = np.where(test_mask)[0]

print(f"Training positives: {len(train_indices)}")
print(f"Unlabeled proteins: {len(test_indices)}")

# ============================================================
# MLP Model — identical architecture to GCN but NO graph
# ============================================================
class MLP(nn.Module):
    def __init__(self, in_channels, h1, h2, h3, dropout):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_channels, h1)
        self.bn1 = BatchNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = BatchNorm(h2)
        self.fc3 = nn.Linear(h2, h3)
        self.bn3 = BatchNorm(h3)
        self.dropout = dropout
        self.out = nn.Linear(h3, 1)

    def forward(self, x, edge_index=None):
        # edge_index completely ignored — no graph structure used
        x = self.bn1(self.fc1(x))
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.bn2(self.fc2(x))
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.bn3(self.fc3(x))
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        return torch.sigmoid(self.out(x))

# ============================================================
# nnPU Loss — same as your nnPU model
# ============================================================
class nnPULoss(torch.nn.Module):
    def __init__(self, prior, gamma=1, beta=0, nnpu=True):
        super(nnPULoss, self).__init__()
        self.prior = prior
        self.gamma = gamma
        self.beta = beta
        self.nnpu = nnpu

    def forward(self, x, t):
        positive = (t == 1)
        unlabeled = (t == -1)
        n_positive = max(1., positive.sum().item())
        n_unlabeled = max(1., unlabeled.sum().item())

        y_positive = F.sigmoid(-x)
        y_unlabeled = F.sigmoid(x)

        positive_risk = self.prior * y_positive[positive].sum() / n_positive
        unlabeled_risk = (y_unlabeled[unlabeled].sum() / n_unlabeled) - (
            self.prior * y_unlabeled[positive].sum() / n_positive)

        objective = positive_risk + unlabeled_risk

        if self.nnpu:
            if unlabeled_risk < -self.beta:
                objective = -self.gamma * unlabeled_risk
        return objective

# ============================================================
# Training setup
# ============================================================
prior_pos = 0.1
pu_loss_fn = nnPULoss(prior=prior_pos, nnpu=True)
n_folds = 5
n_epochs = 100
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

results = []
all_fold_auprcs = []
all_fold_recalls = []

# ============================================================
# 5-fold cross-validation
# ============================================================
model = MLP(in_channels=embedding_dim, h1=512, h2=256, h3=128, dropout=0.5)

# Save initial state for weight reset between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}

for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
    print(f"\n{'='*50}")
    print(f"FOLD {fold+1}/5")
    print(f"{'='*50}")

    # Reset weights for clean fold
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    fold_train_mask = np.zeros(len(labels_df), dtype=bool)
    fold_test_mask = test_mask.copy()
    fold_train_mask[train_indices[train_idx]] = True
    fold_test_mask[train_indices[spy_idx]] = True
    fold_train_mask[train_indices[spy_idx]] = False

    train_indices_fold = np.where(fold_train_mask)[0]
    test_indices_fold = np.where(fold_test_mask)[0]

    fold_losses = []
    best_val_loss = float('inf')
    patience = 100
    counter = 0

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        # MLP forward — no edge_index needed
        out = model(x)

        labels_tensor = torch.full(out.shape, -1, dtype=torch.float)
        labels_tensor[fold_train_mask] = labels[fold_train_mask]

        loss = pu_loss_fn(out, labels_tensor)
        loss.backward()
        optimizer.step()
        fold_losses.append(loss.item())

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                all_out = model(x)
                spy_preds = torch.sigmoid(all_out[train_indices[spy_idx]])
                spy_preds_np = spy_preds.detach().cpu().numpy().flatten()
                spy_labels_np = labels[train_indices[spy_idx]].numpy().flatten()

                spy_preds_binary = (spy_preds_np >= 0.5).astype(int)
                tp = ((spy_preds_binary == 1) & (spy_labels_np == 1)).sum()
                fn = ((spy_preds_binary == 0) & (spy_labels_np == 1)).sum()
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

                auprc = average_precision_score(spy_labels_np, spy_preds_np)
                print(f'Epoch {epoch+1}, Fold {fold+1}, Loss: {loss.item():.4f}, '
                      f'Recall: {recall:.3f}, AUPRC: {auprc:.3f}')

        if loss < best_val_loss:
            best_val_loss = loss
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Save learning curve
    plt.figure(figsize=(6, 3))
    plt.plot(fold_losses, linewidth=1.5, color='steelblue')
    plt.xlabel('Epoch')
    plt.ylabel('PU Loss')
    plt.title(f'MLP Learning curve - fold {fold+1}')
    plt.tight_layout()
    plt.savefig(f'/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/learning_curves/learning_curve_MLP_fold{fold+1}.png', dpi=300)
    plt.close()

    # Final evaluation
    model.eval()
    with torch.no_grad():
        all_out = model(x)
        probabilities = torch.sigmoid(all_out).numpy()

        spy_preds = probabilities[train_indices[spy_idx]]
        spy_labels_np = labels[train_indices[spy_idx]].numpy().flatten()

        spy_preds_binary = (spy_preds >= 0.5).astype(int).flatten()
        tp = ((spy_preds_binary == 1) & (spy_labels_np == 1)).sum()
        fn = ((spy_preds_binary == 0) & (spy_labels_np == 1)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        auprc = average_precision_score(spy_labels_np, spy_preds.flatten())
        all_fold_auprcs.append(auprc)
        all_fold_recalls.append(recall)

        print(f"\nFold {fold+1} Final — Recall: {recall:.3f}, AUPRC: {auprc:.3f}")

        unknown_probabilities = probabilities[test_indices]
        for idx, prob in zip(test_indices, unknown_probabilities):
            gene_symbol = nodes_df.loc[nodes_df['NodeIndex'] == idx, 'GeneSymbol'].values[0]
            prob_value = float(prob)
            results.append({
                "NodeIndex": idx,
                "GeneSymbol": gene_symbol,
                f"fold_{fold}_prob": prob_value,
                f"fold_{fold}_recall": recall,
                f"fold_{fold}_auprc": auprc
            })

# ============================================================
# Save results
# ============================================================
df_results = pd.DataFrame(results)
df_pivoted = df_results.groupby(["NodeIndex", "GeneSymbol"]).first().reset_index()
df_pivoted.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/MLP_results_combined.xlsx', index=False)

# ============================================================
# Summary for baseline comparison table
# ============================================================
print("\n" + "="*50)
print("SUMMARY FOR BASELINE COMPARISON TABLE")
print("="*50)
print(f"Method: Feature-only MLP (no graph structure)")
print(f"Mean Recall: {np.mean(all_fold_recalls):.3f} ± {np.std(all_fold_recalls):.3f}")
print(f"Mean AUPRC:  {np.mean(all_fold_auprcs):.3f} ± {np.std(all_fold_auprcs):.3f}")
print(f"\nSaved: ../Results/MLP_results_combined.xlsx")
