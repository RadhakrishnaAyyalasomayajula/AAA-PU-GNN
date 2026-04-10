import warnings
warnings.filterwarnings("ignore")
import torch
import pandas as pd
import numpy as np
import os
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, BatchNorm
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')

RESULTS = '/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision'

nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
edges_df.insert(0, 'EdgeIndex', range(1, 1 + len(edges_df)))
nodes_df.drop(columns=['PAD', 'AMI', 'Stroke', 'HeartFailure', 'UniProt ID', 'Label'], inplace=True)

scaler = StandardScaler()
numeric_features = ['Molecular Weight', 'AASEQ Length', 'NTSEQ Length']
nodes_df[numeric_features] = scaler.fit_transform(nodes_df[numeric_features])
numeric_tensor = torch.tensor(nodes_df[numeric_features].values, dtype=torch.float)

aaseq_embeddings = torch.tensor(np.load('aaseq_embeddings.npy'), dtype=torch.float).squeeze(1)
ntseq_embeddings = torch.tensor(np.load('ntseq_embeddings.npy'), dtype=torch.float).squeeze(1)
function_embeddings = torch.tensor(np.load('function_embeddings.npy'), dtype=torch.float).squeeze(1)
x = torch.cat([aaseq_embeddings, ntseq_embeddings, function_embeddings, numeric_tensor], dim=1)
embedding_dim = x.shape[1]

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

edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

# Import DistPU loss components
from torch_geometric.data import Data

class GCN(nn.Module):
    def __init__(self, in_channels, h1, h2, h3, dropout):
        super(GCN, self).__init__()
        self.gcn1 = GCNConv(in_channels, h1)
        self.bn1 = BatchNorm(h1)
        self.gcn2 = GCNConv(h1, h2)
        self.bn2 = BatchNorm(h2)
        self.gcn3 = GCNConv(h2, h3)
        self.bn3 = BatchNorm(h3)
        self.dropout = dropout
        self.fc = nn.Linear(h3, 1)

    def forward(self, x, edge_index):
        x = F.relu(self.bn1(self.gcn1(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.bn2(self.gcn2(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.bn3(self.gcn3(x, edge_index)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.sigmoid(self.fc(x))

class nnPULoss(torch.nn.Module):
    def __init__(self, prior=0.1):
        super(nnPULoss, self).__init__()
        self.prior = prior

    def forward(self, x, t):
        positive = (t == 1)
        unlabeled = (t == -1)
        n_pos = max(1., positive.sum().item())
        n_unl = max(1., unlabeled.sum().item())
        y_pos = torch.sigmoid(-x)
        y_unl = torch.sigmoid(x)
        pos_risk = self.prior * y_pos[positive].sum() / n_pos
        unl_risk = (y_unl[unlabeled].sum() / n_unl) - (self.prior * y_unl[positive].sum() / n_pos)
        return pos_risk + max(unl_risk, torch.tensor(0.0))

# Test 3 spy proportions: 10% (n_folds=10), 20% (n_folds=5), 33% (n_folds=3)
spy_configs = [
    {'n_folds': 10, 'spy_pct': '10pct'},
    {'n_folds': 5,  'spy_pct': '20pct'},
    {'n_folds': 3,  'spy_pct': '33pct'},
]

summary = []

for config in spy_configs:
    n_folds = config['n_folds']
    spy_pct = config['spy_pct']
    print(f"\n{'='*50}")
    print(f"Running spy proportion: {spy_pct} (n_folds={n_folds})")
    print(f"{'='*50}")

    model = GCN(in_channels=embedding_dim, h1=512, h2=256, h3=128, dropout=0.5)
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}
    pu_loss_fn = nnPULoss(prior=0.1)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_auprcs = []
    fold_recalls = []

    for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
        model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
        optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

        fold_train_mask = np.zeros(len(labels_df), dtype=bool)
        fold_test_mask = test_mask.copy()
        fold_train_mask[train_indices[train_idx]] = True
        fold_test_mask[train_indices[spy_idx]] = True
        fold_train_mask[train_indices[spy_idx]] = False

        for epoch in range(100):
            model.train()
            optimizer.zero_grad()
            out = model(data.x, data.edge_index)
            labels_tensor = torch.full(out.shape, -1, dtype=torch.float)
            labels_tensor[fold_train_mask] = labels[fold_train_mask]
            loss = pu_loss_fn(out, labels_tensor)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            all_out = model(data.x, data.edge_index)
            spy_preds = all_out[train_indices[spy_idx]].numpy().flatten()
            spy_labels_fold = labels[train_indices[spy_idx]].numpy().flatten()
            spy_binary = (spy_preds >= 0.5).astype(int)
            tp = ((spy_binary == 1) & (spy_labels_fold == 1)).sum()
            fn = ((spy_binary == 0) & (spy_labels_fold == 1)).sum()
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            try:
                auprc = average_precision_score(spy_labels_fold, spy_preds)
            except Exception:
                auprc = 0.0
            fold_auprcs.append(auprc)
            fold_recalls.append(recall)
            print(f"  {spy_pct}, Fold {fold+1}: Recall={recall:.3f}, AUPRC={auprc:.3f}")

    summary.append({
        'spy_proportion': spy_pct,
        'n_folds': n_folds,
        'mean_recall': np.mean(fold_recalls),
        'std_recall': np.std(fold_recalls),
        'mean_auprc': np.mean(fold_auprcs),
        'std_auprc': np.std(fold_auprcs)
    })

summary_df = pd.DataFrame(summary)
summary_df.to_excel(RESULTS + '/spy_sensitivity_results.xlsx', index=False)

print("\n" + "="*50)
print("SPY SENSITIVITY SUMMARY")
print("="*50)
print(summary_df.to_string(index=False))
print(f"\nSaved: {RESULTS}/spy_sensitivity_results.xlsx")
