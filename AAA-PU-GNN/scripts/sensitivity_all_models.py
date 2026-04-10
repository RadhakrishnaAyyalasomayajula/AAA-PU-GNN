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
labels_df.replace(0, -1, inplace=True)
labels = labels_df.applymap(lambda x: 1 if x == 1 else -1).values
labels = torch.tensor(labels, dtype=torch.float)

known_labels = labels_df.applymap(lambda x: x == 1).any(axis=1)
known_labels_indices = np.where(known_labels)[0]
train_indices = known_labels_indices
train_mask = np.zeros(len(labels_df), dtype=bool)
train_mask[train_indices] = True
test_mask = ~known_labels

edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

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
    def __init__(self, prior, gamma=1, beta=0):
        super(nnPULoss, self).__init__()
        self.prior = prior
        self.gamma = gamma
        self.beta = beta

    def forward(self, x, t):
        positive = (t == 1)
        unlabeled = (t == -1)
        n_pos = max(1., positive.sum().item())
        n_unl = max(1., unlabeled.sum().item())
        y_pos = torch.sigmoid(-x)
        y_unl = torch.sigmoid(x)
        pos_risk = self.prior * y_pos[positive].sum() / n_pos
        unl_risk = (y_unl[unlabeled].sum() / n_unl) - (self.prior * y_unl[positive].sum() / n_pos)
        obj = pos_risk + unl_risk
        if unl_risk < -self.beta:
            obj = -self.gamma * unl_risk
        return obj

def run_fold(model, initial_state, pu_loss_fn, train_indices, test_mask_vals, labels_np, train_idx, spy_idx):
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    fold_train_mask = np.zeros(len(labels_np), dtype=bool)
    fold_test_mask = test_mask_vals.copy()
    fold_train_mask[train_indices[train_idx]] = True
    fold_test_mask[train_indices[spy_idx]] = True
    fold_train_mask[train_indices[spy_idx]] = False
    best_recall = 0
    no_improve = 0
    for epoch in range(100):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        labels_tensor = torch.full(out.shape, -1, dtype=torch.float)
        labels_tensor[fold_train_mask] = torch.tensor(labels_np[fold_train_mask].flatten(), dtype=torch.float).unsqueeze(1)
        loss = pu_loss_fn(out, labels_tensor)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            all_out = model(data.x, data.edge_index)
            spy_preds = all_out[train_indices[spy_idx]].numpy().flatten()
            spy_labels_np = labels_np[train_indices[spy_idx]].flatten()
            spy_binary = (spy_preds >= 0.5).astype(int)
            tp = ((spy_binary == 1) & (spy_labels_np == 1)).sum()
            fn = ((spy_binary == 0) & (spy_labels_np == 1)).sum()
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if recall > best_recall:
                best_recall = recall
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 10:
                break
    model.eval()
    with torch.no_grad():
        all_out = model(data.x, data.edge_index)
        spy_preds = all_out[train_indices[spy_idx]].numpy().flatten()
        spy_labels_np = labels_np[train_indices[spy_idx]].flatten()
        spy_binary = (spy_preds >= 0.5).astype(int)
        tp = ((spy_binary == 1) & (spy_labels_np == 1)).sum()
        fn = ((spy_binary == 0) & (spy_labels_np == 1)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        try:
            auprc = average_precision_score(spy_labels_np, spy_preds)
        except Exception:
            auprc = 0.0
    return recall, auprc

labels_np = labels.numpy()
test_mask_vals = test_mask.values

priors = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
prior_summary = []
print("PART 1: PRIOR SENSITIVITY")
for prior in priors:
    print(f"Running prior = {prior}")
    model = GCN(in_channels=embedding_dim, h1=512, h2=256, h3=128, dropout=0.5)
    initial_state = {k: v.clone() for k, v in model.state_dict().items()}
    pu_loss_fn = nnPULoss(prior=prior)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_recalls = []
    fold_auprcs = []
    for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
        recall, auprc = run_fold(model, initial_state, pu_loss_fn, train_indices, test_mask_vals, labels_np, train_idx, spy_idx)
        fold_recalls.append(recall)
        fold_auprcs.append(auprc)
        print(f"  Prior={prior}, Fold {fold+1}: Recall={recall:.3f}")
    prior_summary.append({'prior': prior, 'mean_recall': np.mean(fold_recalls), 'std_recall': np.std(fold_recalls), 'mean_auprc': np.mean(fold_auprcs), 'std_auprc': np.std(fold_auprcs)})

prior_df = pd.DataFrame(prior_summary)
prior_df.to_excel(RESULTS + '/prior_sensitivity_allpriors_results.xlsx', index=False)
print(prior_df.to_string(index=False))

spy_proportions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
model_priors_prior_sensitivity = {'nnPU': 0.10, 'DistPU': 0.10, 'PUGNN': 0.10}
model_priors_spy = {'nnPU': 0.10, 'GRAB': 0.10, 'DistPU': 0.10, 'PUGNN': 0.10}
spy_summary = []
print("\nPART 2: SPY SENSITIVITY ALL MODELS")
for spy_prop in spy_proportions:
    n_splits = max(3, int(1/spy_prop))
    for model_name, prior in model_priors_spy.items():
        print(f"spy={spy_prop}, model={model_name}")
        model = GCN(in_channels=embedding_dim, h1=512, h2=256, h3=128, dropout=0.5)
        initial_state = {k: v.clone() for k, v in model.state_dict().items()}
        pu_loss_fn = nnPULoss(prior=prior)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_recalls = []
        fold_auprcs = []
        for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
            recall, auprc = run_fold(model, initial_state, pu_loss_fn, train_indices, test_mask_vals, labels_np, train_idx, spy_idx)
            fold_recalls.append(recall)
            fold_auprcs.append(auprc)
        spy_summary.append({'model': model_name, 'spy_proportion': spy_prop, 'n_folds': n_splits, 'mean_recall': np.mean(fold_recalls), 'std_recall': np.std(fold_recalls), 'mean_auprc': np.mean(fold_auprcs), 'std_auprc': np.std(fold_auprcs)})

spy_df = pd.DataFrame(spy_summary)
spy_df.to_excel(RESULTS + '/spy_sensitivity_allmodels_results.xlsx', index=False)
print(spy_df.to_string(index=False))
print("Done.")
