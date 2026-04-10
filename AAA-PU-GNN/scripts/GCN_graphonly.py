import warnings
warnings.filterwarnings("ignore")
import torch
import pandas as pd
import numpy as np
import os
import networkx as nx
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, BatchNorm
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')

RESULTS = '/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision'

nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
edges_df.insert(0, 'EdgeIndex', range(1, 1 + len(edges_df)))
nodes_df.drop(columns=['PAD', 'AMI', 'Stroke', 'HeartFailure', 'UniProt ID', 'Label'], inplace=True)

print(f"Nodes: {nodes_df.shape[0]}, Edges: {edges_df.shape[0]}")

# Build graph for topology features
print("Computing graph topology features...")
G = nx.Graph()
G.add_edges_from(edges_df[['Index1', 'Index2']].values.tolist())

# Compute topology features for each node
node_indices = nodes_df['NodeIndex'].values
degree = np.array([G.degree(n) if n in G else 0 for n in node_indices], dtype=float)
pagerank = nx.pagerank(G, alpha=0.85, max_iter=200)
pr = np.array([pagerank.get(n, 0) for n in node_indices], dtype=float)
clustering = nx.clustering(G)
cc = np.array([clustering.get(n, 0) for n in node_indices], dtype=float)

# Stack and normalise topology features
topo_features = np.stack([degree, pr, cc], axis=1)
scaler = StandardScaler()
topo_features = scaler.fit_transform(topo_features)
x = torch.tensor(topo_features, dtype=torch.float)
embedding_dim = x.shape[1]
print(f"Topology feature dimensions: {embedding_dim} (degree, PageRank, clustering)")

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

# nnPU loss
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

model = GCN(in_channels=embedding_dim, h1=512, h2=256, h3=128, dropout=0.5)
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
pu_loss_fn = nnPULoss(prior=0.1)
n_folds = 5
n_epochs = 100
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

results = []
all_auprcs = []
all_recalls = []

for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    fold_train_mask = np.zeros(len(labels_df), dtype=bool)
    fold_test_mask = test_mask.copy()
    fold_train_mask[train_indices[train_idx]] = True
    fold_test_mask[train_indices[spy_idx]] = True
    fold_train_mask[train_indices[spy_idx]] = False

    fold_losses = []

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        labels_tensor = torch.full(out.shape, -1, dtype=torch.float)
        labels_tensor[fold_train_mask] = labels[fold_train_mask]
        loss = pu_loss_fn(out, labels_tensor)
        loss.backward()
        optimizer.step()
        fold_losses.append(loss.item())

    # Save learning curve
    plt.figure(figsize=(6, 3))
    plt.plot(fold_losses, linewidth=1.5, color='steelblue')
    plt.xlabel('Epoch'); plt.ylabel('PU Loss')
    plt.title('GCN_GraphOnly learning curve fold ' + str(fold + 1))
    plt.tight_layout()
    plt.savefig(RESULTS + '/learning_curves/learning_curve_GCNgraphonly_fold' + str(fold + 1) + '.png', dpi=300)
    plt.close()

    model.eval()
    with torch.no_grad():
        all_out = model(data.x, data.edge_index)
        probabilities = all_out.numpy()
        spy_preds = probabilities[train_indices[spy_idx]].flatten()
        spy_labels = labels[train_indices[spy_idx]].numpy().flatten()
        spy_binary = (spy_preds >= 0.5).astype(int)

        tp = ((spy_binary == 1) & (spy_labels == 1)).sum()
        fn = ((spy_binary == 0) & (spy_labels == 1)).sum()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        try:
            auprc = average_precision_score(spy_labels, spy_preds)
        except Exception:
            auprc = 0.0

        all_recalls.append(recall)
        all_auprcs.append(auprc)
        print(f"Fold {fold+1}: Recall={recall:.3f}, AUPRC={auprc:.3f}")

        unknown_probs = probabilities[test_indices]
        for idx, prob in zip(test_indices, unknown_probs):
            gene = nodes_df.loc[nodes_df['NodeIndex'] == idx, 'GeneSymbol'].values[0]
            results.append({
                'NodeIndex': idx, 'GeneSymbol': gene,
                f'fold_{fold}_prob': float(prob),
                f'fold_{fold}_recall': recall,
                f'fold_{fold}_auprc': auprc
            })

df = pd.DataFrame(results)
df_pivot = df.groupby(['NodeIndex', 'GeneSymbol']).first().reset_index()
df_pivot.to_excel(RESULTS + '/GCNgraphonly_results_combined.xlsx', index=False)

print("\n" + "="*50)
print("GRAPH-ONLY GCN ABLATION SUMMARY")
print("="*50)
print(f"Mean Recall: {np.mean(all_recalls):.3f} +/- {np.std(all_recalls):.3f}")
print(f"Mean AUPRC:  {np.mean(all_auprcs):.3f} +/- {np.std(all_auprcs):.3f}")
print(f"Saved: {RESULTS}/GCNgraphonly_results_combined.xlsx")
