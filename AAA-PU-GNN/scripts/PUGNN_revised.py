import warnings
warnings.filterwarnings("ignore", message="An issue occurred while importing 'pyg-lib'")
warnings.filterwarnings("ignore", message="An issue occurred while importing 'torch-sparse'")
import torch
import pandas as pd
import numpy as np
import os
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch.optim as optim
import networkx as nx
from torch_geometric.utils import to_networkx
from torch.profiler import profile, record_function, ProfilerActivity
import torch.nn as nn
from torch_geometric.nn import GCNConv, BatchNorm
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Suppress warnings

# Change the working directory
os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')
# Load node and edge data
nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
edges_df.insert(0, 'EdgeIndex', range(1, 1 + len(edges_df)))
#
nodes_df.drop(columns=['PAD', 'AMI', 'Stroke', 'HeartFailure', 'UniProt ID', 'Label'], inplace=True)
#
print(nodes_df.shape[0])
print(edges_df.shape[0])
#
#print("Loading ProtBERT model...")
#prot_tokenizer = AutoTokenizer.from_pretrained("Rostlab/prot_bert")
#prot_model = AutoModel.from_pretrained("Rostlab/prot_bert")
#print("ProtBERT model loaded successfully!")

#print("Loading BioBERT model...")
#bio_tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-v1.1")
#bio_model = AutoModel.from_pretrained("dmis-lab/biobert-v1.1")
#print("BioBERT model loaded successfully!")
#
# Function to get ProtBERT embeddings for amino acid sequences
def get_prot_embeddings(sequence, max_length=512):
    if pd.isnull(sequence):
        return None
    inputs = prot_tokenizer(sequence, return_tensors='pt', padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        outputs = prot_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.numpy()

# Function to get NTSEQ embeddings for nucleotide sequences
def get_ntseq_embeddings(sequence, max_length=512):
    if pd.isnull(sequence):
        return None
    inputs = prot_tokenizer(sequence, return_tensors='pt', padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        outputs = prot_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.numpy()

# Function to get BioBERT embeddings for function descriptions
def get_bio_embeddings(text, max_length=512):
    if pd.isnull(text):
        return None
    max_length = min(bio_tokenizer.model_max_length, max_length)
    inputs = bio_tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        outputs = bio_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.numpy()

# Function to get Label embeddings
def get_label_embeddings(text, max_length=128):
    if pd.isnull(text):
        return None
    max_length = min(bio_tokenizer.model_max_length, max_length)
    inputs = bio_tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=max_length)
    with torch.no_grad():
        outputs = bio_model(**inputs)
    embeddings = outputs.last_hidden_state.mean(dim=1)
    return embeddings.numpy()
#
def get_batch_embeddings(sequences, embedding_function, batch_size=32, max_length=512):
    embeddings = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]

        # Generate batch embeddings
        batch_embeddings = [embedding_function(seq, max_length) for seq in batch]

        # Check the shape of the first batch embedding
        if batch_embeddings:  # Avoid index errors if batch is empty
            print(f"Shape of first embedding in batch {i // batch_size + 1}: {batch_embeddings[0].shape}")

        # Ensure all embeddings in the batch have the same shape
        if any(embedding is None for embedding in batch_embeddings):
            print(f"Warning: None returned in batch {i // batch_size + 1}")

        embeddings.extend(batch_embeddings)
        print(f"Processing batch {i // batch_size + 1} of {len(sequences) // batch_size + 1}")

    return embeddings
#
nodes_df = nodes_df.copy()
print('Im now here, gnerating embeddings')
#nodes_df['AASEQ_Embeddings'] = get_batch_embeddings(nodes_df['AASEQ Value'].dropna().values, get_prot_embeddings)
#nodes_df['NTSEQ_Embeddings'] = get_batch_embeddings(nodes_df['NTSEQ Value'].dropna().values, get_ntseq_embeddings)
#nodes_df['Function_Embeddings'] = get_batch_embeddings(nodes_df['Function'].dropna().values, get_bio_embeddings)
#nodes_df['Label_Embedding'] = get_batch_embeddings(nodes_df['Label'].dropna().values, get_label_embeddings)
#
#
scaler = StandardScaler()
numeric_features = ['Molecular Weight', 'AASEQ Length', 'NTSEQ Length']
nodes_df[numeric_features] = scaler.fit_transform(nodes_df[numeric_features])
#
print('Embeddings generated')
# Convert the embeddings and numeric features to tensors
numeric_tensor = torch.tensor(nodes_df[numeric_features].values, dtype=torch.float)
#aaseq_embeddings = torch.tensor(np.stack(nodes_df['AASEQ_Embeddings'].dropna().values), dtype=torch.float)
#ntseq_embeddings = torch.tensor(np.stack(nodes_df['NTSEQ_Embeddings'].dropna().values), dtype=torch.float)
#function_embeddings = torch.tensor(np.stack(nodes_df['Function_Embeddings'].dropna().values), dtype=torch.float)
#label_embeddings = torch.tensor(np.stack(nodes_df['Label_Embedding'].dropna().values), dtype=torch.float)
#
# Load saved embeddings
aaseq_embeddings = torch.tensor(np.load('aaseq_embeddings.npy'), dtype=torch.float)
ntseq_embeddings = torch.tensor(np.load('ntseq_embeddings.npy'), dtype=torch.float)
function_embeddings = torch.tensor(np.load('function_embeddings.npy'), dtype=torch.float)
#
aaseq_embeddings = aaseq_embeddings.squeeze(1)
ntseq_embeddings = ntseq_embeddings.squeeze(1)
function_embeddings = function_embeddings.squeeze(1)
#label_embeddings = label_embeddings.squeeze(1)
#
x = torch.cat([aaseq_embeddings, ntseq_embeddings, function_embeddings, numeric_tensor], dim=1)
#nodes_df.drop(columns=['AASEQ_Embeddings', 'NTSEQ_Embeddings', 'Function_Embeddings'], inplace=True)
#
#
node_indices = nodes_df['NodeIndex'].values
labels_df = nodes_df[['AAA']].copy()  # Using .copy() to avoid SettingWithCopyWarning
labels_df.replace(0, np.nan, inplace=True)
labels = labels_df.apply(lambda x: x.notna().astype(int), axis=1).values
labels = torch.tensor(labels, dtype=torch.float)  # Binary format

known_labels = labels_df.notna().any(axis=1)  # Nodes with known labels
known_labels_indices = np.where(known_labels)[0]
# Shuffle indices and split into train and validation sets

train_indices = known_labels_indices
# Update masks
train_mask = np.zeros(len(labels_df), dtype=bool)
train_mask[train_indices] = True
print(len(train_indices))
#
test_mask = ~known_labels
# train_indices = np.where(train_mask)[0]
test_indices = np.where(test_mask)[0]
print(len(test_indices))

edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)

num_nodes = edge_index.max().item() + 1
adjacency_list = [[] for _ in range(num_nodes)]
for src, dst in edge_index.t().cpu().numpy():
    adjacency_list[src].append(dst)

# Compute the number of positive neighbors for each positive node
pos_indices_set = set(known_labels_indices)
# Precompute avg_pos_neighbors
pos_neighbors_count = [
    sum(1 for neighbor in adjacency_list[p] if neighbor in pos_indices_set)
    for p in known_labels_indices
]
avg_pos_neighbors = sum(pos_neighbors_count) / len(pos_neighbors_count)
print(avg_pos_neighbors)
# Create node features and labels tensors
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
embedding_dim = x.shape[1]
print(embedding_dim)
#
class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels1, hidden_channels2, hidden_channels3, dropout):
        super(GCN, self).__init__()
        # GCN layers
        self.gcn1 = GCNConv(in_channels, hidden_channels1)
        self.bn1 = BatchNorm(hidden_channels1)
        self.gcn2 = GCNConv(hidden_channels1, hidden_channels2)
        self.bn2 = BatchNorm(hidden_channels2)
        self.gcn3 = GCNConv(hidden_channels2, hidden_channels3)
        self.bn3 = BatchNorm(hidden_channels3)
        # Dropout rate
        self.dropout = dropout
        # Final fully connected layer
        self.fc = nn.Linear(hidden_channels3, 1)  # Output raw logits for PU learning

    def forward(self, x, edge_index):
        # Layer 1
        x = self.gcn1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2
        x = self.gcn2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 3
        x = self.gcn3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.fc(x)
        x = torch.sigmoid(x)
        return x
#
#
class DistPULossExtended(torch.nn.Module):
    def __init__(self, prior_pos_near, prior_pos_far, delta, alpha, K):
        super(DistPULossExtended, self).__init__()
        self.prior_pos_near = prior_pos_near  # πˆP, prior for nodes near labeled positive nodes
        self.prior_pos_far = prior_pos_far  # π˘P, prior for nodes far from labeled positive nodes
        self.delta = delta  # distance threshold to split unlabeled nodes into near and far
        self.alpha = alpha  # Weight for the structural regularization term
        self.K = K  # Number of negative samples per neighbor

    def forward(self, y_pred, pos_indices, unlabeled_indices, edge_index, x, avg_neighbors):
        # Reshape predictions to be 1D
        y_pred = y_pred.view(-1)
        #
        pos_indices = torch.tensor(pos_indices, dtype=torch.long)
        unlabeled_indices = torch.tensor(unlabeled_indices, dtype=torch.long)
        #
        pos_pred = y_pred[pos_indices]  # Predictions for labeled positive nodes
        pos_loss = (pos_pred.mean() - 1)  # Mean prediction for positive nodes compared to 1
        #
        # Compute shortest path distances
        counts = self.compute_neighbor_counts_with_threshold(pos_indices, unlabeled_indices, edge_index, avg_neighbors)
        # Convert distances to boolean masks
        near_indices_mask = counts >= self.delta
        far_indices_mask = counts < self.delta

        near_indices = unlabeled_indices[near_indices_mask]
        far_indices = unlabeled_indices[far_indices_mask]
#        print(len(near_indices))
#        print(len(far_indices))

        # 3. Near unlabeled term
        if near_indices.numel() > 0:
            near_pred = y_pred[near_indices]  # Use indices
            near_loss = (near_pred.mean() - self.prior_pos_near)
        else:
            near_loss = 0.0

        # 4. Far unlabeled term
        if far_indices.numel() > 0:
            far_pred = y_pred[far_indices]  # Use indices
            far_loss = (far_pred.mean() - self.prior_pos_far)
        else:
            far_loss = 0.0

        # Normalize by number of nodes in each group
        n_L = pos_pred.shape[0]
        n_near_U = near_indices.numel()
        n_far_U = far_indices.numel()

        # Calculate the PU loss
        pu_loss = torch.abs(2 * (self.prior_pos_near + self.prior_pos_far) * pos_loss)
        if n_near_U > 0:
            pu_loss += torch.abs(near_loss)
        if n_far_U > 0:
            pu_loss += torch.abs(far_loss)

        # Compute the structural regularization term
        rs_loss = torch.abs(self.compute_structural_regularization_batch(x, edge_index, pos_indices, batch_size=32))

        # Final loss with structural regularization
        total_loss = pu_loss + self.alpha * rs_loss
        return total_loss

    def compute_neighbor_counts(self, pos_indices, unlabeled_indices, edge_index):
        # Convert edge_index to a NetworkX graph
        edge_index = edge_index.detach().cpu().numpy()  # Ensure edge_index is on CPU and in numpy format
        G = nx.Graph()
        G.add_edges_from(edge_index.T)  # edge_index.T converts to (source, target) format

        # Initialize counts with zeros
        counts = torch.zeros((len(unlabeled_indices),), dtype=torch.float, device=pos_indices.device)
        pos_indices = pos_indices.cpu().numpy()
        unlabeled_indices = unlabeled_indices.cpu().numpy()
        #        print("Unlabeled Indices:", len(unlabeled_indices))  # Ensure it's a numpy array for better readability

        # Compute counts of labeled neighbors for each unlabeled node
        for u_idx, u in enumerate(unlabeled_indices):
            if u not in G:
                continue
            neighbors = list(G.neighbors(u))
            # Count how many of the neighbors are in the positive indices
            counts[u_idx] = sum(1 for n in neighbors if n in pos_indices)
        #        print(torch.sum(counts.float()<4))
        return counts

    def compute_neighbor_counts_with_threshold(self, pos_indices, unlabeled_indices, edge_index, avg_neighbors):
        # Convert edge_index to a dense adjacency list for neighbor lookup
        num_nodes = edge_index.max().item() + 1
        adjacency_list = [[] for _ in range(num_nodes)]
        for src, dst in zip(edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()):
            adjacency_list[src].append(dst)

        # Compute counts for unlabeled nodes
        counts = torch.zeros(len(unlabeled_indices), dtype=torch.float, device=unlabeled_indices.device)

        # Directly compute counts for unlabeled nodes based on the precomputed avg_pos_neighbors
        for u_idx, u in enumerate(unlabeled_indices.cpu().numpy()):
            # Count positive neighbors
            positive_neighbors_count = sum(1 for neighbor in adjacency_list[u] if neighbor in pos_indices.cpu().numpy())
            # Compare with the average threshold
            counts[u_idx] = 1 if positive_neighbors_count >= avg_neighbors else 0
        return counts

    def compute_structural_regularization_batch(self, x, edge_index, labeled_indices, batch_size=32):
        num_nodes = x.size(0)

        # Create a dense adjacency matrix from edge_index
        adj_dense = torch.zeros((num_nodes, num_nodes), device=x.device)  # Initialize dense adjacency matrix
        adj_dense[edge_index[0], edge_index[1]] = 1  # Fill with edges from edge_index
        adj_dense[edge_index[1], edge_index[0]] = 1  # Make the graph symmetric

        reg_loss = torch.tensor(0.0, device=x.device)  # Initialize the regularization loss

        # Compute the similarity matrix for all node pairs at once
        similarity_matrix = torch.sigmoid(x @ x.T)  # Similarity for all nodes at once

        # Process in batches
        for i in range(0, num_nodes, batch_size):
            batch_end = min(i + batch_size, num_nodes)
            batch_indices = torch.arange(i, batch_end, device=x.device)

            # Select the relevant part of the similarity matrix for the batch
            S_batch = similarity_matrix[batch_indices]  # Similarities for the current batch

            # Get the neighbors for all nodes in the batch (dense adjacency)
            batch_neighbors = adj_dense[batch_indices]  # Neighbors for the batch in dense form
            batch_neighbors_indices = batch_neighbors.nonzero(as_tuple=True)[1]  # Get indices of neighbors for batch

            # Positive neighbor loss (vectorized)
            pos_neighbors = batch_neighbors_indices  # Neighbors of nodes in the batch
            pos_loss = torch.sum((S_batch[:, pos_neighbors] - 1) ** 2)  # Vectorized computation of the loss
            reg_loss += pos_loss

            # Negative samples (vectorized and batched)
            non_neighbors = torch.nonzero((batch_neighbors == 0).to(torch.bool), as_tuple=True)[
                1]  # Get non-neighbor nodes
            if non_neighbors.numel() > 0:
                neg_samples = self.sample_negative_nodes(batch_indices, adj_dense, self.K)

                # Convert negative samples to PyTorch tensor if needed
                neg_samples = torch.tensor(neg_samples, device=x.device) if isinstance(neg_samples,
                                                                                       np.ndarray) else neg_samples

                # Process negative samples in a batch
                neg_samples_batch = neg_samples[(neg_samples >= i) & (neg_samples < batch_end)]
                if neg_samples_batch.numel() > 0:
                    neg_loss = torch.sum((S_batch[:, neg_samples_batch - i] - 0) ** 2)
                    reg_loss += neg_loss
        return reg_loss

    def compute_structural_regularization(self, x, edge_index, labeled_indices, batch_size=32):
        num_nodes = x.size(0)

        # Create a sparse adjacency matrix from edge_index
        adj = torch.zeros(num_nodes, num_nodes, dtype=torch.float, device=x.device)
        row, col = edge_index
        adj[row, col] = 1.0
        adj = adj + adj.T  # Symmetric adjacency matrix

        reg_loss = torch.tensor(0.0, device=x.device)  # Initialize as a PyTorch tensor

        # Compute the similarity matrix for all node pairs at once
        similarity_matrix = torch.sigmoid(x @ x.T)  # Similarity for all nodes at once

        # Process in batches
        for i in range(num_nodes):
            neighbors = adj[i].nonzero(as_tuple=True)[0]  # Get neighbors of node i

            # Process the neighbors and negative samples for the entire batch at once
            for j in range(0, num_nodes, batch_size):
                end = min(j + batch_size, num_nodes)
                batch_indices = range(j, end)

                # Select the relevant part of the similarity matrix for the batch
                S_batch = similarity_matrix[i, batch_indices]  # Similarities for node i with the batch

                # Positive neighbors (vectorized)
                positive_loss = (S_batch[neighbors[(neighbors >= j) & (neighbors < end)] - j] - 1) ** 2
                reg_loss += positive_loss.sum()

                # Negative samples (optimized)
                non_neighbors = torch.nonzero((adj[i] == 0).to(torch.bool), as_tuple=True)[0]
                if non_neighbors.numel() > 0:
                    # Sample K negative nodes efficiently from non_neighbors
                    neg_samples = self.sample_negative_nodes(i, adj, self.K)

                    # Convert neg_samples to a PyTorch tensor if needed
                    neg_samples = torch.tensor(neg_samples, device=x.device) if isinstance(neg_samples,
                                                                                           np.ndarray) else neg_samples

                    # Process the negative samples in a vectorized manner
                    neg_samples_batch = neg_samples[
                        (neg_samples >= j) & (neg_samples < end)]  # Ensure it's in the batch
                    if neg_samples_batch.numel() > 0:
                        negative_loss = (S_batch[neg_samples_batch - j] - 0) ** 2
                        reg_loss += negative_loss.sum()

        return reg_loss

    def sample_negative_nodes(self, node, adj, num_neg_samples):
        # Get all nodes
        all_nodes = set(range(adj.size(0)))
        # Get neighbors of the given node
        neighbors = set(adj[node].nonzero(as_tuple=True)[0].tolist())

        # Compute non-neighbors
        non_neighbors = list(all_nodes - neighbors - {node})
        # Sample negative nodes
        if len(non_neighbors) > num_neg_samples:
            return np.random.choice(non_neighbors, num_neg_samples, replace=False)
        else:
            return non_neighbors
#
#


model = GCN(in_channels=embedding_dim, hidden_channels1=512, hidden_channels2=256, hidden_channels3=128, dropout=0.5)

# Save initial weights for resetting between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
prior_pos_near = 0.5
prior_pos_far = 0.1
delta = 0.5
alpha = 1e-3
K = 5
criterion = DistPULossExtended(prior_pos_near, prior_pos_far, delta, alpha, K)
n_folds = 5
n_epochs = 100
#
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# Save initial model state for weight reset between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}

final_train_mask = np.zeros(len(labels_df), dtype=bool)
final_test_mask = test_mask.copy()
spy_indices_per_fold = []
results = []
#
for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
    # Reset model weights for clean independent fold
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    # Create a temporary mask for this fold
    fold_train_mask = np.zeros(len(labels_df), dtype=bool)
    fold_test_mask = test_mask.copy()

    fold_train_mask[train_indices[train_idx]] = True
#
    fold_test_mask[train_indices[spy_idx]] = True
#
    fold_train_mask[train_indices[spy_idx]] = False
   
    spy_indices_per_fold.append(train_indices[spy_idx])
    final_train_mask = fold_train_mask
    final_test_mask = fold_test_mask
    train_indices_fold = np.where(final_train_mask)[0]
    test_indices_fold = np.where(final_test_mask)[0]
#
    best_val_loss = 10000.0
    patience = 1000
    counter = 0
    fold_losses = []
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out, train_indices_fold, test_indices_fold, data.edge_index, data.x, avg_pos_neighbors)
        loss.backward(retain_graph=True)
        optimizer.step()
        fold_losses.append(loss.item())
        # Evaluation every 25 epochs
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                # Get predictions for the training set
                train_preds = model(data.x, data.edge_index)[train_mask]
                # Apply the average probability as a threshold
                train_preds_binary = (train_preds >= 0.5).int()
                all_out = model(data.x, data.edge_index)
                spy_preds = all_out[train_indices[spy_idx]]

                spy_preds_binary = (spy_preds >= 0.5).int()
                #
                # Get true labels only for training indices
                train_labels = labels[train_mask].numpy()
                spy_labels = labels[train_indices[spy_idx]].numpy()
                train_accuracy = accuracy_score(train_labels, train_preds_binary)
                spy_accuracy = accuracy_score(spy_labels, spy_preds_binary)
                #
                true_positives = ((spy_preds_binary == 1) & (spy_labels == 1)).sum().item()
                false_negatives = ((spy_preds_binary == 0) & (spy_labels == 1)).sum().item()
                # Compute recall
                if true_positives + false_negatives > 0:
                    recall = true_positives / (true_positives + false_negatives)
                else:
                    recall = 0.0  # Handle the edge case where there are no actual positives
                print(
                    f'Epoch {epoch + 1}, fold: {fold}, Loss: {loss.item()}, Accuracy: {train_accuracy}, Recall: {recall:.2f}')
                #
        if loss < best_val_loss:
            best_val_loss = loss
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    # --- Final fold AUPRC ---
    try:
        spy_probs_final = spy_preds.detach().cpu().numpy().flatten()
        spy_labels_final = spy_labels.numpy().flatten() if hasattr(spy_labels, "numpy") else spy_labels.flatten()
        if len(set(spy_labels_final.tolist())) > 1:
            fold_auprc = average_precision_score(spy_labels_final, spy_probs_final)
        else:
            fold_auprc = 0.0
    except Exception:
        fold_auprc = 0.0
    print(f"Fold {fold} Final AUPRC: {fold_auprc:.4f}")

    # --- Save learning curve ---
    try:
        plt.figure(figsize=(6, 3))
        plt.plot(fold_losses, linewidth=1.5, color="steelblue")
        plt.xlabel("Epoch")
        plt.ylabel("PU Loss")
        plt.title("PUGNN learning curve fold " + str(fold + 1))
        plt.tight_layout()
        lc_path = "/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/learning_curves/learning_curve_PUGNN_fold" + str(fold + 1) + ".png"
        plt.savefig(lc_path, dpi=300)
        plt.close()
        print("Saved: " + lc_path)
    except Exception as e:
        print("Could not save learning curve: " + str(e))


    model.eval()
    with torch.no_grad():
        train_preds = model(data.x, data.edge_index)[train_mask]

        # Apply the average probability as a threshold
        train_preds_binary = (train_preds >= 0.5).int()
        probabilities = model(data.x, data.edge_index)

        spy_preds = probabilities[train_indices[spy_idx]]

        spy_preds_binary = (spy_preds >= 0.5).int()
        #
        # Get true labels only for training indices
        train_labels = labels[train_mask].numpy()
        spy_labels = labels[train_indices[spy_idx]].numpy()
        train_accuracy = accuracy_score(train_labels, train_preds_binary)
        spy_accuracy = accuracy_score(spy_labels, spy_preds_binary)
        unknown_indices = test_indices
        unknown_probabilities = probabilities[unknown_indices]
        true_positives = ((spy_preds_binary == 1) & (spy_labels == 1)).sum().item()
        false_negatives = ((spy_preds_binary == 0) & (spy_labels == 1)).sum().item()
        # Compute recall
        if true_positives + false_negatives > 0:
            recall = true_positives / (true_positives + false_negatives)
        else:
            recall = 0.0  # Handle the edge case where there are no actual positives
        #
        # If probabilities is a torch tensor, convert it to numpy array
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        #
        # Convert unknown_indices to numpy if it is a torch tensor
        if isinstance(unknown_indices, torch.Tensor):
            unknown_indices = unknown_indices.numpy()
        #
        # Store fold number, unlabeled index, and predicted probability
        for idx, prob in zip(unknown_indices, unknown_probabilities):
            gene_symbol = nodes_df.loc[nodes_df['NodeIndex'] == idx, 'GeneSymbol'].values[0]
            prob_value = prob.item() if hasattr(prob, "item") else float(prob)
            # Append the fold-specific result with a column for fold number and probability
            results.append({
                "NodeIndex": idx,
                "GeneSymbol": gene_symbol,
                f"fold_{fold}_prob": prob_value,
                f"fold_{fold}_recall": recall
            })
#
df_all_results = pd.DataFrame(results)
#
# Pivot the DataFrame so each fold's probability is in a separate column
df_pivoted = df_all_results.groupby(["NodeIndex", "GeneSymbol"]).first().reset_index()
#
df_pivoted.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/PUGNN_results_combined.xlsx', index=False)
#