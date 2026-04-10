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
# Save the embeddings
#np.save('aaseq_embeddings.npy', aaseq_embeddings.numpy())
#np.save('ntseq_embeddings.npy', ntseq_embeddings.numpy())
#np.save('function_embeddings.npy', function_embeddings.numpy())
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
labels_df = nodes_df[['AAA']].copy()  # Using .copy() to avoid SettingWithCopyWarning
labels_df.replace(0, -1, inplace=True)
labels = labels_df.applymap(lambda x: 1 if x == 1 else -1).values
labels = torch.tensor(labels, dtype=torch.float)
#
known_labels = labels_df.applymap(lambda x: x == 1).any(axis=1)  # Nodes with positive labels (1)
unlabeled_labels = labels_df.applymap(lambda x: x == -1).any(axis=1)  # Nodes with unlabeled (-1)

# Get indices of known positive labels
known_labels_indices = np.where(known_labels)[0]
#
train_indices = known_labels_indices
#
train_mask = np.zeros(len(labels_df), dtype=bool)
train_mask[train_indices] = True
# Mask for test set (nodes with unknown labels or -1, i.e., unlabeled)
test_mask = ~known_labels
test_indices = np.where(test_mask)[0]
# Process edge indices (no changes here)
edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)

# Create node features and labels tensors
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
#
embedding_dim = x.shape[1]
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
        # Fully connected layer (raw output, no activation)
        x = self.fc(x)
        return x
#
class nnPULoss(torch.nn.Module):
    def __init__(self, prior, gamma=1, beta=0, nnpu=True):
        super(nnPULoss, self).__init__()
        if not 0 < prior < 1:
            raise ValueError("The class prior should be in (0, 1)")
        self.prior = prior
        self.gamma = gamma
        self.beta = beta
        self.nnpu = nnpu

    def forward(self, x, t):
        # x is the raw model output (logits), and t is the label (-1 for unlabeled, 1 for positive)
        positive = (t == 1)
        unlabeled = (t == -1)

        n_positive = max(1., positive.sum().item())  # To avoid division by zero
        n_unlabeled = max(1., unlabeled.sum().item())

        # Sigmoid activations for positive and unlabeled risks
        y_positive = F.sigmoid(-x)  # For positive samples
        y_unlabeled = F.sigmoid(x)  # For unlabeled samples (inverted risk)
        #
#        y_positive = F.binary_cross_entropy_with_logits(-x[positive], torch.ones_like(x[positive]), reduction='sum')
#        y_unlabeled = F.binary_cross_entropy_with_logits(x[unlabeled], torch.zeros_like(x[unlabeled]), reduction='sum')
        # Positive and unlabeled risk
        positive_risk = self.prior * y_positive[positive].sum() / n_positive
        unlabeled_risk = (y_unlabeled[unlabeled].sum() / n_unlabeled) - (
                    self.prior * y_unlabeled[positive].sum() / n_positive)

        # PU objective
        objective = positive_risk + unlabeled_risk

        # Non-negative PU learning (nnPU) adjustment
        if self.nnpu:
            if unlabeled_risk < -self.beta:
                objective = -self.gamma * unlabeled_risk
                total_loss = objective
            else:
                total_loss = objective
        else:
            total_loss = objective
        return total_loss
#
def pu_loss(x, t, prior, nnpu=True):
    return nnPULoss(prior=prior, nnpu=nnpu)(x, t)
#
model = GCN(in_channels=embedding_dim, hidden_channels1=512, hidden_channels2=256, hidden_channels3=128, dropout=0.5)

# Save initial weights for resetting between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
#scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
#
prior_pos = 0.1
nnpu = True
beta = 0
gamma = 1
# Instantiate the PU loss function
pu_loss_fn = nnPULoss(prior=prior_pos, nnpu=nnpu)
#
n_folds = 5
n_epochs = 100
#
#
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# Save initial model state for weight reset between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
# Initialize masks and a list to store spy indices for each fold
final_train_mask = np.zeros(len(labels_df), dtype=bool)
final_test_mask = test_mask.copy()
spy_indices_per_fold = []
results = []
# KFold cross-validation
for fold, (train_idx, spy_idx) in enumerate(kf.split(train_indices)):
    # Reset model weights for clean independent fold
    model.load_state_dict({k: v.clone() for k, v in initial_state.items()})
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    # Create a temporary mask for this fold
    fold_train_mask = np.zeros(len(labels_df), dtype=bool)
    fold_test_mask = test_mask.copy()  # Start with all unlabeled nodes in the test mask
    # Add 80% of the known labels to the train mask
    fold_train_mask[train_indices[train_idx]] = True
#
    fold_test_mask[train_indices[spy_idx]] = True
#
    fold_train_mask[train_indices[spy_idx]] = False
    # Save the spy indices for this fold
    spy_indices_per_fold.append(train_indices[spy_idx])
    final_train_mask = fold_train_mask
    final_test_mask = fold_test_mask
#
    best_val_loss = 10000.0
    patience = 100
    counter = 0
    fold_losses = []
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)

        if torch.isnan(out).any():
            print("out contains nan!")
        # Create label tensor with -1 for unlabeled nodes
        labels_tensor = torch.full(out.shape, -1, dtype=torch.float)  # Initialize with -1 for unlabeled
        labels_tensor[final_train_mask] = labels[final_train_mask]  # Set positive labels where available
        # Calculate the PU loss
        loss = pu_loss_fn(out, labels_tensor)
        if loss < -beta and nnpu:  # Ensure you use the same 'beta' and 'nnpu' parameters
            for param_group in optimizer.param_groups:
                param_group['lr'] = gamma * param_group['lr']
#
        loss.backward(retain_graph=True)
        optimizer.step()
        fold_losses.append(loss.item())
        #scheduler.step()
        # Evaluation every 25 epochs
        if (epoch + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                # Get predictions for the training set
                train_out = model(data.x, data.edge_index)[train_mask]
                train_preds = torch.sigmoid(train_out).numpy()
                # Apply the average probability as a threshold
                train_preds_binary = (train_preds >= 0.5).astype(int)
                all_out = model(data.x, data.edge_index)
                spy_out = all_out[train_indices[spy_idx]]
                spy_preds = torch.sigmoid(spy_out).numpy()
                spy_preds_binary = (spy_preds >= 0.5).astype(int)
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
                print(f'Epoch {epoch + 1}, fold: {fold}, Loss: {loss.item()}, Accuracy: {train_accuracy}, Recall: {recall:.2f}')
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
        plt.title("nnPU learning curve fold " + str(fold + 1))
        plt.tight_layout()
        lc_path = "/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/learning_curves/learning_curve_nnPU_fold" + str(fold + 1) + ".png"
        plt.savefig(lc_path, dpi=300)
        plt.close()
        print("Saved: " + lc_path)
    except Exception as e:
        print("Could not save learning curve: " + str(e))


    model.eval()
    with torch.no_grad():
        train_out = model(data.x, data.edge_index)[train_mask]
        train_preds = torch.sigmoid(train_out).numpy()
        train_preds_binary = (train_preds >= 0.5).astype(int)
        all_out = model(data.x, data.edge_index)
        probabilities = torch.sigmoid(all_out).numpy()
        spy_out = all_out[train_indices[spy_idx]]
        spy_preds = torch.sigmoid(spy_out).numpy()
        spy_preds_binary = (spy_preds >= 0.5).astype(int)
            #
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
            recall = 0.0  
#
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
#
        if isinstance(unknown_indices, torch.Tensor):
            unknown_indices = unknown_indices.numpy()
#
        for idx, prob in zip(unknown_indices, unknown_probabilities):
            gene_symbol = nodes_df.loc[nodes_df['NodeIndex'] == idx, 'GeneSymbol'].values[0]
            prob_value = prob.item() if hasattr(prob, "item") else float(prob)
            results.append({
                "NodeIndex": idx,
                "GeneSymbol": gene_symbol,
                f"fold_{fold}_prob": prob_value,
                f"fold_{fold}_recall": recall
            })

df_all_results = pd.DataFrame(results)

df_pivoted = df_all_results.groupby(["NodeIndex", "GeneSymbol"]).first().reset_index()

df_pivoted.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/nnPU_results_combined.xlsx', index=False)
