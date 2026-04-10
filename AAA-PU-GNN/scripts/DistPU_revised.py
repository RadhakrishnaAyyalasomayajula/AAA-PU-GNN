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
# Change the working directory
os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')

nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
edges_df.insert(0, 'EdgeIndex', range(1, 1 + len(edges_df)))
#
#
node_indices = nodes_df['NodeIndex'].values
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
# Mask for test set (nodes with unknown labels)
test_mask = ~known_labels
# train_indices = np.where(train_mask)[0]
test_indices = np.where(test_mask)[0]
print(len(test_indices))

edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)

# Create node features and labels tensors
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
embedding_dim = x.shape[1]
num_nodes = x.shape[0]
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
def R_lab_loss(y_pred, pos_indices, unlabeled_indices, prior_pos):
    # Average scores for labeled positives (using train_indices directly)
    pos_indices = torch.tensor(pos_indices, dtype=torch.long)
    unlabeled_indices = torch.tensor(unlabeled_indices, dtype=torch.long)
    pos_pred = y_pred[pos_indices]  # Predictions for labeled positive nodes
    R_L = torch.abs((pos_pred.mean() - 1))  # Mean prediction for positive nodes compared to 1
    if torch.isnan(pos_pred).any():
        print("pos_pred contains nan!")
    u_pred = y_pred[unlabeled_indices]
    R_U = torch.abs((u_pred.mean() - prior_pos))
    if torch.isnan(u_pred).any():
        print("u_pred contains nan!")
    R_lab = (2 * prior_pos * R_L) + (R_U)
#
    return R_lab
def entropy_loss(y_pred, unlabeled_indices):
    # Extract scores for unlabeled examples
    scores_unlabeled = y_pred[unlabeled_indices]
    scores_clamped = scores_unlabeled
    #scores_clamped = torch.clamp(scores_unlabeled, min=1e-7, max=1.0 - 1e-7)

    # Compute the entropy loss
    loss = -torch.mean(
        (1 - scores_clamped) * torch.log1p(-scores_clamped + 1e-5) +  # (1-s) * log(1-s)
        scores_clamped * torch.log(scores_clamped + 1e-5)    # s * log(s)
    )
    return loss

# Mixup Loss
def mixup_loss(y_pred, alpha, num_pairs=None):
    n = y_pred.size(0)  # Number of samples
    if num_pairs is None or num_pairs > n:
        num_pairs = n  # Default to all if not specified or more than available

    # Sample mixing coefficients from Beta distribution
    lambda_ = torch.tensor(np.random.beta(alpha, alpha, num_pairs)).to(y_pred.device)
    lambda_ = torch.max(lambda_.view(-1, 1), 1 - lambda_.view(-1, 1))  # Ensure lambda' is used

    # Randomly select pairs of indices
    indices = torch.randperm(n)[:num_pairs]  # Select num_pairs from permuted indices

    # Create mixed inputs
    x1_indices = torch.arange(num_pairs)
    x2_indices = indices

    # Get the predictions (soft labels) for the selected pairs
    s1 = y_pred[x1_indices]  # Predictions for the first set of nodes
    s2 = y_pred[x2_indices]  # Predictions for the second set of nodes
    s1 = s1.float()
    s2 = s2.float()
    # Create mixed predictions
    mixed_preds = lambda_ * s1 + (1 - lambda_) * s2  # Combine predictions
    mixed_preds = mixed_preds.float()
    mixed_preds = torch.clamp(mixed_preds, min=1e-5, max=1 - 1e-5)
    s1 = torch.clamp(s1, min=1e-5, max=1 - 1e-5)
    s2 = torch.clamp(s2, min=1e-5, max=1 - 1e-5)
#    print(f"Mixed Predictions Min: {mixed_preds.min().item()}, Max: {mixed_preds.max().item()}")
    # Compute the binary cross-entropy loss
    L_mix = (lambda_ * F.binary_cross_entropy(mixed_preds,  s1) +
             (1 - lambda_) * F.binary_cross_entropy(mixed_preds,  s2)).mean()
    # Compute entropy loss for mixed predictions
    L_ent_prime = -(F.binary_cross_entropy(mixed_preds, mixed_preds)).mean()
    return L_mix, L_ent_prime

# Overall Loss Function
def overall_loss(mu, nu, gamma, prior_pos, y_pred, pos_indices, unlabeled_indices, alpha, num_pairs=None):
    # Compute R_lab using the predictions and provided indices
    R_lab = R_lab_loss(y_pred, pos_indices, unlabeled_indices, prior_pos)
    # Compute entropy loss on unlabeled indices
    L_ent = entropy_loss(y_pred, unlabeled_indices)
    if torch.isnan(R_lab).any():
        print("R_lab contains nan!")
    if torch.isnan(L_ent).any():
        print("L_ent contains nan!")
    # Compute mixup loss and entropy loss for mixed predictions
    L_mix, L_ent_prime = mixup_loss(y_pred, alpha, num_pairs=None)
    # Combine all losses
    total_loss = R_lab + (mu * L_ent) + (nu * L_mix) + (gamma * L_ent_prime)
#
    return total_loss

class OverallLoss:
    def __init__(self, mu, nu, gamma, prior_pos):
        self.mu = mu
        self.nu = nu
        self.gamma = gamma
        self.prior_pos = prior_pos

    def __call__(self, y_pred, pos_indices, unlabeled_indices, alpha, num_pairs=None):
        # Call the overall_loss function
        return overall_loss(self.mu, self.nu, self.gamma, self.prior_pos, y_pred, pos_indices, unlabeled_indices, alpha, num_pairs=None)

model = GCN(in_channels=embedding_dim, hidden_channels1=512, hidden_channels2=256, hidden_channels3=128, dropout=0.5)

# Save initial weights for resetting between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
#scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
mu = 0.05
nu = 2
gamma = 0.20
alpha = 0.5
prior_pos = 0.1
overall_loss_criterion = OverallLoss(mu, nu, gamma, prior_pos)
#
n_folds = 5
n_epochs = 500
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

        if torch.isnan(out).any():
            print("out contains nan!")
        # Create label tensor with -1 for unlabeled nodes
        labels_tensor = torch.full(out.shape, 0, dtype=torch.float)  # Initialize with -1 for unlabeled
        labels_tensor[final_train_mask] = labels[final_train_mask]  # Set positive labels where available
        # Calculate the PU loss
        loss = overall_loss_criterion(out, train_indices_fold, test_indices_fold, alpha, num_pairs=None)
#
        loss.backward(retain_graph=True)
        optimizer.step()
        fold_losses.append(loss.item())
        #scheduler.step()
        # Evaluation every 25 epochs
        if (epoch + 1) % 25 == 0:
            model.eval()
            with torch.no_grad():
                # Get predictions for the training set
                train_out = model(data.x, data.edge_index)[train_mask]
                # Apply the average probability as a threshold
                train_preds_binary = (train_out >= 0.5).int()
                all_out = model(data.x, data.edge_index)
                spy_out = all_out[train_indices[spy_idx]]

                spy_preds_binary = (spy_out >= 0.5).int()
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
        plt.title("DistPU learning curve fold " + str(fold + 1))
        plt.tight_layout()
        lc_path = "/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/learning_curves/learning_curve_DistPU_fold" + str(fold + 1) + ".png"
        plt.savefig(lc_path, dpi=300)
        plt.close()
        print("Saved: " + lc_path)
    except Exception as e:
        print("Could not save learning curve: " + str(e))


    model.eval()
    with torch.no_grad():
        train_out = model(data.x, data.edge_index)[train_mask]
        train_preds = train_out
        # Apply the average probability as a threshold
        train_preds_binary = (train_preds >= 0.5).int()
        all_out = model(data.x, data.edge_index)
        probabilities = all_out
        spy_out = all_out[train_indices[spy_idx]]
        spy_preds = spy_out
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

# Pivot the DataFrame so each fold's probability is in a separate column
df_pivoted = df_all_results.groupby(["NodeIndex", "GeneSymbol"]).first().reset_index()

# Save the DataFrame to an Excel file
df_pivoted.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/DistPU_results_combined.xlsx', index=False)