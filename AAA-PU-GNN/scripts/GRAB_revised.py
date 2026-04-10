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
# Load node and edge data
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
#

labels_df = nodes_df[['AAA']].copy()  # Using .copy() to avoid SettingWithCopyWarning
labels_df.replace(0, -1, inplace=True)
labels = labels_df.applymap(lambda x: 1 if x == 1 else -1).values
labels = torch.tensor(labels, dtype=torch.float)

known_labels = labels_df.applymap(lambda x: x == 1).any(axis=1)  # Nodes with positive labels (1)
unlabeled_labels = labels_df.applymap(lambda x: x == -1).any(axis=1)  # Nodes with unlabeled (-1)

known_labels_indices = np.where(known_labels)[0]
unlabeled_labels_indices = np.where(unlabeled_labels)[0]
#
train_indices = known_labels_indices
train_mask = np.zeros(len(labels_df), dtype=bool)
train_mask[train_indices] = True
print(len(train_indices))
#
test_indices = unlabeled_labels_indices
test_mask = np.zeros(len(labels_df), dtype=bool)
test_mask[test_indices] = True
test_indices = np.where(test_mask)[0]
print(len(test_indices))
# Process edge indices
edge_index = torch.tensor(edges_df[['Index1', 'Index2']].values.T, dtype=torch.long)
edge_attr = torch.tensor(edges_df['score'].values, dtype=torch.float).unsqueeze(1)

# Create node features and labels tensors
data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
embedding_dim = x.shape[1]
num_nodes = x.shape[0]
print(embedding_dim)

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


class Grab:
    def __init__(self, model, epsilon, K, tol, max_prior_probability):
        self.model = model
        self.epsilon = epsilon
        self.K = K
        self.tol = tol

    def loopy_belief_propagation(self, edge_index, beliefs, node_potential, edge_potential):
        num_edges = edge_index.shape[1]
        messages = torch.full((num_edges, 2), 0.5, device=edge_index.device)  # Initialize messages for edges on GPU

        for iteration in range(self.K):
            new_messages = messages.clone()

            for j in range(num_edges):
                src, dst = edge_index[:, j]  # src is the sender, dst is the receiver

                # Gather all incoming edges to 'dst' except the current edge 'j'
                incoming_edges = (edge_index[1] == dst) & (torch.arange(num_edges, device=edge_index.device) != j)
                incoming_messages = messages[incoming_edges]

                # Compute the product of incoming messages (strictly as in the paper, no checks or neutral element)
                incoming_product = torch.prod(incoming_messages, dim=0)

                msg_from_src = torch.zeros(2, device=edge_index.device)
                for v in [0, 1]:  # v represents the state in {+1, -1}
                    msg_sum = 0  # Initialize sum for the message to state v
                    for u in [0, 1]:  # u represents the state of the source node
                        # Calculate the edge potential based on the states u and v
                        edge_potential_uv = edge_potential[u, v]

                        # Calculate the product of incoming messages for state u
                        incoming_product_u = incoming_product[u]

                        # Sum the contributions for the message
                        msg_sum += node_potential[src][u] * edge_potential_uv * incoming_product_u

                    # Store the computed message for state v
                    msg_from_src[v] = msg_sum
                msg_from_src /= msg_from_src.sum()  # Normalize
                new_messages[j] = msg_from_src

            #            print(f"New messages at iteration {iteration}: {new_messages}")
            # Check for convergence
            if torch.max(torch.abs(new_messages - messages)) < self.tol:
                print(f"Converged after {iteration + 1} iterations.")
                break

            messages = new_messages

            if iteration == self.K - 1:
                print(f"Reached maximum iterations: {self.K}")
                break

        # Update beliefs based on the new messages (no normalization)
        for j in range(beliefs.shape[0]):
            # Get potential for the node
            phi_j = node_potential[j]

            # Compute the product of incoming messages for each state
            incoming_messages = messages[edge_index[1] == j]  # Gather all incoming messages to node 'j'
            product_positive = phi_j[1] * torch.prod(incoming_messages[:, 1], dim=0)  # m_j(+1)
            product_negative = phi_j[0] * torch.prod(incoming_messages[:, 0], dim=0)  # m_j(-1)
            denominator = product_positive + product_negative
            #print(denominator)
            # Update belief for positive and negative states
            beliefs[j, 0] = product_negative / denominator
            #print(beliefs[train_indices, 0])
            beliefs[j, 1] = product_positive / denominator
            #print(beliefs[train_indices, 1])
        return beliefs
    #
    def check_nan_inf(self, tensor, name="Tensor"):
        if torch.isnan(tensor).any():
            print(f"{name} contains NaN values!")
        if torch.isinf(tensor).any():
            print(f"{name} contains Inf values!")

    #
    def train(self, data, train_indices, unlabeled_indices, num_nodes, optimizer, num_epochs, max_prior_probability):
        prior_p = 0
        #beliefs = torch.full((num_nodes, 2), 0.5)
        beliefs = torch.zeros((num_nodes, 2))
        #beliefs = torch.rand(num_nodes, 2)
        node_potential = torch.zeros((num_nodes, 2))  # Start with zeros

        # Set potentials for positive (labeled) nodes (P)
        node_potential[train_indices, 1] = 1  # φi(+1) = 1
        node_potential[train_indices, 0] = 0  # φi(−1) = 0

        # Set potentials for unlabeled nodes (U)
        node_potential[unlabeled_indices, 1] = prior_p  # φi(+1) = π̂p
        node_potential[unlabeled_indices, 0] = 1 - prior_p  # φi(−1) = 1 − π̂p

        edge_potential = torch.tensor([[self.epsilon, 1 - self.epsilon], [1 - self.epsilon, self.epsilon]])

        self.loss_history = []
        loss_history = self.loss_history

        previous_loss = float('inf')  # Initialize previous loss to infinity

        for epoch in range(num_epochs):
            #print(prior_p)
            beliefs = self.loopy_belief_propagation(data.edge_index, beliefs, node_potential, edge_potential)

            # Get predictions from the model
            y_pred = self.model(data.x, data.edge_index)

            self.check_nan_inf(y_pred, "y_pred")
            self.check_nan_inf(beliefs, "beliefs")

            # Compute the loss
            P_loss = -torch.log(y_pred[train_indices] + 1e-10).mean()
            U_loss = -torch.mean(
                beliefs[unlabeled_indices][:, 0] * torch.log(1 - y_pred[unlabeled_indices] + 1e-10) +
                beliefs[unlabeled_indices][:, 1] * torch.log(y_pred[unlabeled_indices] + 1e-10)
            )
            total_loss = P_loss + U_loss
            print("P_loss:", P_loss)
            print("U_loss:", U_loss)
            if torch.isnan(P_loss):
                print("P_loss is NaN")
            if torch.isnan(U_loss):
                print("U_loss is NaN")
            loss_history.append(total_loss.item())
            #if total_loss > previous_loss:
            #    print(f"Loss increased at epoch {epoch + 1}. Stopping training.")
            #    break
            previous_loss = total_loss  # Update previous loss

            # Update prior and node potentials
            prior_p_new = min((y_pred[unlabeled_indices] > 0.5).float().mean().item(), max_prior_probability)
            tolerance = 1e-3 # or some small value
            #if abs(prior_p_new - prior_p) < tolerance:
            #    break
            prior_p = prior_p_new

            # Update node potentials based on the new prior
            node_potential[unlabeled_indices, 1] = prior_p  # Update positive potential
            node_potential[unlabeled_indices, 0] = 1 - prior_p  # Update negative potential

            # Backpropagation
            optimizer.zero_grad()
            total_loss.backward(retain_graph=True)
            optimizer.step()
            # Print loss and accuracy every 25 epochs
            #            if (epoch + 1) % 25 == 0:
            # Calculate accuracy on the training set
            train_preds = (y_pred[train_indices] >= 0.5).float()
            train_labels = torch.ones(len(train_indices), dtype=torch.float)  # Adjust according to your actual labels
            train_accuracy = (train_preds == train_labels).float().mean().item()
            print(f'Epoch {epoch + 1}, Loss: {total_loss.item()}, Accuracy: {train_accuracy}')


model = GCN(in_channels=embedding_dim, hidden_channels1=512, hidden_channels2=256, hidden_channels3=128, dropout=0.5)

# Save initial weights for resetting between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
num_epochs = 50
n_folds = 5
epsilon = 0.6 # Try different values ranging from 0.5 to 0.9
K = 30
tol = 1e-3
max_prior = 0.05
grab = Grab(model, epsilon, K, tol, max_prior)
#
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# Save initial model state for weight reset between folds
initial_state = {k: v.clone() for k, v in model.state_dict().items()}
# Initialize masks and a list to store spy indices for each fold
final_train_mask = np.zeros(len(labels_df), dtype=bool)
final_test_mask = test_mask.copy()  # Start with all unlabeled nodes in the test mask
spy_indices_per_fold = []  # List to store spy indices for each fold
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
    # Add the spy set (20%) to the test mask
    fold_test_mask[train_indices[spy_idx]] = True
    fold_train_mask[train_indices[spy_idx]] = False
    print(len(fold_train_mask))
    print(len(fold_test_mask))
    spy_indices_per_fold.append(train_indices[spy_idx])

    final_train_indices = np.where(fold_train_mask)[0]  # Indices where mask is True
    final_test_indices = np.where(fold_test_mask)[0]   # Indices where mask is True

    fold_losses = []
    grab.train(data, final_train_indices, final_test_indices, num_nodes, optimizer, num_epochs, max_prior)
    fold_losses = list(grab.loss_history) if hasattr(grab, "loss_history") else fold_losses
    fold_losses = grab.loss_history if hasattr(grab, "loss_history") else []
    #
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
        plt.title("GRAB learning curve fold " + str(fold + 1))
        plt.tight_layout()
        lc_path = "/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/learning_curves/learning_curve_GRAB_fold" + str(fold + 1) + ".png"
        plt.savefig(lc_path, dpi=300)
        plt.close()
        print("Saved: " + lc_path)
    except Exception as e:
        print("Could not save learning curve: " + str(e))


    model.eval()
    with torch.no_grad():
        train_out = model(data.x, data.edge_index)[train_mask]
        # Apply the average probability as a threshold
        train_preds_binary = (train_out >= 0.5).int()
        probabilities = model(data.x, data.edge_index)
        spy_out = probabilities[train_indices[spy_idx]]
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
        n_spies = true_positives + false_negatives
        print(n_spies)
        # Compute recall
        if n_spies > 0:
            recall = true_positives / (true_positives + false_negatives)
        else:
            recall = 0.0
        #
        # If probabilities is a torch tensor, convert it to numpy array
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        #
        # Convert unknown_indices to numpy if it is a torch tensor
        if isinstance(unknown_indices, torch.Tensor):
            unknown_indices = unknown_indices.numpy()
        #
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
#=
df_all_results = pd.DataFrame(results)

df_pivoted = df_all_results.groupby(["NodeIndex", "GeneSymbol"]).first().reset_index()

df_pivoted.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/GRAB_results_combined.xlsx', index=False)