"""
JOB 4 — Random Walk with Restart (RWR) Baseline
Answers: Editor comment 5 (baseline comparisons) and Editor comment 6 (overfitting/ablation)

TIME: ~10 minutes to run (no training needed)
LAUNCH: Any time after Job 1 fixes. Does not depend on Job 2.
OUTPUT: ../Results/RWR_baseline.xlsx
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import pandas as pd
import numpy as np
import os
import networkx as nx
from sklearn.metrics import average_precision_score

os.chdir('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Scripts')

# ============================================================
# Load data
# ============================================================
print("Loading data...")
nodes_df = pd.read_csv('../CuratedData/LargestComponents/Nodes_with_properties_FC.csv')
edges_df = pd.read_csv('../CuratedData/LargestComponents/Edges_with_nodeproperties_FC.csv')
nodes_df.drop(columns=['PAD', 'AMI', 'Stroke', 'HeartFailure', 'UniProt ID', 'Label'],
              inplace=True, errors='ignore')

print(f"Nodes: {len(nodes_df)}, Edges: {len(edges_df)}")

# ============================================================
# Build graph
# ============================================================
print("Building PPI graph...")
G = nx.Graph()
edge_list = edges_df[['Index1', 'Index2']].values.tolist()
G.add_edges_from(edge_list)
print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ============================================================
# Known AAA positives — your 241 training proteins
# ============================================================
known_positives = nodes_df[nodes_df['AAA'] == 1]['NodeIndex'].tolist()
print(f"Known AAA positives (training set): {len(known_positives)}")

# ============================================================
# Build personalisation vector — uniform over positives
# ============================================================
all_nodes = list(G.nodes())
personalization = {n: 0.0 for n in all_nodes}
positives_in_graph = [p for p in known_positives if p in G.nodes()]
for idx in positives_in_graph:
    personalization[idx] = 1.0 / len(positives_in_graph)

print(f"Positives in graph: {len(positives_in_graph)}")

# ============================================================
# Run RWR (PageRank with personalisation = RWR)
# ============================================================
print("Running Random Walk with Restart...")
rwr_scores = nx.pagerank(
    G,
    alpha=0.85,           # restart probability = 1 - alpha = 0.15
    personalization=personalization,
    max_iter=200,
    tol=1.0e-6,
    weight=None           # unweighted (use 'weight' for weighted edges)
)
print("RWR complete.")

# ============================================================
# Rank unlabeled nodes only
# ============================================================
unlabeled_indices = nodes_df[nodes_df['AAA'] != 1]['NodeIndex'].tolist()
rwr_ranked = sorted(
    [(n, rwr_scores.get(n, 0.0)) for n in unlabeled_indices],
    key=lambda x: x[1],
    reverse=True
)

# ============================================================
# Save results
# ============================================================
rwr_df = pd.DataFrame(rwr_ranked, columns=['NodeIndex', 'RWR_score'])
rwr_df = rwr_df.merge(nodes_df[['NodeIndex', 'GeneSymbol']], on='NodeIndex', how='left')
rwr_df = rwr_df[['NodeIndex', 'GeneSymbol', 'RWR_score']]

# Normalise scores to 0-1 for comparison with model probabilities
rwr_df['RWR_score_norm'] = (
    (rwr_df['RWR_score'] - rwr_df['RWR_score'].min()) /
    (rwr_df['RWR_score'].max() - rwr_df['RWR_score'].min())
)

rwr_df.to_excel('/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision/RWR_baseline.xlsx', index=False)
print(f"\nSaved: ../Results/RWR_baseline.xlsx")

# ============================================================
# Report top 20
# ============================================================
print("\nTop 20 RWR predictions:")
print(rwr_df.head(20)[['GeneSymbol', 'RWR_score']].to_string(index=False))

# ============================================================
# Compute recall on spy set for fair comparison
# Uses same logic as your main models
# ============================================================
from sklearn.model_selection import KFold

labels_df = nodes_df[['AAA']].copy()
labels_df.replace(0, np.nan, inplace=True)
known_labels = labels_df.notna().any(axis=1)
known_labels_indices = np.where(known_labels)[0]
test_mask = ~known_labels

kf = KFold(n_splits=5, shuffle=True, random_state=42)
recalls = []
auprcs = []

print("\nComputing spy-set recall and AUPRC across 5 folds...")
for fold, (train_idx, spy_idx) in enumerate(kf.split(known_labels_indices)):
    spy_indices = known_labels_indices[spy_idx]
    spy_labels = np.ones(len(spy_indices))  # all spies are true positives

    # RWR scores for spy indices
    spy_node_indices = nodes_df.iloc[spy_indices]['NodeIndex'].values
    spy_scores = np.array([rwr_scores.get(n, 0.0) for n in spy_node_indices])

    # Recall at threshold 0.5 (normalised)
    max_score = rwr_df['RWR_score'].max()
    threshold = max_score * 0.5
    spy_preds = (spy_scores >= threshold).astype(int)

    tp = ((spy_preds == 1) & (spy_labels == 1)).sum()
    fn = ((spy_preds == 0) & (spy_labels == 1)).sum()
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    recalls.append(recall)

    # AUPRC
    if len(np.unique(spy_labels)) > 1:
        auprc = average_precision_score(spy_labels, spy_scores)
    else:
        auprc = 0.0
    auprcs.append(auprc)

    print(f"  Fold {fold+1}: Recall={recall:.3f}, AUPRC={auprc:.3f}")

print(f"\nRWR Mean Recall: {np.mean(recalls):.3f} ± {np.std(recalls):.3f}")
print(f"RWR Mean AUPRC:  {np.mean(auprcs):.3f} ± {np.std(auprcs):.3f}")

# ============================================================
# Compare top-100 overlap with your 19 final proteins
# ============================================================
final_19 = [
    'SERPINE1', 'SERPINF2', 'SERPINA5', 'LUM', 'VCAM1',
    'LAMB1', 'LAMC1', 'COL6A3', 'ITGA1', 'ITGA2', 'ITGA2B',
    'ITGA3', 'ITGAV', 'ITGA10', 'ITGA11', 'ITGB1', 'ITGB2',
    'ITGB3', 'ITGB4'
]

rwr_top100 = set(rwr_df.head(100)['GeneSymbol'].tolist())
overlap_19 = rwr_top100 & set(final_19)
print(f"\nRWR top-100 overlap with your 19 final proteins: {len(overlap_19)}")
print(f"Overlapping proteins: {overlap_19}")

# ============================================================
# Summary for manuscript table
# ============================================================
print("\n" + "="*50)
print("SUMMARY FOR BASELINE COMPARISON TABLE")
print("="*50)
print(f"Method: Random Walk with Restart (RWR)")
print(f"Mean Recall: {np.mean(recalls):.3f} ± {np.std(recalls):.3f}")
print(f"Mean AUPRC:  {np.mean(auprcs):.3f} ± {np.std(auprcs):.3f}")
print(f"Top-100 overlap with final 19: {len(overlap_19)}/19")
