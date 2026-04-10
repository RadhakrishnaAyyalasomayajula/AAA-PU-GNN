# AAA-PU-GNN: Graph Neural Networks for AAA Biomarker Discovery

This repository contains the code and data for the paper: Graph Neural Networks Reveal Candidate Protein Biomarkers Underlying Abdominal Aortic Aneurysm Biology

## Repository Structure

- scripts/ — Training and evaluation scripts
- data/ — PPI network node and edge files
- results/ — Model prediction outputs

## Scripts

- nnPU_revised.py — nnPU model training with 5-fold cross-validation
- GRAB_revised.py — GRAB model training with dynamic prior estimation
- DistPU_revised.py — DistPU model training
- PUGNN_revised.py — PUGNN model training with message-passing
- JOB4_RWR_baseline.py — Random walk with restart baseline
- JOB5_MLP_baseline.py — Feature-only MLP baseline
- GCN_graphonly.py — Graph-only GCN ablation
- prior_sensitivity.py — Prior sensitivity analysis
- spy_sensitivity.py — Spy proportion sensitivity analysis
- sensitivity_all_models.py — Combined sensitivity analysis across all models
- JOB6_postprocessing.py — Post-processing and candidate protein extraction

## Data

- data/Nodes_with_properties_FC.csv — PPI network node properties including protein embeddings and AAA labels
- data/Edges_with_nodeproperties_FC.csv — PPI network edge list with STRING confidence scores

## Results

- results/model_agreement_all.xlsx — Model agreement scores for all 199 candidate proteins
- results/PUGNN_results_combined.xlsx — PUGNN prediction scores across all folds
- results/nnPU_results_combined.xlsx — nnPU prediction scores across all folds
- results/GRAB_results_combined.xlsx — GRAB prediction scores across all folds
- results/DistPU_results_combined.xlsx — DistPU prediction scores across all folds
- results/RWR_baseline.xlsx — Random walk with restart baseline scores

## Requirements

torch, torch-geometric, pandas, numpy, scikit-learn, openpyxl

## Usage

conda activate pyg
python scripts/nnPU_revised.py

## Citation

If you use this code or data please cite our paper.

## Contact

For questions please open a GitHub issue or contact the corresponding author.
