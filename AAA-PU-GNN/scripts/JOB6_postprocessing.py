import pandas as pd
import numpy as np
import os

RESULTS = '/net/beegfs/users/P089762/VasculaidKG/VasculaidKG/CuratedData/Proteins/AAA/Results/rebuttal_revision'

final_19 = ['SERPINE1','SERPINF2','SERPINA5','LUM','VCAM1','LAMB1','LAMC1',
            'COL6A3','ITGA1','ITGA2','ITGA2B','ITGA3','ITGAV','ITGA10',
            'ITGA11','ITGB1','ITGB2','ITGB3','ITGB4']

models = ['PUGNN','nnPU','GRAB','DistPU']

all_top100 = {}
for model in models:
    df = pd.read_excel(f'{RESULTS}/{model}_results_combined.xlsx')
    prob_cols = [c for c in df.columns if 'prob' in c]
    df['mean_prob'] = df[prob_cols].mean(axis=1)
    top100 = df.nlargest(100, 'mean_prob')['GeneSymbol'].tolist()
    all_top100[model] = set(top100)
    print(f"{model}: top 100 loaded")

union_all = set()
for s in all_top100.values():
    union_all.update(s)
print(f"\nUnion of top-100 across all models: {len(union_all)} proteins")

agreement = {}
for protein in union_all:
    count = sum(1 for model in models if protein in all_top100[model])
    agreement[protein] = count

agreement_df = pd.DataFrame([
    {'GeneSymbol': p, 'models_agreeing': agreement[p], 'in_final_19': p in final_19}
    for p in union_all
]).sort_values('models_agreeing', ascending=False)

novel_module = agreement_df[
    (agreement_df['models_agreeing'] >= 2) &
    (~agreement_df['in_final_19'])
].copy()

print(f"\n=== NOVEL MODULE (>=2 models, not in final 19) ===")
print(f"Total novel candidates: {len(novel_module)}")
print(novel_module[['GeneSymbol','models_agreeing']].to_string())

print(f"\n=== PROTEINS IN FINAL 19 WITH MODEL AGREEMENT ===")
final_agreement = agreement_df[agreement_df['in_final_19']]
print(final_agreement[['GeneSymbol','models_agreeing']].to_string())

agreement_df.to_excel(f'{RESULTS}/model_agreement_all.xlsx', index=False)
novel_module.to_excel(f'{RESULTS}/novel_module_candidates.xlsx', index=False)

print(f"\n=== SUMMARY FOR REBUTTAL ===")
print(f"Union of top-100 predictions: {len(union_all)}")
print(f"Final 19 after enrichment filtering: 19")
print(f"Removed by filtering: {len(union_all) - 19}")
print(f"Novel high-confidence candidates (>=2 models, not in final 19): {len(novel_module)}")
print(f"Novel module list: {novel_module['GeneSymbol'].tolist()}")
