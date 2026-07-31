import json

path = r"C:\Users\dell\Desktop\ppfe\final_master_summary.json"
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("--- DATASET GENERATION ---")
for temp, stats in data["1_Dataset_Generation"].items():
    print(f"  {temp}: {stats}")

print("\n--- HYPERPARAMETER TUNING (Best per model/temp) ---")
tuning = data["2_Hyperparameter_Tuning"]
groups = {}
for t in tuning:
    key = (t["model"], t["dataset"])
    if key not in groups or t["test_accuracy"] > groups[key]["test_accuracy"]:
        groups[key] = t
for key, t in sorted(groups.items()):
    print(f"  Model: {key[0]} | Temp: {key[1]} | Config: {t['config']} | Lr: {t['lr']} | WD: {t['wd']} | Dropout: {t['dropout']} | Freeze: {t['freeze']}")
    print(f"    => Test Acc: {t['test_accuracy']*100:.2f}% | F1 AI: {t['test_f1_ai']*100:.2f}% | F1 Human: {t['test_f1_human']*100:.2f}%")

print("\n--- CROSS VALIDATION (AraBERT Medium) ---")
cv_sum = data["3_Cross_Validation"]["Summary_Metrics"][0]
print(f"  5-Fold Mean Acc: {cv_sum['accuracy_mean']*100:.2f}% (std: {cv_sum['accuracy_std']*100:.2f}%)")
print(f"  5-Fold Mean F1 AI: {cv_sum['f1_ai_mean']*100:.2f}% (std: {cv_sum['f1_ai_std']*100:.2f}%)")
print(f"  5-Fold Mean AUC-ROC: {cv_sum['auc_roc_mean']*100:.2f}% (std: {cv_sum['auc_roc_std']*100:.2f}%)")

print("\n--- CROSS TEMPERATURE GENERALIZATION ---")
for row in data["4_Cross_Temperature_Generalization"]:
    print(f"  Train: {row['train_temp'].upper()} -> Test: {row['test_temp'].upper()} | Acc: {row['test_accuracy']*100:.2f}% | F1 AI: {row['test_f1_ai']*100:.2f}% | F1 Human: {row['test_f1_human']*100:.2f}%")

print("\n--- MULTI-SEED ROBUSTNESS (AraBERT Medium) ---")
for row in data["5_Multi_Seed_Robustness"]:
    print(f"  Seed: {row['seed']} | Acc: {row['test_accuracy']*100:.2f}% | F1 AI: {row['test_f1_ai']*100:.2f}%")

print("\n--- PER-DISTORTION F1 (AraBERT) ---")
for temp in ["Low", "Medium", "High"]:
    print(f"  {temp} Temperature:")
    dist_list = data["6_Per_Distortion_Type_F1"][temp]
    for dist in dist_list:
        print(f"    - {dist['distortion']}: F1 = {dist['f1_ai']*100:.2f}% (N = {dist['n_ai']})")

print("\n--- BASELINES (TF-IDF + LR/SVM on Medium) ---")
print("  CV Baselines:")
for row in data["12_Baselines_CV"]:
    print(f"    - {row['model']}: Mean Acc = {row['accuracy_mean']*100:.2f}% | Mean F1 AI = {row['f1_ai_mean']*100:.2f}% | Mean AUC = {row['auc_roc_mean']*100:.2f}%")
print("  Holdout Baselines:")
for row in data["11_Baselines_Holdout"]:
    print(f"    - {row['model']}: Acc = {row['accuracy']*100:.2f}% | F1 AI = {row['f1_ai']*100:.2f}% | AUC = {row['auc_roc']*100:.2f}%")

print("\n--- XAI METRICS SUMMARY (AraBERT) ---")
xai_temp = data["7_XAI_Temperature_Comparison"]
# Let's average XAI metrics by Temperature and XAI method if possible, or just print a few key entries
# In xai_temp, we have lime_faithfulness_aopc, attention_faithfulness_aopc, shap_faithfulness_aopc, etc.
# Let's compute average faithfulness (AOPC) and sparsity for Lime, Attention, Shap
for temp in ["low", "medium", "high"]:
    temp_rows = [r for r in xai_temp if r["temperature"] == temp]
    if temp_rows:
        avg_lime_aopc = sum(float(r["lime_faithfulness_aopc"]) for r in temp_rows) / len(temp_rows)
        avg_attn_aopc = sum(float(r["attention_faithfulness_aopc"]) for r in temp_rows) / len(temp_rows)
        avg_shap_aopc = sum(float(r["shap_faithfulness_aopc"]) for r in temp_rows) / len(temp_rows)
        
        avg_lime_sparsity = sum(float(r["lime_sparsity"]) for r in temp_rows) / len(temp_rows)
        avg_attn_sparsity = sum(float(r["attention_sparsity"]) for r in temp_rows) / len(temp_rows)
        avg_shap_sparsity = sum(float(r["shap_sparsity"]) for r in temp_rows) / len(temp_rows)
        
        print(f"  {temp.upper()} Temp Faithfulness (AOPC - higher is better):")
        print(f"    - LIME: {avg_lime_aopc:.4f} | SHAP: {avg_shap_aopc:.4f} | Attention: {avg_attn_aopc:.4f}")
        print(f"  {temp.upper()} Temp Sparsity (Gini - higher is more concise):")
        print(f"    - LIME: {avg_lime_sparsity:.4f} | SHAP: {avg_shap_sparsity:.4f} | Attention: {avg_attn_sparsity:.4f}")
