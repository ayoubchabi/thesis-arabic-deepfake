import os
import json
import pandas as pd
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR
OUTPUT_FILE = ROOT_DIR / "final_master_summary.json"

def get_data_stats(filename):
    path = DATA_DIR / filename
    if not path.exists():
        return {"error": "File not found"}
    
    total = 0
    ai_count = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    doc = json.loads(line)
                    for seg in doc.get("segments", []):
                        total += 1
                        if seg.get("label") == "AI":
                            ai_count += 1
                except:
                    pass
    
    return {
        "total_sentences": total,
        "ai_sentences": ai_count,
        "human_sentences": total - ai_count,
        "ai_ratio_percentage": round((ai_count / total * 100), 2) if total > 0 else 0
    }

def read_csv_if_exists(filename):
    path = RESULTS_DIR / filename
    if path.exists():
        return pd.read_csv(path).to_dict(orient="records")
    return []

def main():
    print("Compiling all results into a single JSON file...")
    
    final_data = {
        "1_Dataset_Generation": {
            "Low_Temperature": get_data_stats("dataset_temp_low.jsonl"),
            "Medium_Temperature": get_data_stats("dataset_temp_medium.jsonl"),
            "High_Temperature": get_data_stats("dataset_temp_high.jsonl")
        },
        "2_Hyperparameter_Tuning": read_csv_if_exists("tuning_results.csv"),
        "3_Cross_Validation": {
            "Folds_Details": read_csv_if_exists("cv_results_arabert_medium.csv"),
            "Summary_Metrics": read_csv_if_exists("cv_summary_arabert_medium.csv")
        },
        "4_Cross_Temperature_Generalization": read_csv_if_exists("cross_temp_results_arabert.csv"),
        "5_Multi_Seed_Robustness": read_csv_if_exists("multi_seed_results_arabert.csv"),
        "6_Per_Distortion_Type_F1": {
            "Low": read_csv_if_exists("per_distortion_f1_arabert_low.csv"),
            "Medium": read_csv_if_exists("per_distortion_f1_arabert_medium.csv"),
            "High": read_csv_if_exists("per_distortion_f1_arabert_high.csv")
        },
        "7_XAI_Temperature_Comparison": read_csv_if_exists("xai_temperature_results_arabert.csv"),
        "8_XAI_Cross_Model_Comparison": read_csv_if_exists("xai_cross_model_results.csv"),
        "9_XAI_AOPC_Faithfulness": read_csv_if_exists("xai_aopc_results.csv"),
        "10_XAI_Explanation_Stability": read_csv_if_exists("xai_stability_results.csv"),
        "11_Baselines_Holdout": read_csv_if_exists("baseline_holdout_results.csv"),
        "12_Baselines_CV": read_csv_if_exists("baseline_cv_results.csv")
    }
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, ensure_ascii=False, indent=4)
        
    print(f"\n[SUCCESS] All results have been merged into:\n{OUTPUT_FILE}")
    print("You can now open this file to see every single metric from your thesis pipeline.")

if __name__ == "__main__":
    main()
