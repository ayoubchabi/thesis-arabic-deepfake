# Refresh ppfe_experiments_bundle from source projects.
# Excludes checkpoints, model weights, venv, and markdown (except README/PLAN at root).

$dest = Split-Path -Parent $MyInvocation.MyCommand.Path
$v2 = "d:\PFE_2026_Research_v2"
$ppfe = "C:\Users\dell\Desktop\ppfe"
$gpu = "C:\Users\dell\Downloads\Telegram Desktop\pppfe\ppfe_gpu"

Write-Host "Destination: $dest"

$dirs = @(
    "$dest\code\common", "$dest\code\baselines", "$dest\code\full_finetune",
    "$dest\code\lora", "$dest\code\xai", "$dest\code\utilities",
    "$dest\results\01_baselines", "$dest\results\02_full_finetune",
    "$dest\results\03_lora_standard", "$dest\results\04_lora_smart",
    "$dest\results\05_lora_mixed", "$dest\results\06_contrastive",
    "$dest\results\07_xai_full_finetune", "$dest\results\08_xai_lora_naopc",
    "$dest\results\10_predictions_and_errors",
    "$dest\figures\full_finetune", "$dest\figures\lora_xai",
    "$dest\data", "$dest\logs", "$dest\state"
)
foreach ($d in $dirs) { New-Item -ItemType Directory -Path $d -Force | Out-Null }

Copy-Item "$v2\README.md" "$dest\README.md" -Force
Copy-Item "$v2\PLAN.md" "$dest\PLAN.md" -Force
Copy-Item "$v2\requirements.txt" "$dest\requirements.txt" -Force -ErrorAction SilentlyContinue

function Copy-First($names, $targetDir, $sources) {
    foreach ($f in $names) {
        foreach ($src in $sources) {
            $p = Join-Path $src $f
            if (Test-Path $p) { Copy-Item $p (Join-Path $targetDir $f) -Force; break }
        }
    }
}

Copy-First @("config.py","data_loader.py","run_safe.py","preprocess_raw.py","generate_datasets.py") "$dest\code\common" @($ppfe, "$v2\src")
Copy-Item "$gpu\config.py" "$dest\code\lora\config_lora_gpu.py" -Force -ErrorAction SilentlyContinue

Copy-First @("experiment_baselines.py","xai_baselines.py") "$dest\code\baselines" @($ppfe)
Copy-First @("experiment_tuning.py","experiment_cv.py","experiment_cross_temp.py","experiment_multi_seed.py","experiment_errors_by_temp.py","evaluate_best.py") "$dest\code\full_finetune" @($ppfe, "$v2\src")
Copy-First @("experiment_lora.py","experiment_lora_smart.py","run_mixed_temp.py","run_contrastive.py","run_lora_all.py","run_xai_eval.py","analyze_results.py","make_xai_figures.py") "$dest\code\lora" @($gpu, $ppfe)
Copy-First @("xai_temperature_comparison.py","xai_cross_model.py","xai_aopc.py","xai_stability.py","xai_fix.py") "$dest\code\xai" @($ppfe, "$v2\src")
Copy-First @("run_all.py","report_results.py","compile_all_results.py","plotting_v2.py","validate_environment.py","consolidate_results.py","generate_figures.py") "$dest\code\utilities" @($ppfe, "$v2\src")

Copy-First @("baseline_holdout_results.csv","baseline_cv_results.csv","xai_baselines_lime.csv") "$dest\results\01_baselines" @($ppfe)
Copy-Item "$ppfe\xai_baselines_report.txt" "$dest\results\01_baselines\xai_baselines_report.txt" -Force -ErrorAction SilentlyContinue

Copy-First @("tuning_results.csv","cv_results_arabert_medium.csv","cv_summary_arabert_medium.csv","cross_temp_results_arabert.csv","multi_seed_results_arabert.csv","per_distortion_f1_arabert_low.csv","per_distortion_f1_arabert_medium.csv","per_distortion_f1_arabert_high.csv","final_master_summary.json") "$dest\results\02_full_finetune" @($ppfe)

Copy-Item "$gpu\lora_tuning_results.csv" "$dest\results\03_lora_standard\lora_tuning_results.csv" -Force -ErrorAction SilentlyContinue
Copy-Item "$gpu\lora_smart_results.csv" "$dest\results\04_lora_smart\lora_smart_results.csv" -Force -ErrorAction SilentlyContinue
Copy-Item "$gpu\lora_mixed_results.csv" "$dest\results\05_lora_mixed\lora_mixed_results.csv" -Force -ErrorAction SilentlyContinue
Copy-Item "$gpu\contrastive_results.csv" "$dest\results\06_contrastive\contrastive_results.csv" -Force -ErrorAction SilentlyContinue

Copy-First @("xai_temperature_results_arabert.csv","xai_cross_model_results.csv","xai_cross_model_results.json","xai_aopc_results.csv","xai_stability_results.csv") "$dest\results\07_xai_full_finetune" @($ppfe)

Copy-Item "$gpu\xai_all_results_naopc.csv" "$dest\results\08_xai_lora_naopc\" -Force -ErrorAction SilentlyContinue
Copy-First @("summary_by_method.csv","summary_by_config.csv","summary_by_label.csv","outliers.csv") "$dest\results\08_xai_lora_naopc" @($gpu)
Get-ChildItem "$gpu\xai_ckpt_*.csv" -ErrorAction SilentlyContinue | Copy-Item -Destination "$dest\results\08_xai_lora_naopc\" -Force

Copy-First @("predictions_arabert_low.csv","predictions_arabert_medium.csv","predictions_arabert_high.csv","errors_by_temp_arabert.csv") "$dest\results\10_predictions_and_errors" @($ppfe)

Get-ChildItem "$v2\figures\*.png" -ErrorAction SilentlyContinue | Copy-Item -Destination "$dest\figures\full_finetune\" -Force
Copy-Item "$gpu\method_comparison.png" "$dest\figures\lora_xai\" -Force -ErrorAction SilentlyContinue

Copy-Item "$ppfe\data\*.jsonl" "$dest\data\" -Force -ErrorAction SilentlyContinue
if (Test-Path "$ppfe\data\raw") {
    New-Item -ItemType Directory -Path "$dest\data\raw" -Force | Out-Null
    Copy-Item "$ppfe\data\raw\*.txt" "$dest\data\raw\" -Force -ErrorAction SilentlyContinue
}

Write-Host "Done. No checkpoints copied."
