# Explainable Deepfake-Text Detection for Arabic

Master's thesis exploring deepfake text detection in Arabic using AraBERT and CamelBERT-MSA, with explainable AI (XAI) analysis via LIME and SHAP.

## Key Findings

- **AraBERT** achieves best F1 scores across all temperature settings
- **Asymmetric cross-temperature generalization**: high→low collapses to F1=0.5113
- **LoRA fine-tuning** reduces parameters by 98.5% with minimal performance loss
- **XAI analysis** reveals models focus on morphological distortion patterns

## Project Structure

```
├── code/
│   ├── baselines/          # Baseline experiments
│   ├── common/             # Shared utilities, data loading
│   ├── full_finetune/      # Full fine-tuning experiments
│   ├── lora/               # LoRA and contrastive learning
│   ├── utilities/          # Analysis and plotting
│   └── xai/                # Explainability (LIME, SHAP, AOPC)
├── data/                   # Dataset (not included - contact author)
├── figures/                # Publication-quality figures
├── results/                # CSV results from all experiments
├── thesis/                 # Thesis markdown + PDF generation
├── requirements.txt
└── thesis.pdf              # Complete thesis (193 pages)
```

## Experiments

| Experiment | Description |
|-----------|-------------|
| Tuning | Hyperparameter search across 3 temperatures |
| Cross-Temperature | Train on one temp, test on another |
| Cross-Validation | 5-fold stratified CV |
| Multi-Seed | 3-seed stability analysis |
| LoRA | Parameter-efficient fine-tuning |
| Smart LoRA | LoRA on distortion-sensitive layers |
| Mixed Temperature | Training on mixed-temperature data |
| Contrastive | Contrastive learning objective |
| XAI - LIME | Local interpretable explanations |
| XAI - SHAP | SHAP value analysis |
| XAI - AOPC | Additive Object Perturbation Credit |

## Technologies

- Python 3.10+
- PyTorch
- HuggingFace Transformers
- AraBERT / CamelBERT-MSA
- LIME / SHAP
- Matplotlib / Seaborn

## Results Summary

Best model (AraBERT, full fine-tune, T=0.7): **F1 = 0.9243**

## License

Academic use - contact author for permissions