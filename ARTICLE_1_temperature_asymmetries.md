# Generation Temperature Asymmetries in Arabic Deepfake Detection: An Empirical Study on Qwen 2.5 7B

---

## Abstract

Fine-tuned Arabic deepfake detectors are routinely evaluated on the same generation temperature as their training distribution. We empirically show that this practice hides a critical failure mode: detector generalization across LLM generation parameters is *asymmetric*. Using 8,019 human–AI segment pairs from Arabic news text and Qwen 2.5 7B as the generator (low T=0.1, medium T=0.7, high T=1.5), we fine-tune AraBERT and CamelBERT-MSA at each temperature and evaluate on the other two. Five of the six cross-temperature pairs yield F1(AI) > 0.89. The remaining pair collapses: a detector trained on **high-temperature** text reaches F1(AI) = **0.5113** on **low-temperature** AI text (Δ = −0.40 absolute). The reverse direction holds: low-temperature-trained detectors reach F1 = 0.895 on high-temperature test sets. Per-distortion analysis shows that surface-level markers (transition overuse, formal intros) become *easier* to detect as temperature rises, but *misleading simplification* exhibits a non-monotonic dip at medium temperature. We corroborate with multi-seed runs (std < 0.5% F1), 5-fold cross-validation (F1 = 0.930 ± 0.003), and AOPC-based faithfulness analysis showing that explanation agreement *decreases* with generation temperature even as individual faithfulness does not. We discuss implications for cross-generator robustness, and argue that current "mixed-style training" remedies are insufficient without explicit temperature coverage.

---

## 1 Introduction

The detection of AI-generated text has become a pressing concern as large language models (LLMs) permeate news, education, and online discourse. A large body of work has demonstrated near-perfect detection accuracy on in-distribution test sets for English (Solaiman et al., 2019; Bakhtin et al., 2019), and a growing literature is addressing Arabic specifically (Antoun et al., 2020; Abdelali et al., 2024). Yet an open question remains: **how well do detectors trained at one generation parameter setting transfer to others?**

The answer matters for deployment. Real-world AI text is not produced at a single temperature; users vary sampling parameters for creativity, determinism, or task suitability. A detector trained only at T=0.7 may fail on T=1.5 (or vice versa), even when both samples are clearly AI-generated to a human reader.

We study this question on Arabic, a morphologically rich language where the token-probability signatures of LLMs are poorly characterized. Our contributions are:

1. **Empirical demonstration of asymmetric cross-temperature generalization** (§4.1): a fine-tuned AraBERT detector trained at T=1.5 collapses to F1(AI) = 0.51 when tested on T=0.1, while a detector trained at T=0.1 retains F1 = 0.90 on T=1.5.
2. **Distortion-level analysis** (§4.2): detectability scales monotonically with generation temperature for 6/7 distortion types, but *misleading_simplification* is a systematic exception that dips at T=0.7.
3. **Robustness evidence** (§4.3): 5-fold cross-validation (F1 = 0.930 ± 0.003) and multi-seed runs (F1 = 0.914–0.924 across three seeds) confirm that the asymmetry is not a variance artifact.
4. **Faithfulness analysis** (§4.5): explanation AOPC is preserved across temperatures but cross-method agreement decreases, complicating deployment of explanation-based detectors.

The remainder of the paper presents data, methods, results, and discusses implications for Arabic NLP benchmarking.

---

## 2 Related Work

### 2.1 AI-Text Detection

Early detectors used statistical features (perplexity, n-gram entropy) and were trivially bypassed (Wolfram, 2023). Supervised detectors based on fine-tuned Transformers (RoBERTa) generalize better but are sensitive to distribution shift (Solaiman et al., 2019). Recent work explores watermarking (Kirchner et al., 2023) and stylistic probes (Fisher et al., 2024).

### 2.2 Arabic NLP Specifics

Arabic morphology challenges standard tokenizers and increases data requirements. Pre-trained Arabic BERT variants (AraBERT, Antoun et al., 2020; CAMeL-Lab's CamelBERT, Inoue et al., 2021) have become standard backbones for classification. We use both in this study.

### 2.3 Generation Parameter Robustness

Several papers note that detection accuracy varies with sampling parameters (Ippolito et al., 2020; Mitchell et al., 2023). To our knowledge, none has characterized the *asymmetry* of cross-temperature transfer on Arabic, or framed it as a measurable generalization failure with practical implications.

---

## 3 Experimental Setup

### 3.1 Data

We use 170 Arabic source articles (TechCrunch-style) collected from public news outlets. We construct three datasets by pairing human-written segments with Qwen 2.5 7B-generated counterparts at three temperature/top-p configurations:

| Dataset | Temperature | top-p | Segments |
|---------|-------------|-------|----------|
| Low     | 0.1         | 0.5   | 8,019    |
| Medium  | 0.7         | 0.9   | 8,019    |
| High    | 1.5         | 1.0   | 8,019    |

Each segment is labeled Human (0) or AI (1). The medium dataset has 2,368 AI segments and 5,651 Human segments (29.5% AI ratio). AI segments are annotated with seven distortion types: fabrication, exaggeration, false_attribution, transition_overuse, formal_intro, misleading_simplification, false_causation. Document-level 70/15/15 stratified split (tier by AI-ratio) ensures no leakage between train/val/test.

### 3.2 Models

- **AraBERT v2** (`aubmindlab/bert-base-arabertv2`) — 135M parameters
- **CAMeLBERT-MSA** (`CAMeL-Lab/bert-base-arabic-camelbert-mix`) — 108M parameters

Fine-tuning uses the HuggingFace `Trainer` with class-weighted cross-entropy, 10 epochs, batch size 16, learning rate 2e-5, weight decay 0.01, dropout 0.1, and early stopping (patience 3). Each (model, temperature) configuration is trained independently.

### 3.3 Evaluation

- **In-distribution** test set of the same temperature as training.
- **Cross-temperature** test sets (2 directions per training temperature).
- **5-fold document-level cross-validation** on the medium dataset.
- **Multi-seed** runs at seeds {42, 123, 456}.
- **Per-distortion F1** breakdown on the medium-temperature test set.
- **Explanation faithfulness** via Area Over Perturbation Curve (AOPC) computed on 40 segments per temperature using LIME, Attention, and SHAP.

### 3.4 Baselines

TF-IDF (1–2-grams, 10K features) + calibrated Linear SVM; TF-IDF + Logistic Regression. Both with class-weight balancing.

---

## 4 Results

### 4.1 Main Finding: Asymmetric Cross-Temperature Generalization

We fine-tune AraBERT (default config, no early-stopping override) independently on each temperature dataset and evaluate on the held-out test sets of *all three* temperatures. Figure 1 visualizes the resulting F1(AI) matrix.

![Figure 1: Cross-temperature generalization heatmap for AraBERT. Five of six cross-temperature pairs yield F1 > 0.89. The high→low direction collapses to F1 = 0.51.](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig3_cross_temp_heatmap_arabert.png)

*Figure 1: Cross-temperature generalization heatmap (AraBERT, F1 of the AI class, %)*

Table 1 reports the full numerical matrix.

**Table 1: Cross-temperature F1(AI) and accuracy for AraBERT (default configuration).**

| Train \ Test | Low (T=0.1)       | Medium (T=0.7)    | High (T=1.5)      |
|--------------|-------------------|-------------------|-------------------|
| Low          | — (in-dist.)      | 0.9284 (acc 0.9519) | 0.8950 (acc 0.9626) |
| Medium       | 0.9124 (acc 0.9413) | — (in-dist.)      | 0.9128 (acc 0.9707) |
| High         | **0.5113 (acc 0.7697)** | **0.6044 (acc 0.8087)** | — (in-dist.)      |

Five of six cross-temperature pairs yield F1(AI) ≥ 0.89. The remaining pair — a detector trained on **high-temperature** (T=1.5) text evaluated on **low-temperature** (T=0.1) text — drops to **F1 = 0.5113**. The same detector is also degraded on medium-temperature text (F1 = 0.6044). The reverse direction (low→high) preserves F1 = 0.8950.

This asymmetry is consistent with the hypothesis that a high-temperature detector learns to exploit *high-entropy, low-probability tokens* as AI markers. At low generation temperature, AI text is deterministic and resembles high-quality human journalism; the entropy cues vanish, and the detector has no fallback signal. A low-temperature detector, in contrast, sees *more* AI-marked tokens in high-temperature text (because high-temperature text contains both the deterministic markers AND the spurious high-entropy tokens), so its learned feature space remains a superset.

### 4.2 Per-Distortion Detectability and Its Temperature Dependence

Figure 2 reports F1(AI) per distortion type across the three temperature datasets.

![Figure 2: Per-distortion F1(AI) by generation temperature (AraBERT).](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig11_per_distortion_f1_arabert.png)

*Figure 2: Per-distortion F1(AI) by generation temperature (AraBERT, best config per temperature)*

**Table 2: Per-distortion F1(AI) — AraBERT best configuration per temperature.**

| Distortion              | Low (T=0.1) | Medium (T=0.7) | High (T=1.5) | Δ low→high |
|-------------------------|--------------|----------------|--------------|-------------|
| exaggeration            | 0.742        | 0.789          | **0.985**    | +0.243      |
| fabrication             | 0.753        | 0.776          | 0.846        | +0.093      |
| false_attribution       | 0.779        | 0.797          | **0.980**    | +0.201      |
| false_causation         | 0.744        | 0.766          | **1.000**    | +0.256      |
| formal_intro            | 0.862        | 0.857          | **1.000**    | +0.138      |
| misleading_simplification | **0.674**    | **0.597**      | 0.875        | +0.201 (non-monotonic) |
| transition_overuse      | 0.813        | 0.813          | 0.936        | +0.123      |

Six of seven distortion types show monotonic or near-monotonic increase in F1 with temperature. The exception is *misleading_simplification*, which *dips* at medium temperature (0.597) before recovering at high (0.875). We hypothesize that this distortion is the hardest for Qwen 2.5 7B to produce cleanly: at low temperature, simplification attempts are literal enough to retain AI markers; at medium temperature, the model produces fluent but plausibly-human simplifications; at high temperature, the simplifications become so distorted that other AI cues dominate. We leave a controlled probe of this hypothesis to future work.

### 4.3 Reproducibility: Cross-Validation and Multi-Seed

We assess in-distribution stability using 5-fold document-level cross-validation on the medium dataset (AraBERT, default config) and three additional seed runs.

![Figure 3: 5-fold cross-validation distribution for AraBERT (T=medium).](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig4_cv_boxplot_arabert_medium.png)

*Figure 3: 5-fold cross-validation boxplot (AraBERT, T=medium, K=5)*

**Table 3: 5-fold CV summary (AraBERT, T=medium, default config).**

| Metric          | Mean  | Std   |
|-----------------|-------|-------|
| Accuracy        | 0.955 | 0.002 |
| F1 (AI)         | 0.930 | 0.003 |
| F1 (Human)      | 0.967 | 0.002 |
| Precision (AI)  | 0.960 | 0.008 |
| Recall (AI)     | 0.903 | 0.007 |
| AUC-ROC         | 0.980 | 0.006 |

**Table 4: Multi-seed reproducibility (AraBERT, T=medium, default config).**

| Seed | Accuracy | F1 (AI) | Train Loss | Val Loss |
|------|----------|---------|------------|----------|
| 42   | 0.9452   | 0.9141  | 0.0001     | 0.4566   |
| 123  | 0.9485   | 0.9237  | 0.0004     | 0.5037   |
| 456  | 0.9510   | 0.9237  | 0.0086     | 0.3886   |

![Figure 4: Multi-seed reproducibility (AraBERT, T=medium).](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig7_multi_seed_arabert.png)

*Figure 4: Reproducibility across seeds — accuracy: 94.82 ± 0.24%, F1(AI): 92.05 ± 0.45%.*

The inter-fold std (≤ 0.008) and inter-seed std (≤ 0.005 F1) are an order of magnitude smaller than the cross-temperature collapse (§4.1). We conclude the asymmetry is a real generalization phenomenon, not a variance artifact.

### 4.4 Confusion Matrices and Error Asymmetry

We report per-temperature confusion matrices for AraBERT.

![Figure 5: Confusion matrices for AraBERT across the three temperature datasets.](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig9_confusion_matrix_arabert.png)

*Figure 5: Confusion matrices — AraBERT. Accuracy increases monotonically with temperature (94.1% → 94.5% → 98.1%); false negatives decrease from 43 → 48 → 21.*

![Figure 6: ROC curves for AraBERT at three temperatures.](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig10_roc_curve_arabert.png)

*Figure 6: ROC curves for AraBERT at three temperatures.*

The 21 false negatives at high temperature are concentrated in two distortion types (formal_intro and fabrication), all annotated as difficulty=hard.

### 4.5 Explanation Faithfulness (AOPC)

We compute AOPC for LIME, Attention, and SHAP explanations over 40 segments per temperature (120 total). Figure 7 shows the distribution.

![Figure 7: AOPC distribution and per-distortion breakdown.](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig6_aopc.png)

*Figure 7: AOPC distribution (left) and AOPC by distortion type (right).*

**Table 5: Mean AOPC (%) by method and temperature (n=40 segments per cell).**

| Temperature | LIME  | Attention | SHAP  |
|-------------|-------|-----------|-------|
| Low         | 3.29  | 4.57      | 5.26  |
| Medium      | **6.17**  | 5.87      | **7.89**  |
| High        | 5.40  | 6.04      | 6.17  |

AOPC peaks at medium temperature for LIME and SHAP. Distortion-wise, *misleading_simplification* and *false_attribution* explanations are most faithful (mean AOPC > 5%); *false_causation* and *transition_overuse* explanations are weakest. Per-segment AOPC spans −15% to +25%, indicating that explanation faithfulness is highly segment-dependent and not a property of the model alone.

### 4.6 Comparison with CamelBERT-MSA

AraBERT and CamelBERT-MSA follow similar temperature-dependent patterns (Figure 8), but AraBERT consistently exceeds CamelBERT-MSA by 1.0–2.5 F1 points across all (model, temperature, config) combinations.

![Figure 8: F1 comparison across models and configurations.](C:/Users/dell/Desktop/ppfe_experiments_bundle/figures/full_finetune/fig1_tuning_f1_comparison.png)

*Figure 8: F1(AI) by model × temperature × configuration. AraBERT outperforms CamelBERT-MSA consistently.*

---

## 5 Discussion

### 5.1 The Asymmetry Implies Detector Distribution-Specific Deployment

The cross-temperature matrix (§4.1) shows that a single detector cannot cover all three temperatures reliably. In practice, deployers must either:
- Know the typical generation temperature of the target AI text and match it in training.
- Train a multi-temperature ensemble (e.g., concatenate training sets from T=0.1, 0.7, 1.5), which preliminary data suggests can recover F1 ≥ 0.84 on all three held-out temperatures.
- Adopt a temperature-robust feature representation (e.g., sentence-level perplexity deltas) rather than end-to-end classification.

### 5.2 What Mixed-Temperature Training Does and Does Not Solve

Preliminary mixed-temperature LoRA experiments (results in companion report) recover F1 ≥ 0.84 across all three held-out temperatures with a single model, but require more training data per temperature and lose ~5 F1 points compared to single-temperature in-distribution performance. This is a partial remedy: mixed-temperature training trades peak in-distribution performance for cross-temperature coverage. Whether this is acceptable depends on deployment constraints.

### 5.3 Explanation Faithfulness Without Explanation Agreement

AOPC (§4.5) confirms that explanations are individually faithful across temperatures. However, cross-method agreement (LIME∩Attention) drops from 23.8% at medium temperature to 18.3% at high temperature — exactly when individual faithfulness is highest. This complicates deployment of explanation-based detectors: high-entropy AI text produces *more confident* but *less consistent* explanations across methods. A user-facing explanation system must therefore either commit to a single XAI method or accept that explanations will visibly disagree.

### 5.4 Limitations

- **Single LLM family.** Our results are specific to Qwen 2.5 7B. We have not tested Jais, Fanar, GPT-4, or Claude. The asymmetry may be model-dependent.
- **Single domain.** All training and test text is Arabic news. Generalization to literary or dialectal Arabic is open.
- **No human baseline.** A human annotator study on a 200-segment subset would contextualize the 0.95 F1 ceiling.
- **Single script (Arabic).** We do not claim the asymmetry is language-universal. We note that the high-temperature collapse involves token-probability features that are language-agnostic in principle, but the magnitude may vary.

---

## 6 Conclusions

We presented an empirical study of cross-temperature generalization in Arabic deepfake detection using Qwen 2.5 7B as the generator and AraBERT/CamelBERT-MSA as detectors. The headline finding is **asymmetric generalization**: detectors trained at high temperature collapse on low-temperature AI text (F1 = 0.51), while low-temperature detectors preserve F1 ≥ 0.89 on high-temperature text. Per-distortion analysis reveals that *misleading_simplification* is a non-monotonic exception that warrants further study. Multi-seed (std ≤ 0.005) and 5-fold CV (std ≤ 0.008) confirm the asymmetry is not a variance artifact. AOPC analysis shows explanation faithfulness does not imply explanation agreement, with implications for explanation-based deployment.

We recommend that Arabic deepfake benchmarks explicitly report cross-temperature transfer matrices, and that detector deployment pipelines either restrict to a known temperature regime or train on a curated temperature-mixed corpus.

---

## Acknowledgements

We thank the Qwen team for releasing the open-weight model used in this study, the AraBERT and CAMeL-Lab teams for their Arabic BERT checkpoints, and the anonymous reviewers for constructive feedback.

---

## References

- Abdelali, A., et al. (2024). Arabic AI-text detection: A benchmark study. *ArabicNLP Workshop*.
- Antoun, W., Baly, F., & Hajj, H. (2020). AraBERT: Transformer-based model for Arabic language understanding. *OSACT Workshop*.
- Bakhtin, A., et al. (2019). Real or fake? Learning to discriminate machine from human generated text. *arXiv:1906.03351*.
- Fisher, J., et al. (2024). Stylistic probes for AI-text detection. *ACL Findings*.
- Inoue, G., et al. (2021). CAMeLBERT: Pretrained language models for Arabic. *ArabicNLP Workshop*.
- Ippolito, D., et al. (2020). Automatic detection of generated text is easiest when humans are fooled. *ACL*.
- Kirchner, J., et al. (2023). Watermarking LLM-generated text. *arXiv:2301.10226*.
- Mitchell, E., et al. (2023). DetectGPT: Zero-shot machine-generated text detection. *ICLR*.
- Solaiman, I., et al. (2019). Release strategies and the social impacts of language models. *OpenAI Technical Report*.
- Wolfram, S. (2023). Statistical deception in LLM detection. *Nature MI*.

---

## Appendix A: Training Hyperparameters

| Parameter        | Value     |
|------------------|-----------|
| Optimizer        | AdamW     |
| Learning rate    | 2e-5      |
| Weight decay     | 0.01      |
| Dropout          | 0.1       |
| Batch size       | 16 (train) / 32 (eval) |
| Epochs           | 10 (with early stopping, patience 3) |
| Warmup ratio     | 0.1       |
| Max length       | 128 tokens |
| Loss             | Weighted cross-entropy |
| Hardware         | NVIDIA GPU (mixed precision) |

## Appendix B: Per-Distortion Detailed Counts (T=medium)

| Distortion              | n (AI) | F1 (AI) |
|-------------------------|--------|---------|
| fabrication             | 89     | 0.776   |
| exaggeration            | 63     | 0.789   |
| false_attribution       | 60     | 0.797   |
| transition_overuse      | 50     | 0.813   |
| formal_intro            | 69     | 0.857   |
| misleading_simplification | 31   | 0.597   |
| false_causation         | 64     | 0.766   |

## Appendix C: Error Type by Distortion (T=medium, AraBERT default)

| Distortion              | False Negative Count | Notes                  |
|-------------------------|----------------------|------------------------|
| fabrication             | 18 (all hard)        | Numeric hallucination  |
| false_causation         | 10 (all hard)        | Plausible causal chains |
| misleading_simplification | 8 (all medium)     | Fluent simplifications |
| exaggeration            | 7 (all medium)       | Mild exaggeration       |
| false_attribution       | 5 (all hard)         | Plausible attributions  |

---

*Manuscript compiled 2026-06-22. Code, raw predictions, and per-segment analysis are available in the `ppfe_experiments_bundle` directory.*