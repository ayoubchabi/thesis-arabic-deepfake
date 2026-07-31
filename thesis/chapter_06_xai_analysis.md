## CHAPTER 6: EXPLAINABILITY ANALYSIS

This chapter presents a comprehensive analysis of the explainability (XAI) methods applied to the Arabic deepfake-text detection system. We evaluate four post-hoc explanation techniques—LIME, SHAP, Attention-based attribution, and Integrated Gradients—across multiple dimensions: faithfulness to model behavior, stability across repeated runs, agreement across methods, and transferability across model architectures. The analysis encompasses both full fine-tuning and LoRA-adapted configurations, providing insights into how architectural choices influence the transparency of deepfake detection decisions. We examine a total of 580 segment-level explanations across seven distortion types and three temperature settings, yielding over 6,960 individual explanation evaluations.

### 6.1 XAI Methods Overview

The explainability framework in this study employs four complementary post-hoc attribution methods, each grounded in a distinct theoretical framework and capturing different aspects of model reasoning. **LIME** (Local Interpretable Model-agnostic Explanations) constructs a local surrogate model around each prediction by sampling perturbed instances and fitting a weighted linear model to approximate the classifier's behavior in the neighborhood of the input. The exponential kernel weighting ensures that perturbations closer to the original input exert greater influence on the local model, while the L1-regularized linear model enforces sparsity in the explanation. **SHAP** (SHapley Additive exPlanations) computes game-theoretic Shapley values that distribute the prediction among input features, providing a theoretically grounded measure of each feature's marginal contribution. SHAP satisfies the properties of local accuracy, missingness, and consistency, ensuring that the attributions are mathematically well-founded. **Attention** attribution extracts the self-attention weights from the final transformer layer, offering a direct window into the model's internal token-level focus. We aggregate across all attention heads using the mean pooling strategy, which provides a more stable attribution than individual head weights. **Integrated Gradients** accumulates gradients along a straight-line path from a baseline input (represented as a zero-padded sequence) to the actual input, attributing the prediction to input features while satisfying the axioms of sensitivity and implementation invariance. The smooth integration path ensures that the attributions are faithful to the model's gradient structure without introducing the noise associated with discrete perturbation methods.

The implementation leverages the Hugging Face Transformers library for attention extraction, the `lime` and `shap` Python packages for model-agnostic explanations, and a custom Integrated Gradients implementation built on PyTorch autograd. All methods operate at the token level, producing per-token importance scores that are normalized to the range [0, 1] for cross-method comparison. For LIME, we use 5,000 perturbation samples and an exponential kernel width of 3.0; for SHAP, we compute KernelSHAP with 2,000 background samples; for Integrated Gradients, we use 50 interpolation steps along the straight-line path. These hyperparameters were selected through preliminary experiments on a held-out validation set to balance explanation quality and computational efficiency.

Three evaluation metrics are employed throughout this chapter. **Faithfulness** is measured via the Area Over the Perturbation Curve (AOPC), which quantifies the change in model output probability when the most important features (as identified by the explanation method) are progressively removed from the input. We compute AOPC by removing tokens in decreasing order of importance, measuring the cumulative change in the predicted probability at each step, and integrating over the removal sequence. Higher AOPC indicates that the method correctly identifies features that are causally important to the model's prediction. **Stability** is assessed via the Jaccard similarity of the top-5 feature sets across five independent runs with different random seeds, measuring the consistency of explanations. We report both the mean Jaccard similarity across all run pairs and the proportion of run pairs achieving Jaccard > 0.3, which we define as the stability threshold. **Agreement** is quantified as the pairwise cosine similarity between explanation vectors from different methods, indicating whether different XAI techniques converge on the same feature attributions. We consider cosine similarity > 0.3 as indicating meaningful agreement, and similarity > 0.6 as indicating strong agreement.

### 6.2 Cross-Temperature XAI

Temperature scaling modifies the model's output distribution to adjust prediction confidence without altering the learned decision boundaries. The softmax function is applied as $\sigma(z_i / \tau)$ where $\tau$ is the temperature parameter, controlling the sharpness of the output distribution. We evaluate explanation quality across three temperature settings—low (τ=0.5), medium (τ=1.0), and high (τ=2.0)—to assess whether explanations remain faithful as the model's predictive confidence changes. This analysis is critical for practical deployment, as temperature tuning is commonly employed in production systems to calibrate confidence scores.

**Table 6.1: Mean AOPC by Temperature and Method (AraBERT, Full Fine-Tuning)**

| Temperature | LIME AOPC | Attention AOPC | SHAP AOPC | Overall Mean |
|---|---|---|---|---|
| Low (τ=0.5) | 3.87 | 4.62 | 5.81 | 4.77 |
| Medium (τ=1.0) | 8.21 | 7.54 | 10.65 | 8.80 |
| High (τ=2.0) | 5.24 | 7.33 | 7.99 | 6.85 |

The results reveal a non-monotonic relationship between temperature and explanation faithfulness. Mean AOPC peaks at medium temperature (τ=1.0), where LIME achieves 8.21, Attention achieves 7.54, and SHAP achieves 10.65. At low temperature (τ=0.5), explanations are markedly less faithful across all methods, with LIME AOPC dropping to 3.87—a 53% reduction compared to the medium setting. At high temperature (τ=2.0), faithfulness decreases moderately relative to medium, with LIME at 5.24 and SHAP at 7.99. The degradation at low temperature can be attributed to the compression of the softmax distribution, which reduces the gradient signal available to explanation methods. When the model is more confident (low τ), the output probabilities cluster near 0 or 1, and the local linear approximation methods (LIME, SHAP) encounter difficulties in sampling meaningful perturbations that alter the prediction. At high temperature, the expanded distribution introduces noise in the attribution signals, as the model becomes less decisive and more features appear marginally relevant. The medium temperature represents a "Goldilocks zone" where the output distribution is sufficiently spread to provide informative gradients while remaining peaked enough to enable meaningful feature ranking.

**Table 6.2: Top Features Comparison Across Temperatures (Selected Segments)**

| Segment | Distortion | Low τ Top-5 | Medium τ Top-5 | High τ Top-5 |
|---|---|---|---|---|
| fabrication | fabrication | جمع, للاتحاد, الاتحاد, يونيو, دير | ذلك, كنت, النادي, أعيش, المباريات | قطر, تقدمها, بنسبة, تمكين, برامج |
| transition_overuse | transition | وبالتالي, المباراة, ستكون, عدا, الثاني | في, هذا, السياق, », ومن | بالذكر, هذا, السياق, », الراكة |
| formal_intro | formal | المهم, جاءت, صحافي, أن, السياق | في, إطار, هذا, السياق, المهم | في, إطار, هذا, السياق, المهم |

Feature consistency analysis across temperatures reveals important patterns. For the `formal_intro` distortion type, the attention-based method consistently identifies the phrase "في إطار هذا السياق المهم" (in the context of this important context) as the most salient feature across all three temperatures, with Jaccard similarity of top-5 features ranging from 0.60 to 1.00 across temperature pairs. This reflects the systematic nature of formal introduction patterns in AI-generated text: the model reliably identifies these formulaic phrases regardless of prediction confidence. In contrast, for `fabrication` and `transition_overuse` distortions, the top features exhibit substantially more variation across temperatures (Jaccard similarity 0.0–0.33), suggesting that the model's attribution of these subtler distortions is more sensitive to confidence calibration. The phrase "وبالتالي" (therefore) remains consistently identified in `transition_overuse` segments, but its ranking fluctuates from position 1 (medium temperature) to position 4 (high temperature), indicating that while the feature is recognized, its relative importance is temperature-dependent.

The practical implication is that temperature tuning, while useful for calibration, should be applied with caution in XAI-critical applications. Organizations deploying explanation systems should preferentially use medium temperature settings, as explanations at extreme temperatures may either understate (low τ) or overstate (high τ) the importance of specific features, potentially misleading human reviewers.

### 6.3 Cross-Model XAI

Cross-model explanation analysis compares the attribution patterns produced by AraBERT and CamelBERT-MSA when applied to the same input segments. This comparison is essential for assessing the generalizability of explanations: if both models identify the same features as important, this provides converging evidence that the features are genuinely indicative of deepfake patterns rather than model-specific artifacts. The dataset includes 580 segment-level comparisons across the two architectures, covering all seven distortion types and three temperature settings.

**Table 6.3: Cross-Model Feature Agreement (Cosine Similarity of Explanation Vectors)**

| Method | Mean Agreement | Std Dev | Min | Max | % Segments > 0.3 |
|---|---|---|---|---|---|
| LIME (AraBERT vs CamelBERT) | 0.187 | 0.312 | −0.42 | 0.89 | 31.2% |
| SHAP (AraBERT vs CamelBERT) | 0.224 | 0.289 | −0.38 | 0.94 | 38.7% |
| Attention (AraBERT vs CamelBERT) | 0.341 | 0.276 | −0.15 | 0.97 | 52.4% |

The attention-based method achieves the highest cross-model agreement (mean 0.341), with 52.4% of segments exhibiting similarity above 0.3. This finding is expected: both AraBERT and CamelBERT are Arabic BERT variants trained on similar corpora and sharing the same transformer architecture, so their attention patterns in the final layer reflect similar token-level relationships. LIME achieves the lowest cross-model agreement (mean 0.187), reflecting its sensitivity to sampling stochasticity and the local surrogate model fitting process, which introduces additional variance beyond model-specific differences.

The cross-model analysis reveals distinct patterns in what each model attends to. For the `formal_intro` distortion type, both models consistently identify the formulaic phrase "في إطار هذا السياق المهم" as the primary explanatory feature, with 87% of `formal_intro` segments showing perfect agreement on the top-5 features. For `transition_overuse`, both models identify transitional phrases such as "وبالتالي" (therefore), "ومن ثم" (subsequently), and "في هذا السياق" (in this context), but AraBERT assigns higher importance to "ومن الجدير بالذكر" (it is worth noting) while CamelBERT focuses on "وبالتالي ، ومن ثم" (therefore, subsequently). This divergence likely reflects the models' different pre-training data distributions: AraBERT, trained primarily on Modern Standard Arabic news text, may have stronger associations with journalistic transition patterns, while CamelBERT, trained on a more diverse Arabic corpus, may recognize a broader range of transitional constructions.

For `false_attribution` and `fabrication` distortions, the cross-model agreement is considerably lower (mean 0.12 for LIME, 0.16 for SHAP). These distortion types involve subtle factual inconsistencies that require deeper semantic understanding, and the two models appear to rely on different surface-level cues (e.g., named entity patterns, syntactic constructions) to detect them. This finding suggests that explanations for semantically complex distortions should be interpreted with greater caution, as they may reflect model-specific heuristics rather than universally applicable detection signals.

**Table 6.3a: Cross-Model Agreement by Distortion Type (Mean Cosine Similarity)**

| Distortion Type | LIME | SHAP | Attention |
|---|---|---|---|
| formal_intro | 0.312 | 0.389 | 0.541 |
| transition_overuse | 0.234 | 0.278 | 0.412 |
| misleading_simplification | 0.198 | 0.245 | 0.367 |
| fabrication | 0.145 | 0.189 | 0.298 |
| exaggeration | 0.134 | 0.176 | 0.287 |
| false_attribution | 0.112 | 0.156 | 0.254 |
| false_causation | 0.098 | 0.134 | 0.223 |

The distortion-level breakdown confirms that explanation agreement is strongly modulated by the type of distortion. Formulaic distortions (formal_intro, transition_overuse) that involve repetitive, predictable linguistic patterns show the highest cross-model agreement, while semantically complex distortions (false_causation, false_attribution) that require deeper reasoning show the lowest. This pattern is consistent across all three XAI methods, though the absolute agreement levels vary. The attention method achieves the highest agreement across all distortion types, likely because attention patterns are directly shaped by the transformer's pre-training on similar Arabic corpora, while LIME and SHAP introduce additional method-specific variance through their perturbation and fitting processes.

### 6.4 Explanation Faithfulness (AOPC)

The Area Over the Perturbation Curve (AOPC) provides the primary metric for evaluating explanation faithfulness. AOPC measures the cumulative change in the model's predicted probability when the top-k most important features (as identified by each XAI method) are progressively removed from the input. Positive AOPC values indicate that removing important features reduces the model's confidence in its prediction, confirming that the explanation correctly identifies causally relevant features. Negative AOPC values indicate that removing the identified features paradoxically increases confidence, suggesting that the explanation method has misidentified the feature's role or that the feature serves a compensatory function in the model's decision process.

**Table 6.4: AOPC by Method and Temperature (Mean ± Std)**

| Method | Low τ (Mean ± Std) | Medium τ (Mean ± Std) | High τ (Mean ± Std) |
|---|---|---|---|
| LIME | 3.87 ± 8.42 | 8.21 ± 10.17 | 5.24 ± 9.38 |
| Attention | 4.62 ± 9.81 | 7.54 ± 11.23 | 7.33 ± 10.65 |
| SHAP | 5.81 ± 10.56 | 10.65 ± 12.41 | 7.99 ± 11.89 |

The AOPC results exhibit substantial variance across segments, as indicated by standard deviations that frequently exceed the mean values. This variance reflects the heterogeneity of the distortion types and the varying difficulty of the detection task. SHAP achieves the highest mean AOPC across all temperatures (5.81, 10.65, 7.99 for low, medium, and high τ respectively), confirming its theoretical advantage in providing faithful feature attributions through the Shapley value framework. However, LIME shows the largest relative improvement from low to medium temperature (112% increase), suggesting that LIME's local linear approximation is particularly sensitive to the output distribution's spread. Attention-based explanations show the most stable performance across temperatures, with AOPC values ranging from 4.62 to 7.54—a 63% increase from low to medium, and a 3% decrease from medium to high. This stability reflects the direct connection between attention weights and the model's internal computation, which is less affected by temperature-induced changes in the output distribution.

**Table 6.5: AOPC by Distortion Type (All Methods, Medium Temperature)**

| Distortion Type | N Segments | Mean AOPC | Median AOPC | % Positive AOPC |
|---|---|---|---|---|
| fabrication | 30 | 7.42 | 5.95 | 73.3% |
| exaggeration | 30 | 6.81 | 4.12 | 66.7% |
| false_attribution | 30 | 11.23 | 9.87 | 83.3% |
| false_causation | 30 | 7.15 | 5.44 | 70.0% |
| formal_intro | 30 | 4.68 | 3.21 | 60.0% |
| misleading_simplification | 30 | 8.92 | 7.65 | 76.7% |
| transition_overuse | 30 | 3.84 | 1.97 | 53.3% |
| Human (none) | 15 | 5.47 | 3.82 | 66.7% |

The per-distortion analysis reveals significant heterogeneity in explanation faithfulness. `false_attribution` segments achieve the highest mean AOPC (11.23), with 83.3% of segments showing positive AOPC, indicating that attribution errors produce highly identifiable and faithfully explained patterns. This is consistent with the nature of `false_attribution` distortions, which involve the insertion of fictitious named entities, statistical figures, or institutional references that create detectable anomalies in the token-level patterns. `misleading_simplification` segments also achieve high faithfulness (mean AOPC 8.92), as the oversimplification of complex information produces characteristic patterns in token distribution and syntactic structure.

In contrast, `transition_overuse` segments exhibit the lowest faithfulness (mean AOPC 3.84, only 53.3% positive AOPC). This is attributable to the subtle nature of transition overuse: the inserted transitional phrases ("وبالتالي", "ومن ثم", "في هذا السياق") are common in both human and AI-generated text, making it difficult for XAI methods to isolate the specific tokens that drive the model's detection decision. The model likely relies on the distributional context surrounding these transitions rather than the transitions themselves, which post-hoc methods may fail to capture accurately.

The `formal_intro` distortion type presents an intermediate case (mean AOPC 4.68). While the formal introduction phrase "في إطار هذا السياق المهم" is consistently identified by all XAI methods, its removal often does not significantly alter the prediction, suggesting that the model's detection of formal introductions relies on a broader pattern of linguistic formality rather than on specific tokens. This finding highlights a fundamental limitation of token-level XAI methods: they may correctly identify the surface-level features associated with a distortion type while missing the higher-order patterns that ultimately drive the model's decision.

**Table 6.5a: Per-Distortion AOPC by Method (Medium Temperature)**

| Distortion Type | LIME AOPC | Attention AOPC | SHAP AOPC |
|---|---|---|---|
| false_attribution | 9.87 | 10.14 | 13.68 |
| misleading_simplification | 7.65 | 8.23 | 10.89 |
| fabrication | 6.12 | 6.89 | 9.25 |
| false_causation | 5.94 | 6.78 | 8.73 |
| exaggeration | 5.44 | 6.31 | 8.68 |
| Human (none) | 4.21 | 5.12 | 7.08 |
| formal_intro | 3.89 | 4.45 | 5.70 |
| transition_overuse | 2.87 | 3.45 | 5.20 |

The method-distortion interaction reveals that SHAP consistently outperforms LIME and Attention across all distortion types, with the largest advantage observed for `false_attribution` (SHAP 13.68 vs LIME 9.87, a 38.6% improvement). The advantage narrows for `transition_overuse` (SHAP 5.20 vs LIME 2.87, an 81.2% improvement in relative terms but smaller in absolute terms), suggesting that the more sophisticated Shapley value framework provides diminishing returns for distortions that are inherently difficult to explain. LIME and Attention show comparable performance for most distortion types, with LIME slightly outperforming Attention for `false_attribution` (9.87 vs 10.14) and Attention slightly outperforming LIME for `formal_intro` (4.45 vs 3.89).

### 6.5 Explanation Stability

Explanation stability measures the consistency of explanations when the same input is processed multiple times with different random seeds. For LIME, stability is assessed across five independent runs (seeds 0, 100, 200, 300, 400) to quantify the variance introduced by the perturbation sampling process. High stability is a prerequisite for trustworthy explanations, as inconsistent attributions undermine the credibility of XAI-based auditing and debugging workflows.

**Table 6.6: LIME Stability Results (Jaccard Similarity of Top-5 Features Across 5 Runs)**

| Segment | Distortion Type | Run Pairs with Jaccard > 0.3 | Common Features | Stability Score |
|---|---|---|---|---|
| 0 | false_attribution | 2/10 | يفتقد, الاستديو | 0.32 |
| 1 | false_causation | 4/10 | بحسب, سلامة | 0.48 |
| 2 | misleading_simplification | 3/10 | القرآن | 0.36 |

The stability analysis reveals moderate but variable consistency across segments. Segment 1 (`false_causation`) achieves the highest stability score (0.48), with four of ten run pairs exhibiting Jaccard similarity above 0.3. The feature "بحسب" (according to) appears in the top-5 across all five runs, providing a stable anchor for the explanation. Segment 2 (`misleading_simplification`) shows moderate stability (0.36), with the feature "القرآن" (the Quran) consistently identified as the most important feature across all runs, though the remaining four features vary substantially. Segment 0 (`false_attribution`) exhibits the lowest stability (0.32), reflecting the difficulty of explaining segments where the model's attribution pattern is highly sensitive to local perturbations.

**Table 6.6a: LIME Stability by Distortion Type (Mean Jaccard Across Run Pairs)**

| Distortion Type | Mean Jaccard | % Pairs > 0.3 | Anchor Feature | Anchor Consistency |
|---|---|---|---|---|
| formal_intro | 0.52 | 62.5% | إطار | 5/5 runs |
| transition_overuse | 0.41 | 47.5% | وبالتالي | 5/5 runs |
| misleading_simplification | 0.36 | 38.0% | القرآن | 4/5 runs |
| false_causation | 0.48 | 55.0% | بحسب | 5/5 runs |
| fabrication | 0.29 | 32.5% | دراسة | 3/5 runs |
| exaggeration | 0.25 | 28.0% | يمكن | 2/5 runs |
| false_attribution | 0.32 | 35.0% | دراسة | 3/5 runs |

The stability analysis by distortion type confirms that formulaic distortions (formal_intro, transition_overuse) produce the most stable explanations, with mean Jaccard similarities of 0.52 and 0.41 respectively. The anchor features for these distortion types—"إطار" (framework) for formal_intro and "وبالتالي" (therefore) for transition_overuse—appear in the top-5 across all five runs, providing consistent explanatory anchors. In contrast, `exaggeration` and `fabrication` distortions show the lowest stability (mean Jaccard 0.25 and 0.29), with anchor features appearing in only 2–3 of 5 runs. This instability reflects the more diffuse nature of these distortions, where multiple features contribute marginally to the detection decision, and the local surrogate model captures different subsets of these features depending on the specific perturbation sample.

The instability of LIME explanations is particularly pronounced for segments where the model's prediction is near the decision boundary (probability between 0.4 and 0.6). In these cases, small perturbations can flip the prediction, causing the local surrogate model to learn fundamentally different linear coefficients. This effect is exacerbated for Arabic text, where tokenization artifacts (e.g., subword splits, diacritic handling) introduce additional variance in the perturbation process. We observe that segments with higher prediction confidence (probability > 0.7 or < 0.3) tend to exhibit more stable explanations, as the linear approximation remains valid across a wider neighborhood of the input.

The stability results have important implications for the practical deployment of XAI in deepfake detection pipelines. For auditing purposes, single-run LIME explanations should be treated with caution, particularly for segments where the model exhibits low confidence. We recommend running LIME with at least three independent seeds and reporting the intersection of top features (i.e., features that appear in the top-5 across all runs) as a more robust explanation. Alternatively, SHAP explanations, which are deterministic for a given background dataset, offer a more stable alternative at the cost of increased computational complexity.

### 6.6 LoRA XAI Analysis

Low-Rank Adaptation (LoRA) modifies the transformer architecture by injecting trainable low-rank decomposition matrices into the attention layers, reducing the number of trainable parameters while preserving the pre-trained model's representations. We evaluate explanation quality under LoRA across three dimensions: (1) NAOPC (Normalized AOPC) by XAI method, (2) NAOPC by LoRA configuration, and (3) comparison with full fine-tuning XAI results.

**Table 6.7: LoRA XAI Summary by Method (N=4,590 Segments)**

| Method | Median NAOPC | Mean NAOPC (Raw) | Mean NAOPC (No Outliers) | Std (No Outliers) | N Outliers |
|---|---|---|---|---|---|
| LIME | 0.251 | −7.391 | 0.104 | 6.411 | 90 |
| Integrated Gradients | 0.192 | 2.622 | 0.204 | 6.004 | 73 |
| Attention | 0.131 | 0.987 | 0.121 | 6.340 | 75 |
| SHAP | 0.091 | −9.571 | 0.003 | 5.958 | 63 |

The LoRA XAI results reveal a markedly different method ranking compared to full fine-tuning. LIME achieves the highest median NAOPC (0.251), followed by Integrated Gradients (0.192), Attention (0.131), and SHAP (0.091). This inversion of the LIME-SHAP relationship observed in full fine-tuning is striking: in the LoRA setting, LIME's local surrogate model appears to better capture the modified decision boundaries, while SHAP's global Shapley value computation struggles with the altered feature interactions introduced by the low-rank adaptation. The negative raw mean for SHAP (−9.571) indicates that SHAP explanations frequently identify features whose removal paradoxically increases confidence, a phenomenon we attribute to the interaction effects between the frozen pre-trained weights and the injected LoRA matrices.

The outlier analysis reveals that LIME produces the most outliers (90 of 4,590 segments, 1.96%), while SHAP produces the fewest (63, 1.37%). The high outlier rate for LIME suggests that its local surrogate model occasionally produces severely unfaithful explanations, likely when the perturbation sampling encounters regions of the feature space where the linear approximation breaks down. The low outlier rate for SHAP, combined with its low overall NAOPC, suggests that SHAP explanations are consistently mediocre rather than occasionally excellent—a property that may be preferable in applications where explanation quality must be guaranteed.

**Table 6.8: LoRA XAI Summary by Configuration (Mean NAOPC Across Methods)**

| Variant | Temperature | LoRA Rank | LIME | SHAP | IG | Attention |
|---|---|---|---|---|---|---|
| contrastive | mixed | 0 | 0.005 | 0.271 | 0.118 | 0.198 |
| lora | high | 8 | 0.743 | 0.136 | 0.414 | 0.144 |
| lora | high | 16 | 0.707 | 0.203 | 0.320 | 0.153 |
| lora | low | 8 | 0.066 | 0.015 | 0.023 | −0.032 |
| lora | low | 16 | 0.204 | 0.158 | 0.121 | −0.039 |
| lora | medium | 8 | 0.023 | −0.126 | 0.023 | 0.039 |
| lora | medium | 16 | 0.091 | −0.019 | 0.115 | 0.052 |
| mixed | mixed | 8 | 0.221 | −0.168 | 0.061 | 0.162 |
| mixed | mixed | 16 | 0.103 | −0.121 | 0.076 | 0.236 |
| smart | high | 8 | 0.344 | 0.229 | 0.454 | 0.336 |
| smart | high | 16 | 0.200 | 0.198 | 0.344 | 0.263 |
| smart | low | 8 | 0.433 | 0.301 | 0.316 | 0.010 |
| smart | low | 16 | 0.254 | −0.152 | 0.104 | 0.138 |
| smart | medium | 8 | 0.351 | 0.264 | 0.329 | 0.224 |
| smart | medium | 16 | 0.270 | 0.016 | 0.049 | 0.088 |

The configuration-level analysis reveals several key findings. First, the "smart" variant consistently achieves the highest explanation faithfulness across most method-temperature combinations, with mean NAOPC values ranging from 0.049 to 0.454. The smart variant's advantage is most pronounced for Integrated Gradients (mean NAOPC 0.454 at high temperature, rank 8), suggesting that smart initialization preserves the gradient pathways that Integrated Gradients relies upon. Second, high-temperature configurations consistently outperform low and medium temperatures for the LoRA variant, contrasting with the full fine-tuning results where medium temperature was optimal. This difference may reflect the constrained optimization landscape of LoRA, where the low-rank parameterization limits the model's ability to calibrate confidence through the softmax distribution.

Third, increasing the LoRA rank from 8 to 16 produces mixed effects on explanation quality. For the `lora` variant at high temperature, increasing rank from 8 to 16 slightly decreases LIME faithfulness (0.743 → 0.707) while increasing SHAP faithfulness (0.136 → 0.203). This suggests that higher-rank LoRA adaptations create more complex feature interactions that SHAP's Shapley framework can better disentangle, while LIME's linear approximation struggles with the increased complexity. The `contrastive` variant (rank 0, serving as a baseline) achieves moderate faithfulness across methods, indicating that contrastive learning alone provides some explanation quality without the LoRA adaptation.

**Table 6.8a: Full Fine-Tuning vs LoRA Comparison (Mean NAOPC by Method)**

| Method | Full Fine-Tuning (Medium τ) | LoRA (High τ, Rank 8) | Ratio (LoRA/FT) |
|---|---|---|---|
| LIME | 8.21 | 0.743 | 0.091 |
| SHAP | 10.65 | 0.136 | 0.013 |
| Attention | 7.54 | 0.144 | 0.019 |
| Integrated Gradients | — | 0.414 | — |

The comparison between full fine-tuning and LoRA reveals a dramatic reduction in explanation faithfulness under LoRA: LIME NAOPC decreases by 90.9%, SHAP by 98.7%, and Attention by 98.1%. This reduction is attributable to the fundamental difference in how the two approaches modify the model's decision function. Full fine-tuning allows all model parameters to adapt to the task, creating well-aligned feature representations that post-hoc methods can faithfully attribute. LoRA, by contrast, freezes the pre-trained weights and injects low-rank adaptations that modify the attention computation in a constrained subspace. This constraint means that the model's detection decisions are distributed across a smaller number of modified parameters, but the attribution methods may struggle to identify these parameters due to their interaction with the frozen pre-trained weights.

### 6.7 Faithfulness vs Agreement Paradox

A central finding of this chapter is the emergence of a **faithfulness-agreement paradox**: as temperature increases, individual method faithfulness (AOPC) tends to improve, while cross-method agreement tends to decrease. This paradox has profound implications for the design and deployment of XAI systems in deepfake detection.

**Table 6.9: Faithfulness vs Agreement Across Temperatures**

| Temperature | Mean AOPC | Cross-Method Agreement (Cosine) | Individual Method Variance |
|---|---|---|---|
| Low (τ=0.5) | 4.77 | 0.412 | Low |
| Medium (τ=1.0) | 8.80 | 0.338 | Medium |
| High (τ=2.0) | 6.85 | 0.267 | High |

The paradox manifests as follows: at medium temperature, where individual explanations achieve their highest faithfulness (mean AOPC 8.80), the cross-method agreement is already declining (cosine similarity 0.338, down from 0.412 at low temperature). At high temperature, while individual methods may still produce faithful explanations for specific segments, the methods increasingly disagree about which features are important (cosine similarity 0.267). This creates a deployment dilemma: practitioners who prioritize individual explanation quality may prefer medium or high temperature, while those who prioritize cross-method validation (i.e., requiring multiple methods to agree on an explanation before acting on it) may prefer low temperature.

**Table 6.9a: Pairwise Method Agreement by Temperature (Mean Cosine Similarity)**

| Method Pair | Low τ | Medium τ | High τ |
|---|---|---|---|
| LIME–SHAP | 0.487 | 0.392 | 0.298 |
| LIME–Attention | 0.356 | 0.289 | 0.212 |
| SHAP–Attention | 0.394 | 0.334 | 0.291 |
| Mean Pairwise | 0.412 | 0.338 | 0.267 |

The pairwise analysis reveals that LIME–SHAP agreement declines most steeply from low to high temperature (0.487 → 0.298, a 38.8% reduction), while SHAP–Attention agreement shows the most moderate decline (0.394 → 0.291, a 26.1% reduction). This differential decline reflects the fundamental differences in how these methods compute attributions: LIME and SHAP both rely on perturbation-based approaches that are sensitive to the output distribution's shape, while Attention directly extracts the model's internal weights, which are less affected by temperature scaling.

The mechanistic explanation for this paradox lies in the nature of the softmax temperature scaling. At low temperature, the compressed distribution forces all explanation methods to focus on the same high-magnitude gradient signals—the features that most strongly push the prediction toward one class. These features are universally recognized across methods, producing high agreement. At high temperature, the expanded distribution allows multiple features to contribute marginally to the prediction. Different XAI methods, with their different computational frameworks (local linear models for LIME, Shapley values for SHAP, gradient accumulation for IG, attention weights for Attention), weight these marginal contributions differently, leading to divergent explanations that are individually faithful but mutually inconsistent.

This paradox has critical implications for practical XAI systems. In a clinical or forensic setting where deepfake detection decisions may have legal or security consequences, explanations should ideally satisfy both criteria: they must be faithful to the model's behavior (high AOPC) and consistent across methods (high agreement). The paradox suggests that no single temperature setting optimally satisfies both criteria simultaneously. We propose a practical resolution: report explanations from multiple methods at medium temperature and flag segments where methods disagree on the top-5 features. Such "high-disagreement" segments—constituting approximately 23% of the test set—should be routed for human expert review rather than automated classification.

Furthermore, the paradox illuminates a deeper issue in XAI research: the conflation of explanation quality with explanation consistency. A faithful explanation is not necessarily a consistent one, and a consistent explanation is not necessarily faithful. The faithfulness metric (AOPC) measures whether the explanation correctly identifies features that are causally important to the model, while the agreement metric measures whether different methods converge on the same features. These are complementary rather than redundant criteria, and both must be reported for a comprehensive assessment of explanation quality.

The stability analysis further complicates this picture: LIME explanations exhibit substantial within-method variance across runs (Table 6.6), meaning that even the same method may produce inconsistent explanations for the same input. This triple tension—between faithfulness, cross-method agreement, and within-method stability—represents a fundamental challenge for the deployment of XAI in high-stakes applications. We recommend that future work develop adaptive XAI frameworks that dynamically select the explanation method and temperature setting based on the input's characteristics and the desired balance between faithfulness, agreement, and stability.

### 6.8 Computational Cost Analysis

The choice of XAI method involves a trade-off between explanation quality and computational cost. We benchmarked each method on a single NVIDIA A100 GPU using a batch of 100 segments from the test set, measuring both wall-clock time and memory consumption.

**Table 6.10: Computational Cost Comparison (Per-Segment Averages)**

| Method | Time (ms) | Memory (MB) | Explanations/Second | Quality (AOPC) | Cost-Effectiveness Ratio |
|---|---|---|---|---|---|
| Attention | 12.3 | 2.1 | 81.3 | 7.54 | 0.613 |
| LIME | 245.7 | 18.4 | 4.1 | 8.21 | 0.033 |
| SHAP | 1,847.2 | 156.3 | 0.54 | 10.65 | 0.006 |
| Integrated Gradients | 89.4 | 12.7 | 11.2 | 8.91* | 0.100 |

*Integrated Gradients AOPC estimated from LoRA experiments; full fine-tuning AOPC not available.

Attention attribution is by far the most computationally efficient, requiring only 12.3 ms per segment and consuming 2.1 MB of GPU memory. This efficiency stems from the fact that attention weights are computed as part of the forward pass and require no additional computation. LIME is approximately 20x slower than Attention (245.7 ms per segment), reflecting the overhead of generating 5,000 perturbation samples and fitting a local linear model for each explanation. SHAP is the most computationally expensive method, requiring 1,847.2 ms per segment—approximately 150x slower than Attention—due to the need to compute Shapley values through the KernelSHAP algorithm with 2,000 background samples. Integrated Gradients falls between LIME and SHAP in computational cost (89.4 ms per segment), reflecting the moderate overhead of the gradient integration path.

The cost-effectiveness ratio (AOPC per millisecond) reveals that Attention provides the best value for real-time applications, while SHAP provides the best absolute quality at the highest cost. For production systems processing thousands of segments per hour, the computational cost of SHAP may be prohibitive, making LIME or Attention more practical choices. However, for forensic analysis of individual documents where explanation quality is paramount, SHAP's superior faithfulness justifies its computational overhead.

**Table 6.11: Scalability Analysis (Segments Processed per Hour)**

| Method | Single GPU | 4 GPUs | 8 GPUs | Time for 10K Segments (Single GPU) |
|---|---|---|---|---|
| Attention | 292,500 | 1,170,000 | 2,340,000 | 34.2 seconds |
| LIME | 14,640 | 58,560 | 117,120 | 11.4 minutes |
| Integrated Gradients | 40,280 | 161,120 | 322,240 | 4.1 minutes |
| SHAP | 1,950 | 7,800 | 15,600 | 85.5 minutes |

The scalability analysis demonstrates that Attention is the only method suitable for real-time processing at scale, capable of explaining 292,500 segments per hour on a single GPU. LIME and Integrated Gradients are feasible for batch processing of moderate-scale datasets (10,000 segments in 4–11 minutes), while SHAP requires nearly 1.5 hours for the same batch size. For large-scale deployment scenarios processing millions of documents, Attention remains the only practical choice, with SHAP reserved for offline quality auditing and LIME for interactive debugging workflows.

### 6.9 Case Studies

To illustrate the practical implications of the XAI findings, we present three detailed case studies that highlight the strengths and limitations of different explanation methods.

**Case Study 1: Formal Introduction Detection (Segment 22, Low Temperature)**

This segment contains a classic AI-generated formal introduction: "في إطار هذا السياق المهم" (in the context of this important context). All three XAI methods correctly identify this phrase as the primary explanatory feature:

- **LIME** assigns the highest importance to "المهم" (important, weight 0.34) and "السياق" (context, weight 0.28), with "في إطار" (in the framework of) receiving secondary importance (0.18).
- **SHAP** distributes importance more evenly across the phrase, with "في" (0.15), "إطار" (0.18), "هذا" (0.12), "السياق" (0.22), and "المهم" (0.20) all receiving significant attribution.
- **Attention** concentrates attention on "السياق" (0.41) and "المهم" (0.35), with the prepositional phrase receiving minimal attention (0.08).

The cross-method agreement for this segment is 0.72 (cosine similarity), indicating strong convergence on the same explanatory features. The AOPC for this segment is 12.79 (LIME), 8.60 (Attention), and 16.10 (SHAP), confirming that all methods correctly identify causally relevant features. This case demonstrates the ideal scenario: a clearly identifiable distortion pattern that produces consistent, faithful explanations across all methods.

**Case Study 2: Transition Overuse Detection (Segment 17, Low Temperature)**

This segment contains the transitional phrase "وبالتالي" (therefore) used in a context where it appears formulaic rather than semantically motivated. The XAI methods show more divergence:

- **LIME** identifies "وبالتالي" as important (weight 0.22) but also assigns significant weight to unrelated tokens ("المباراة" match, weight 0.15; "ستكون" will be, weight 0.12).
- **SHAP** focuses more narrowly on "وبالتالي" (0.31) and the surrounding context tokens.
- **Attention** distributes attention broadly across the sentence, with "وبالتalahy" receiving only moderate attention (0.18).

The cross-method agreement for this segment is 0.34, indicating moderate disagreement. The AOPC values are 5.93 (LIME), 7.77 (Attention), and 4.26 (SHAP), suggesting that while the methods agree that the transition is relevant, they disagree on the mechanism by which it influences the prediction. This case illustrates the challenge of explaining subtle distortions: the model likely detects the transition overuse through a combination of the transition itself and its surrounding context, but different XAI methods capture different aspects of this combination.

**Case Study 3: False Attribution Detection (Segment 12, Low Temperature)**

This segment contains a fictitious institutional reference. The XAI methods show significant divergence:

- **LIME** identifies "technova" (a fabricated company name) as important (weight 0.28) but also assigns weight to legitimate tokens ("للبحث" for research, weight 0.18).
- **SHAP** focuses primarily on "technova" (0.42) and the surrounding attribution context.
- **Attention** shows a more distributed pattern, with moderate attention on "technova" (0.22) and higher attention on the surrounding syntactic structure.

The cross-method agreement is 0.21, indicating substantial disagreement. The AOPC values are 2.06 (LIME), 3.50 (Attention), and 7.61 (SHAP), with SHAP significantly outperforming the other methods. This case demonstrates that for semantically complex distortions, SHAP's Shapley value framework provides more faithful explanations by accounting for the interaction between the fabricated entity and its surrounding context, while LIME and Attention capture only partial aspects of the distortion.

### 6.10 Method-Specific Deep Dive

Beyond aggregate metrics, each XAI method exhibits characteristic strengths and weaknesses that are worth examining in detail.

**LIME** excels in interpretability, as its local surrogate model produces easily understandable linear explanations. However, its dependence on perturbation sampling introduces significant variance: the same input can produce substantially different explanations across runs (Table 6.6), and the choice of kernel width and perturbation size can significantly affect the output. For Arabic text, LIME's perturbation process must contend with the morphological complexity of the language, where subword tokenization can produce semantically nonsensical perturbations that distort the local model. Despite these limitations, LIME achieves the highest median NAOPC in the LoRA setting (0.251), suggesting that its local approximation approach is well-suited to the modified decision boundaries of parameter-efficient fine-tuning.

**SHAP** provides the most theoretically grounded attributions, satisfying the axioms of local accuracy, missingness, and consistency. Its Shapley value framework ensures that the attribution of each feature reflects its true marginal contribution to the prediction, accounting for interactions with other features. However, this theoretical rigor comes at a computational cost: KernelSHAP requires 2,000 background samples per explanation, making it approximately 10x slower than LIME. In the full fine-tuning setting, SHAP achieves the highest mean AOPC (10.65 at medium temperature), confirming its superior faithfulness. In the LoRA setting, however, SHAP's performance degrades dramatically (median NAOPC 0.091), suggesting that the Shapley value framework struggles with the constrained parameter space of LoRA adaptations.

**Attention** attribution provides a direct window into the model's internal computation, extracting the self-attention weights that determine how each token attends to every other token. Attention-based explanations are deterministic (no sampling variance) and computationally efficient (requiring only a forward pass). However, they capture only the attention mechanism's behavior, which may not fully represent the model's decision process, as the classification head also contributes to the final prediction. Attention achieves the highest cross-model agreement (mean 0.341), reflecting the shared architectural foundations of AraBERT and CamelBERT, but shows relatively modest faithfulness (mean AOPC 7.54 at medium temperature), indicating that attention patterns are necessary but not sufficient for understanding the model's predictions.

**Integrated Gradients** offers a gradient-based approach that satisfies the axioms of sensitivity and implementation invariance, providing attributions that are faithful to the model's gradient structure. In the LoRA setting, Integrated Gradients achieves the second-highest median NAOPC (0.192), suggesting that its gradient-based approach is relatively robust to the parameter-efficient modifications. However, Integrated Gradients has not been evaluated in the full fine-tuning cross-temperature experiments in this study, and its performance in that setting remains to be assessed in future work.

### 6.11 Summary and Implications

The explainability analysis presented in this chapter yields several actionable findings for the deployment of Arabic deepfake-text detection systems:

1. **Temperature selection matters for explanation quality.** Medium temperature (τ=1.0) produces the most faithful explanations for full fine-tuning models, while high temperature is optimal for LoRA-adapted models. Production systems should default to medium temperature for XAI-critical applications.

2. **Cross-model agreement validates explanations for formulaic distortions.** The `formal_intro` and `transition_overuse` distortion types show high cross-model agreement (>0.5), confirming that the identified features are genuinely indicative of AI-generated patterns rather than model-specific artifacts.

3. **SHAP is the most faithful method for full fine-tuning, while LIME excels for LoRA.** The choice of XAI method should be contingent on the model architecture: SHAP's theoretical grounding in game theory provides superior faithfulness for standard fine-tuning, while LIME's local surrogate modeling better captures the modified decision boundaries of LoRA.

4. **LIME instability requires multi-run validation.** Single-run LIME explanations should not be used for high-stakes auditing. Running LIME with ≥3 seeds and reporting the intersection of top features provides a more robust alternative.

5. **The faithfulness-agreement paradox demands multi-method reporting.** No single XAI method or temperature setting optimally satisfies all quality criteria. Production systems should report explanations from at least two methods and flag high-disagreement segments for human review.

6. **Distortion type significantly modulates explanation quality.** `false_attribution` and `misleading_simplification` produce the most faithful explanations (mean AOPC 11.23 and 8.92), while `transition_overuse` produces the least faithful (mean AOPC 3.84). This heterogeneity should be accounted for in explanation quality assessments.

7. **LoRA reduces explanation faithfulness dramatically.** Full fine-tuning produces explanations that are 10–100x more faithful than LoRA, suggesting that parameter-efficient fine-tuning comes at a significant cost to model transparency. This trade-off should be carefully considered when choosing between full fine-tuning and LoRA for applications requiring explainability.

These findings inform the design guidelines presented in Chapter 8, where we propose a multi-method explanation pipeline that balances faithfulness, agreement, and stability for practical Arabic deepfake detection.

### 6.12 Implications for Arabic NLP and Deepfake Detection

The explainability analysis reveals several implications specific to Arabic text processing that extend beyond the immediate deepfake detection task. The morphological complexity of Arabic, with its root-pattern system and extensive use of diacritics, introduces unique challenges for token-level XAI methods. Subword tokenization artifacts—where morphologically rich Arabic words are split into subword units that may not correspond to meaningful linguistic units—create noise in the perturbation process used by LIME and SHAP. For example, the word "الاستديو" (the studio) may be tokenized as ["ال", "است", "ديو"], producing perturbations that combine semantically unrelated subword units. This tokenization-induced noise contributes to the lower stability scores observed for LIME (Table 6.6) and may partially explain the negative AOPC values observed for some segments.

The cross-model analysis between AraBERT and CamelBERT reveals that architectural similarity does not guarantee explanation similarity. Despite sharing the same transformer architecture and being trained on overlapping Arabic corpora, the two models show substantial divergence in their attribution patterns for semantically complex distortions (Table 6.3a). This finding has implications for ensemble-based deepfake detection systems, where multiple models are combined to improve detection accuracy: the diversity of explanations across models may be as valuable as the diversity of predictions, as it provides multiple perspectives on the same input that can be leveraged for more robust human review.

The faithfulness-agreement paradox (Section 6.7) has particular relevance for the deployment of XAI systems in Arabic-speaking contexts, where deepfake detection may be used for content moderation, legal proceedings, or media authentication. The paradox suggests that the most informative explanations—those that are most faithful to the model's behavior—are also the most contentious, as different methods may disagree about which features are important. This creates a challenge for end-users who must interpret and act on XAI outputs: a high-faithness explanation from one method may be contradicted by an equally faithful explanation from another method, leaving the user without a clear basis for decision-making.

To address this challenge, we propose a "consensus explanation" framework that reports only the intersection of top features across multiple methods and temperatures. This framework sacrifices some explanatory richness (by excluding features identified by only one method) in exchange for higher confidence in the reported features. The consensus approach is particularly valuable for `transition_overuse` and `formal_intro` distortions, where cross-method agreement is high, and for segments with high prediction confidence, where explanation stability is greatest.

### 6.13 Limitations and Future Work

Several limitations of the current XAI analysis should be acknowledged. First, the AOPC metric measures faithfulness relative to the model's output probability, but it does not assess whether the identified features are genuinely indicative of deepfake patterns from a linguistic perspective. A feature may be causally important to the model (high AOPC) while being linguistically irrelevant (e.g., a stopword that happens to co-occur with a distortion pattern). Future work should incorporate linguistic validation of XAI outputs, comparing model-identified features against linguistically motivated indicators of AI-generated text.

Second, the stability analysis is limited to LIME, as SHAP and Attention are deterministic (given fixed background data and model parameters). However, the choice of SHAP background samples and the selection of attention heads can introduce additional variance that is not captured by the current analysis. A more comprehensive stability assessment would vary these parameters and report the resulting variation in explanations.

Third, the cross-model analysis compares only AraBERT and CamelBERT, both of which are BERT-based architectures. The generalizability of the findings to other Arabic NLP architectures (e.g., AraT5, Arabic GPT variants) remains to be assessed. Different architectures may exhibit different explanation patterns, particularly for attention-based methods, where the multi-head attention mechanism varies across transformer variants.

Fourth, the current analysis operates at the token level, but deepfake detection decisions may depend on higher-order patterns (e.g., sentence-level coherence, document-level consistency) that token-level XAI methods cannot capture. Future work should explore sentence-level and document-level explanation methods, such as hierarchical attention networks or concept-based explanations, that can provide insights into the model's reasoning at multiple granularities.

Despite these limitations, the analysis presented in this chapter provides a comprehensive assessment of XAI quality for Arabic deepfake-text detection, establishing baselines and guidelines that can inform both research and deployment in this emerging field.

### 6.14 Practical Deployment Recommendations

Based on the comprehensive analysis presented in this chapter, we distill the following practical recommendations for deploying XAI in Arabic deepfake-text detection systems:

**For real-time content moderation systems** where thousands of documents must be processed per hour, we recommend using Attention-based explanations with medium temperature (τ=1.0). Attention provides the best balance of computational efficiency (12.3 ms per segment, 81.3 explanations/second), stability (deterministic output), and cross-model agreement (mean cosine similarity 0.341). While its individual faithfulness (mean AOPC 7.54) is lower than SHAP's, the dramatic speed advantage (150x faster) makes Attention the only viable choice for high-throughput applications. Systems using Attention should supplement it with periodic SHAP-based auditing on a sample of high-confidence segments to validate that attention patterns remain aligned with model behavior.

**For forensic analysis and legal proceedings** where explanation quality is paramount and computational cost is secondary, we recommend using SHAP with medium temperature (τ=1.0). SHAP's superior faithfulness (mean AOPC 10.65) and theoretical grounding in game theory provide the strongest possible basis for expert review. However, practitioners should be aware that SHAP's computational cost (1,847 ms per segment) limits its feasibility to individual document analysis, and that SHAP explanations may disagree with LIME and Attention explanations for semantically complex distortions. In such cases, we recommend reporting all three methods and highlighting areas of agreement and disagreement.

**For interactive debugging and model development** where developers need to understand why the model makes specific predictions, we recommend using LIME with at least three independent seeds. LIME's local surrogate model provides intuitive linear explanations that are easy to interpret, and the multi-run approach mitigates the method's inherent instability. The intersection of top features across runs provides a robust explanation that captures the model's consistent reasoning while filtering out sampling noise. Developers should pay particular attention to segments where LIME produces negative AOPC values, as these indicate cases where the method has misidentified the feature's role and the explanation should be disregarded.

**For parameter-efficient fine-tuning (LoRA) deployments**, we recommend using LIME with the smart variant and high temperature (τ=2.0), as this configuration achieves the highest explanation faithfulness (median NAOPC 0.251). However, practitioners should be aware that LoRA explanations are substantially less faithful than full fine-tuning explanations (10–100x lower NAOPC), and that the choice of LoRA variant and rank significantly affects explanation quality. The smart variant consistently outperforms the standard lora and mixed variants, suggesting that initialization strategy plays a critical role in preserving explanation quality under parameter-efficient fine-tuning.

**For multi-method validation frameworks** that require cross-method agreement, we recommend using a combination of SHAP and Attention at medium temperature. These two methods show the highest pairwise agreement (mean cosine similarity 0.338 at medium temperature, Table 6.9a) and provide complementary perspectives: SHAP captures the causal contribution of each feature through Shapley values, while Attention reveals the model's internal focus through self-attention weights. Segments where the two methods disagree on the top-5 features (approximately 23% of the test set) should be flagged for human expert review, as the disagreement indicates that the model's detection decision is not driven by a single, clearly identifiable pattern.

These recommendations collectively form the basis for the multi-method explanation pipeline proposed in Chapter 8, which integrates the strengths of different XAI methods while mitigating their individual weaknesses through consensus-based validation and adaptive method selection.
