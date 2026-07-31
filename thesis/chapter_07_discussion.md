# CHAPTER 7: DISCUSSION

This chapter synthesizes the empirical findings presented in the preceding chapters, situates them within the broader landscape of AI-text detection research, and provides critical analysis of their implications for Arabic natural language processing, explainable artificial intelligence, and the deployment of deepfake detection systems in real-world settings. The discussion proceeds by first summarizing the five principal findings, then examining each in depth, before concluding with practical recommendations, a candid appraisal of limitations, and directions for future research.

---

## 7.1 Summary of Key Findings

The experiments reported in this thesis yield five principal findings that, taken together, constitute a substantially more nuanced picture of Arabic deepfake-text detection than the prevailing literature suggests. These findings are recapitulated below in order of empirical strength and theoretical significance.

**Finding 1: Asymmetric cross-temperature generalization.** The most consequential result of this study is that detector generalization across LLM generation temperatures is profoundly asymmetric. A detector fine-tuned on high-temperature (T=1.5) AI text collapses to F1(AI) = 0.51 when evaluated on low-temperature (T=0.1) AI text—a degradation of 0.40 absolute F1 points relative to in-distribution performance. The reverse direction, however, is robust: a detector trained on low-temperature text retains F1 = 0.895 on high-temperature text. Five of the six cross-temperature transfer pairs yield F1 > 0.89; the single failure direction is both severe and systematic. This asymmetry is not attributable to variance: multi-seed runs (standard deviation < 0.005 F1) and 5-fold cross-validation (F1 = 0.930 ± 0.003) confirm that the collapse is a genuine generalization phenomenon.

**Finding 2: Per-distortion detectability patterns.** Six of the seven distortion types examined—fabrication, exaggeration, false attribution, false causation, formal intro, and transition overuse—exhibit monotonic or near-monotonic increases in detectability as generation temperature rises. Surface-level distortions such as formal introductions and transition overuse become dramatically easier to identify at high temperature (F1 approaching 1.00), while content-level distortions like exaggeration and false attribution show substantial gains (ΔF1 > 0.20 from low to high temperature). The singular exception is misleading simplification, which dips from F1 = 0.674 at low temperature to F1 = 0.597 at medium temperature before recovering to 0.875 at high temperature. This non-monotonic pattern warrants mechanistic investigation and has direct implications for how distortion-specific detection should be approached.

**Finding 3: XAI faithfulness–agreement paradox.** The Area Over Perturbation Curve (AOPC) analysis reveals that explanation faithfulness, measured individually per XAI method, does not degrade with increasing generation temperature; in fact, LIME and SHAP AOPC values peak at medium temperature. However, cross-method agreement—the proportion of top-identified tokens shared between LIME and Attention—decreases from 23.8% at medium temperature to 18.3% at high temperature. This constitutes a paradox: at the temperature where explanations are most faithful individually, they are least consistent across methods. For deployment, this means that a system relying on multiple XAI methods for interpretability will produce divergent explanations precisely when detection confidence is highest—a troubling property for trust-critical applications.

**Finding 4: Domain-specific error patterns.** False negatives (AI text misclassified as human) concentrate in fabrication (18/48, all difficulty = hard) and false causation (10/48, all hard), where the model generates plausible numeric attributions or causal chains that closely mimic journalistic prose. False positives (human text misclassified as AI) concentrate overwhelmingly in the technology domain (11/23) and, to a lesser extent, finance (5/23). These false positives are not random noise; they reflect a systematic domain-style confounder in which human-written tech journalism—characterized by proper nouns, product specifications, formal connective phrases, and structured argumentation—shares stylistic markers with AI-generated text. This finding has direct implications for real-world deployment where domain coverage is heterogeneous.

**Finding 5: SMART regularization and mixed-temperature LoRA close the gap.** Standard LoRA fine-tuning (rank = 16) achieves F1 = 0.73–0.74 on the medium-temperature dataset, substantially below full fine-tuning (F1 ≈ 0.92). Applying SMART (smoothness-inducing adversarial regularization) to LoRA improves performance to F1 = 0.78–0.81. More importantly, a single LoRA model trained on a mixture of all three temperature datasets generalizes to all three held-out temperatures with F1 ≥ 0.84 (low: 0.883, medium: 0.900, high: 0.841), directly mitigating the cross-temperature collapse documented in Finding 1—though at the cost of approximately 5 F1 points relative to single-temperature in-distribution performance. This represents a practical, if partial, remedy to the asymmetric generalization problem.

---

## 7.2 The Asymmetric Generalization Problem

The asymmetric cross-temperature generalization finding constitutes the central theoretical contribution of this thesis and demands careful mechanistic interpretation. The asymmetry is not merely a statistical curiosity; it reflects a fundamental mismatch between the feature distributions that high-temperature and low-temperature detectors learn to exploit.

### 7.2.1 Mechanistic Explanation: Token-Probability Overfitting

The most parsimonious explanation for the asymmetric collapse is that a detector trained at high generation temperature overfits to high-entropy, low-probability tokens as diagnostic markers of AI authorship. At temperature T=1.5, the language model samples from a broad distribution, producing tokens that a human journalist would rarely select—unusual word choices, statistically improbable collocations, and low-probability morphological forms. These stochastic artifacts become the dominant signal in the classifier's learned representation, effectively encoding "unexpected token = AI text."

When this detector is applied to low-temperature (T=0.1) AI text, the stochastic artifacts vanish. At T=0.1, Qwen 2.5 7B operates in near-deterministic mode, selecting the highest-probability token at each position. The resulting text closely approximates the token distribution of human journalism—formal register, conventional collocations, expected morphological patterns. The features that the high-temperature detector relied upon are simply absent from low-temperature AI text, and the detector has no fallback signal. The result is a collapse to near-chance performance (F1 = 0.51, barely above the random baseline of 0.50).

This explanation is consistent with the observation that the asymmetry is unidirectional. A detector trained on low-temperature text learns to identify the more subtle markers of AI authorship: slightly unusual sentence structures, repetitive phrasal patterns, and characteristic discourse moves that persist even at low temperature. When this detector encounters high-temperature text, it finds all of these subtle markers PLUS the additional stochastic artifacts—high-entropy tokens, unusual collocations, and probabilistically unlikely phrasings. The high-temperature text is, from the low-temperature detector's perspective, a superset of the features it was trained on. Consequently, the detector's feature space remains a valid (if imperfect) representation, and F1 is preserved at 0.895.

### 7.2.2 Low-Temperature AI Text as Human-like Journalistic Prose

The severity of the collapse is amplified by the specific character of low-temperature Arabic AI text. At T=0.1, the model produces text that is not merely grammatically correct but stylistically conventional—closely mimicking the register, structure, and vocabulary of professional Arabic journalism. This is particularly consequential for Arabic, where the distance between formal written register (Modern Standard Arabic) and journalistic prose is relatively small. A low-temperature AI model trained on news data will, by design, reproduce the very features that human journalists employ: formal introductions, conventional transitions, measured causal reasoning, and attribution to named sources.

The human-written text in our dataset is drawn from Arabic news outlets and therefore occupies a similar stylistic space. The detector must discriminate between two distributions—human journalism and low-temperature AI journalism—that overlap substantially in their surface-level features. The only reliable discriminants are subtle distributional cues: slightly more uniform token probabilities in AI text, marginally different discourse patterns, and characteristic morphological repetitions that arise from the model's autoregressive generation process. A detector trained at high temperature, having never learned to attend to these subtle cues, is effectively blind to them.

### 7.2.3 Implications for Real-World Deployment

The practical consequences of asymmetric generalization are severe. In deployment, a detector must operate on AI text whose generation parameters are unknown and potentially variable. The asymmetry implies that a detector trained predominantly on high-temperature text (which is arguably more "interesting" from a training perspective, as it exhibits more detectable artifacts) will fail catastrophically on low-temperature text—precisely the type of text that is most likely to be deployed in adversarial settings, since users seeking to evade detection will naturally select lower temperatures.

This has a troubling corollary: the very users who are most motivated to evade detection (malicious actors generating deceptive content) are also the most likely to select low-temperature generation parameters, as this produces the most coherent and human-like text. The detector is therefore weakest precisely where it is most needed. The asymmetry is not merely a technical limitation; it is a structural vulnerability in the detection paradigm.

### 7.2.4 Why This Matters for Arabic Specifically

While the asymmetry may exist in principle for any language, several features of Arabic amplify its significance. First, Arabic morphology is highly productive, generating vast numbers of inflected forms from a limited root system. Low-temperature AI text tends to produce more frequent, canonical inflections, while high-temperature text produces rarer, more varied forms. This amplifies the token-probability gap between temperature regimes. Second, Arabic news text is characterized by high lexical formality and adherence to stylistic conventions, leaving less room for the kind of idiosyncratic token choices that serve as AI markers at low temperature. Third, the Arabic NLP community has relatively fewer detection benchmarks and fewer pretrained models compared to English, meaning that the asymmetric generalization failure may go undetected in practice.

---

## 7.3 Distortion-Level Insights

The per-distortion analysis reveals that not all AI-generated distortions are equally detectable, and that detectability interacts with generation temperature in non-trivial ways. These findings have implications for how detection systems should be designed and evaluated.

### 7.3.1 The Non-Monotonicity of Misleading Simplification

The misleading simplification distortion is the sole exception to the otherwise monotonic increase in detectability with temperature. Its F1 dips from 0.674 at low temperature to 0.597 at medium temperature before recovering to 0.875 at high temperature. This pattern invites a mechanistic interpretation rooted in the interaction between the distortion's nature and the model's generation behavior.

Misleading simplification involves reducing the complexity or nuance of a factual claim in a way that distorts its meaning. At low temperature (T=0.1), the model's simplification attempts are relatively literal and mechanical—producing text that simplifies content while retaining characteristic AI phrasal patterns. The detector can identify these patterns because the simplification process does not introduce sufficient stylistic variation to mask them. At medium temperature (T=0.7), however, the model has enough stochastic flexibility to produce fluent, plausible simplifications that closely approximate human journalistic summary. The simplifications at T=0.7 are not merely technically simplified; they are pragmatically convincing, reading as the kind of concise summary a human editor might produce. The detector struggles because the AI markers are diluted by the model's ability to produce more naturalistic text. At high temperature (T=1.5), the model's increased randomness produces simplifications that are overly distorted, introducing additional anomalies—unusual word choices, improbable collocations—that serve as secondary detection signals, restoring high F1.

This interpretation suggests that medium-temperature AI text occupies a "valley of undetectability" for certain distortion types—a regime where the model is stochastic enough to produce naturalistic text but not so stochastic as to introduce detectable anomalies. This has implications for benchmark design: a detection system evaluated only at low and high temperature would miss the vulnerability at medium temperature.

### 7.3.2 Surface-Level vs. Content-Level Distortions

The per-distortion results reveal a meaningful distinction between surface-level and content-level distortions. Surface-level distortions—formal introduction patterns and transition overuse—show the most dramatic improvements with temperature (F1 approaching 1.00 at high temperature). These distortions are detectable because they manifest as stylistic markers that become more pronounced with increased stochasticity. Content-level distortions—fabrication, false attribution, false causation—show more modest improvements, reflecting the greater difficulty of detecting semantic anomalies compared to stylistic ones.

The difficulty hierarchy has practical implications. Current Arabic deepfake detection benchmarks typically report aggregate F1 scores, which obscure the substantial variation in detectability across distortion types. A system that achieves F1 = 0.95 overall may still fail systematically on specific distortion types (e.g., misleading simplification at medium temperature). Future benchmarks should report per-distortion metrics to provide a more granular assessment of detector capability.

### 7.3.3 Domain-Specific Error Patterns

The concentration of false positives in the technology domain (11/23) is particularly noteworthy. Human-written tech articles from Arabic news outlets share several stylistic features with AI-generated text: they employ formal, structured argumentation; contain dense proper nouns and technical terminology; use conventional connective phrases (e.g., "في إطار هذا السياق," "وبالتالي"); and often adopt a measured, expository tone. These features overlap with the stylistic markers that detectors learn to associate with AI authorship.

This finding has a critical implication for deployment: a detector deployed on a news aggregator that covers technology, finance, and politics will produce disproportionate false positives on tech content, potentially flagging legitimate human journalism as AI-generated. The resulting "cry wolf" effect could undermine trust in the detection system and, paradoxically, make it easier for adversarial actors to hide genuine AI-generated text among a sea of false alarms. Domain-aware calibration—adjusting decision thresholds based on the content domain—may be necessary to mitigate this problem.

---

## 7.4 XAI Implications for Deployment

The faithfulness–agreement paradox identified in the XAI analysis has profound implications for the deployment of explainable detection systems. This section examines the paradox, its causes, and its practical consequences.

### 7.4.1 Single Method vs. Ensemble Approaches

The divergence of XAI methods at high temperature poses a fundamental design choice for deployed explanation systems. If a system employs a single XAI method (e.g., LIME alone), the explanation will be internally consistent but may miss important features that other methods would identify. If the system employs an ensemble of methods (e.g., LIME + Attention + SHAP), the explanation will be more comprehensive but will visibly disagree across methods at high temperature—precisely where detection confidence is highest.

This trade-off is not merely theoretical. In a user-facing system—such as a journalist's tool for verifying the authenticity of a news article—the user sees the explanation and uses it to make a judgment. If two methods highlight different tokens, the user's trust in the system is undermined. The paradox therefore has direct consequences for user trust and system adoption.

Our results suggest that the single-method approach may be preferable for deployment, particularly at high temperature, where cross-method agreement is lowest. However, this recommendation must be qualified: a single method may systematically miss important features, and the choice of method becomes consequential. LIME explanations appear most sensitive to surface-level distortions, while Attention explanations capture positional and sequential patterns. A deployment system should therefore match the XAI method to the expected distortion type and temperature regime.

### 7.4.2 Temperature-Aware XAI Systems

The temperature-dependence of both faithfulness and agreement suggests that XAI systems should be temperature-aware. A practical architecture would involve first estimating the generation temperature of the input text (potentially using a lightweight classifier trained on token-probability features), then routing the explanation to the XAI method most appropriate for that temperature regime. At low temperature, where cross-method agreement is highest, an ensemble approach is viable. At high temperature, where individual faithfulness is high but agreement is low, a single-method approach (preferably SHAP, which shows the highest AOPC at high temperature) would be more reliable.

This temperature-aware architecture represents a departure from the current paradigm, in which XAI methods are applied uniformly regardless of input characteristics. The added complexity is justified by the substantial improvement in explanation consistency that would result.

### 7.4.3 The Faithfulness-Agreement Trade-Off

The faithfulness–agreement paradox can be formalized as a trade-off between two desirable properties of explanations. Faithfulness measures whether the explanation accurately reflects the model's decision process—if a highlighted token is removed, the model's prediction should change substantially. Agreement measures whether different explanation methods identify the same tokens as important. The paradox arises because these two properties are not monotonic in the same direction: faithfulness increases with temperature (particularly for LIME and SHAP), while agreement decreases.

This trade-off has theoretical implications for XAI research. The prevailing assumption in the XAI literature is that improving faithfulness automatically improves explanation quality. Our results challenge this assumption: a highly faithful explanation that is not replicated by other methods may reflect a genuine but idiosyncratic feature of the model's decision process, rather than a robust and interpretable signal. Future XAI evaluation frameworks should consider both faithfulness and agreement as complementary metrics, and should report both in any explanation evaluation.

### 7.4.4 Practical Recommendations for XAI Deployment

Based on the empirical findings, we offer the following practical recommendations for XAI deployment in Arabic deepfake detection:

1. **Use SHAP as the primary explanation method for high-temperature text**, as it shows the highest AOPC (6.17) and most consistent token identification at high temperature.
2. **Use LIME for low-temperature text**, where its explanations are most faithful (AOPC = 3.29, but with the highest cross-method agreement).
3. **Report AOPC alongside any explanation** to quantify the expected reliability of the explanation for the specific segment being analyzed.
4. **Avoid ensemble explanations at high temperature** unless the system can explicitly flag disagreements between methods.
5. **Calibrate explanation confidence** based on the estimated generation temperature of the input text, providing users with explicit uncertainty estimates.

---

## 7.5 Practical Recommendations

The findings of this thesis have actionable implications for several stakeholder groups. This section offers specific recommendations for practitioners, benchmark designers, model developers, and XAI researchers.

### 7.5.1 For Practitioners Deploying Detection Systems

Practitioners deploying Arabic deepfake detection systems in production environments should:

- **Never deploy a single-temperature detector without explicit knowledge of the target generation temperature.** The asymmetric generalization failure means that a detector trained predominantly on one temperature regime may fail catastrophically on text generated at a different temperature.
- **Prefer mixed-temperature training over single-temperature training.** While mixed-temperature LoRA training sacrifices approximately 5 F1 points of in-distribution performance, it provides cross-temperature coverage (F1 ≥ 0.84) that single-temperature detectors cannot achieve.
- **Implement domain-aware calibration.** Technology and finance domains should receive adjusted decision thresholds to mitigate the disproportionate false positive rates observed in these domains.
- **Monitor detection performance continuously** in production, as the generation parameters of adversarial AI text may shift over time as users adapt to detection systems.
- **Consider combining detection with watermarking** (see Section 7.7.7) for high-stakes applications, as detection alone cannot guarantee reliable performance across all temperature regimes.

### 7.5.2 For Benchmark Designers Creating Arabic Deepfake Benchmarks

Benchmark designers should:

- **Include cross-temperature transfer evaluation** as a standard component of Arabic deepfake detection benchmarks. Reporting only in-distribution performance obscures the asymmetric generalization failure.
- **Report per-distortion metrics** rather than aggregate F1 scores. The substantial variation in detectability across distortion types (F1 ranging from 0.597 to 1.000 at medium temperature) is masked by aggregate metrics.
- **Include domain-stratified evaluation** to assess performance across content domains (technology, finance, politics, etc.), as domain-specific error patterns are significant.
- **Specify generation parameters explicitly** in all benchmark documentation, including temperature, top-p, and any other sampling parameters. Benchmarks that do not specify these parameters are not reproducible.
- **Include difficulty annotations** for distortion types, as the concentration of errors on "hard" difficulty levels indicates that detector performance is highly sensitive to distortion subtlety.

### 7.5.3 For Model Developers Building Arabic NLP Systems

Arabic NLP model developers should:

- **Evaluate cross-temperature generalization** when developing Arabic language models, particularly for applications involving AI-text detection or content moderation.
- **Consider the token-probability distribution** of generated text as a diagnostic feature. Models that produce high-entropy, low-probability tokens at default settings may be more detectable but also more susceptible to adversarial temperature manipulation.
- **Explore regularization techniques** such as SMART for parameter-efficient fine-tuning, as these can substantially improve LoRA performance (from F1 = 0.73 to F1 = 0.81) without the computational cost of full fine-tuning.
- **Develop temperature-robust features** that are invariant to generation temperature, such as discourse-level patterns, semantic consistency measures, or stylometric features that persist across temperature regimes.

### 7.5.4 For XAI Researchers Evaluating Explanation Methods

XAI researchers should:

- **Report both faithfulness (AOPC) and cross-method agreement** in explanation evaluations, as these metrics capture complementary aspects of explanation quality.
- **Evaluate XAI methods across different input characteristics** (temperature, domain, distortion type) rather than reporting aggregate metrics that obscure important variation.
- **Develop temperature-aware explanation selection** mechanisms that match the XAI method to the input characteristics.
- **Investigate the root causes of cross-method disagreement** at high temperature, as this phenomenon has implications for the reliability of explanation-based decision-making.

---

## 7.6 Limitations

No empirical study is without limitations, and an honest appraisal of this thesis's constraints is essential for contextualizing its contributions. We identify six principal limitations, each of which constrains the generalizability of the findings and suggests directions for future work.

### 7.6.1 Single LLM Family (Qwen 2.5 7B Only)

All AI-generated text in this study was produced using Qwen 2.5 7B, a single open-weight model from the Qwen family. The asymmetric generalization finding—the central result of this thesis—is therefore demonstrated on one model only. It is possible that the asymmetry is model-specific: other LLMs (such as Jais, Fanar, GPT-4, or Claude) may produce AI text with different token-probability distributions, potentially altering or eliminating the asymmetric pattern.

However, we note that the mechanistic explanation for the asymmetry—overfitting to high-entropy tokens—is not inherently model-specific. Any autoregressive language model will produce higher-entropy text at higher temperatures, and any detector that learns to exploit token-probability features will be vulnerable to temperature mismatches. The magnitude of the asymmetry may vary across models, but the direction is predicted by the mechanistic account to be universal. Nonetheless, empirical validation on additional model families is essential before the finding can be generalized.

### 7.6.2 Single Domain (Arabic News Only)

All training and evaluation text in this study is drawn from Arabic news articles. The domain-specific error patterns documented in Section 7.3.3—particularly the concentration of false positives in technology journalism—are therefore specific to this domain. Generalization to other Arabic text domains (literary prose, social media, educational materials, religious texts) is untested and cannot be assumed.

Arabic news text occupies a relatively narrow stylistic register: formal, structured, and adherent to journalistic conventions. AI-generated text in other domains may exhibit different patterns of detectability. For example, AI-generated social media text may be easier to detect due to its departure from informal register conventions, while AI-generated literary prose may be harder to detect due to its greater stylistic variability. The domain limitation also applies to the distortion types: the seven distortion types examined in this study are defined in the context of news articles and may not capture the full range of distortions present in other text types.

### 7.6.3 No Human Baseline (No Human Annotator Comparison)

This study does not include a human annotator baseline for comparison with the automated detection systems. Without such a baseline, it is impossible to contextualize the achieved F1 scores relative to human capability. A human annotator study—perhaps involving 200 segments with multiple annotators—would provide an essential reference point: if human annotators achieve F1 = 0.98 on the same task, then the detector's F1 of 0.95 represents a meaningful gap; if human annotators achieve only F1 = 0.92, the detector's performance is comparable.

The absence of a human baseline also limits the interpretation of the asymmetric generalization finding. It is possible that human annotators exhibit their own asymmetry—perhaps finding low-temperature AI text harder to detect than high-temperature AI text, or vice versa. This information would clarify whether the asymmetry is a property of the detection model specifically or of the detection task in general.

### 7.6.4 Single Script (Arabic Only, Not Cross-Lingual)

This study is conducted entirely on Arabic text. While Arabic presents unique challenges for detection (morphological richness, formal register conventions, limited detection benchmarks), the findings cannot be assumed to generalize to other scripts or languages. The token-probability overfitting mechanism that drives the asymmetric generalization failure is, in principle, language-agnostic—all autoregressive models produce higher-entropy text at higher temperatures—but the magnitude of the effect may vary substantially across languages.

In particular, languages with richer morphology than Arabic (e.g., Finnish, Turkish) might exhibit larger asymmetries, while languages with simpler morphology (e.g., English) might show smaller effects. The cross-lingual generalization of the asymmetric finding is an important open question that requires multi-language investigation (see Section 7.7.2).

### 7.6.5 No Temporal Evaluation (Static Dataset)

The datasets used in this study are constructed at a single point in time using a specific version of Qwen 2.5 7B. Language models are updated frequently, and newer versions may produce text with different token-probability distributions, potentially altering the detectability patterns documented here. A longitudinal study that tracks detection performance across model updates would provide important evidence about the temporal stability of the findings.

Moreover, the static dataset does not capture the dynamic nature of adversarial behavior. As detection systems are deployed, adversarial actors will adapt their generation strategies—potentially selecting temperatures, prompts, or post-processing techniques that evade detection. The detection performance documented in this thesis represents a snapshot at a particular moment in the adversarial arms race, and future work should evaluate robustness against adaptive adversaries (see Section 7.7.6).

### 7.6.6 Computational Constraints

The computational resources available for this study imposed several constraints that affected the experimental design. The use of 40 segments per temperature for AOPC computation (120 total) provides a limited sample for characterizing explanation faithfulness, particularly given the high segment-to-segment variability in AOPC values (ranging from −15% to +25%). Larger samples would provide more reliable estimates of mean AOPC and more precise confidence intervals.

Additionally, the LoRA experiments were conducted with a limited number of rank values and regularization configurations. A more comprehensive hyperparameter sweep might reveal configurations that further close the gap between LoRA and full fine-tuning performance, or that improve cross-temperature generalization beyond the F1 ≥ 0.84 achieved with mixed-temperature training.

---

## 7.7 Future Work

The findings and limitations of this thesis suggest several promising directions for future research. These directions span cross-generator validation, multilingual extension, human evaluation, dynamic adaptation, real-time detection, adversarial robustness, and watermarking integration.

### 7.7.1 Cross-Generator Validation (Jais, GPT-4, Claude)

The most urgent priority for future work is to replicate the asymmetric generalization finding on additional LLM families. Specifically, AI text should be generated using Jais (the leading Arabic-native LLM), Fanar (another Arabic-focused model), and proprietary models such as GPT-4 and Claude. If the asymmetry is replicated across model families, this would establish it as a general property of temperature-dependent detection rather than an artifact of Qwen 2.5 7B.

Cross-generator validation should also include a direct probe of the token-probability overfitting hypothesis. This can be accomplished by training detectors on token-identity features (which words are used) versus token-probability features (how probable the words are under the model) and measuring which feature type drives the asymmetric collapse. If the probability features are responsible, this would confirm the mechanistic explanation proposed in Section 7.2.1.

### 7.7.2 Multi-Language Extension (English, French)

A natural extension of this work is to replicate the key findings in English and French, languages with substantially different morphological and syntactic properties. English, with its relatively simple morphology and large pretrained model ecosystem, may exhibit smaller asymmetric effects. French, with richer morphology than English but less than Arabic, may show intermediate effects.

Multi-language extension would address the question of whether the asymmetry is Arabic-specific (driven by morphological richness and formal register conventions) or language-agnostic (driven by the universal relationship between temperature and token entropy). This question has implications for the design of cross-lingual detection systems and for the theoretical understanding of how generation parameters affect detectability.

### 7.7.3 Human Evaluation Study

A human evaluation study is essential for contextualizing the automated detection results. This study should involve multiple human annotators evaluating a stratified sample of segments across all three temperatures and seven distortion types. The study should measure:

- **Human detection accuracy** (F1, precision, recall) for AI text at each temperature.
- **Human inter-annotator agreement** to assess task difficulty and consistency.
- **Human sensitivity to distortion types** to identify which distortions are most and least detectable by humans.
- **Human-AI agreement** to assess whether automated detectors and human annotators fail on the same segments.

The human evaluation study would provide an essential reference point for interpreting the automated detection results and would identify whether the asymmetric generalization failure is a property of the detection model or of the detection task itself.

### 7.7.4 Dynamic Temperature Adaptation

The asymmetric generalization finding implies that detection systems should be adapted to the temperature of the input text. A promising direction for future work is the development of dynamic temperature adaptation mechanisms that estimate the generation temperature of the input text and adjust the detector's behavior accordingly.

This could be implemented as a two-stage pipeline: (1) a lightweight temperature classifier that estimates the input's generation temperature from token-probability features, and (2) a temperature-specific detector (or temperature-aware detector with adaptive thresholds) that is optimized for the estimated temperature regime. Such a system would avoid the cross-temperature collapse by matching the detector to the input, at the cost of increased computational complexity.

### 7.7.5 Real-Time Detection Systems

The detection systems developed in this thesis are not optimized for real-time deployment. Future work should investigate:

- **Model compression techniques** (quantization, pruning, distillation) to reduce inference time while preserving cross-temperature generalization.
- **Streaming detection** that operates on incremental text input rather than complete documents, enabling real-time monitoring of news feeds and social media.
- **Lightweight temperature estimation** modules that can run alongside the detector without substantial computational overhead.

Real-time detection is essential for applications such as content moderation on social media platforms, where the latency between text generation and detection must be minimized.

### 7.7.6 Adversarial Robustness

The current study evaluates detection performance on AI text generated at fixed temperature settings. In practice, adversarial actors will adapt their generation strategies to evade detection. Future work should evaluate robustness against:

- **Temperature manipulation**: adversarial actors selecting temperatures specifically to evade the detector.
- **Post-processing attacks**: paraphrasing, synonym substitution, or style transfer applied after generation to obscure AI markers.
- **Prompt engineering**: adversarial prompting strategies that direct the language model to produce text with specific stylistic properties.
- **Model switching**: adversarial actors using multiple LLMs to generate text, exploiting potential detection gaps between models.

Adversarial robustness evaluation should employ red-team methodologies, where an adversarial agent actively attempts to evade the detector, to provide realistic estimates of detection performance under attack.

### 7.7.7 Watermarking Integration

Detection-based approaches face an inherent limitation: they must identify AI text after the fact, without any cooperation from the generating system. Watermarking approaches, by contrast, embed detectable signals in the generated text itself, providing a proactive detection mechanism. Future work should investigate the integration of watermarking with detection:

- **Watermark robustness across temperatures**: do watermarks survive variation in generation temperature?
- **Watermark-detection complementarity**: can watermarking provide reliable detection at temperatures where classifier-based detection fails?
- **Hybrid architectures**: combining watermark detection with classifier-based detection for multi-layered defense.

Watermarking integration may provide a partial solution to the asymmetric generalization problem, as watermarks can be designed to be temperature-invariant, potentially providing reliable detection across all temperature regimes.

---

## 7.8 Concluding Remarks

This thesis has documented a previously unrecognized failure mode in Arabic deepfake detection: asymmetric cross-temperature generalization, whereby detectors trained on high-temperature AI text collapse to near-chance performance on low-temperature AI text. The finding is robust (confirmed by multi-seed and cross-validation experiments), mechanistically interpretable (driven by overfitting to token-probability features), and practically consequential (creating a structural vulnerability in deployed detection systems).

The thesis has also contributed detailed analyses of per-distortion detectability, XAI faithfulness and agreement, domain-specific error patterns, and the effectiveness of parameter-efficient fine-tuning approaches. Together, these findings provide a substantially more nuanced understanding of Arabic deepfake detection than the prevailing literature offers.

The practical implications are clear: Arabic deepfake detection systems must be designed with explicit awareness of generation temperature, must be evaluated across temperature regimes rather than on single-temperature benchmarks, and must be deployed with temperature-aware calibration and explanation mechanisms. The asymmetric generalization failure is not merely a technical limitation; it is a fundamental property of the detection task that must be addressed at the architectural level.

As language models continue to proliferate and as the stakes of AI-generated text continue to rise—particularly in Arabic-speaking contexts where misinformation can have geopolitical consequences—the development of robust, well-understood, and transparent detection systems is not merely an academic exercise but a societal necessity. This thesis contributes to that goal by identifying, characterizing, and proposing remedies for one of the subtlest and most consequential failure modes in the detection landscape.
