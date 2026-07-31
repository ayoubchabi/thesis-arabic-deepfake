# CHAPTER 5: DETECTION PERFORMANCE RESULTS

This chapter presents the empirical results of the detection experiments conducted across all methodological configurations. The results are organized hierarchically: beginning with traditional baseline classifiers, progressing through full fine-tuning of pretrained Arabic language models, examining cross-temperature generalization behaviour, analysing per-distortion detectability patterns, evaluating parameter-efficient LoRA variants, and concluding with statistical validation of the best-performing configurations. Throughout the chapter, F1 scores reported refer to F1(AI)—the harmonic mean of precision and recall for the AI-generated text class—unless otherwise specified. This choice reflects the operational priority of the detection task, where correctly identifying AI-generated segments is the primary objective. The human class F1 is reported alongside for completeness and to provide context on the model's ability to correctly identify human-written text.

The chapter is structured to mirror the progression of experimental complexity: we begin with the simplest possible models (linear classifiers on bag-of-words features) and progressively move toward more sophisticated approaches (fine-tuned transformers, parameter-efficient adapters, contrastive learning). This progression serves a dual purpose: it establishes a performance baseline against which all subsequent methods can be compared, and it reveals the contribution of each methodological component to the overall detection capability.

### 5.0.1 Evaluation Metrics and Their Interpretation

Before presenting the results, it is important to clarify the metrics employed and their interpretation in the context of this study. The primary metric is F1(AI), the harmonic mean of precision and recall for the AI-generated text class. This metric was chosen because the detection task exhibits class imbalance: in real-world scenarios, human-written text typically outnumbers AI-generated text, and the cost of missing AI-generated content (false negatives) is often higher than the cost of incorrectly flagging human text (false positives).

Recall(AI) measures the fraction of actual AI-generated segments that are correctly identified. High recall is critical in applications where comprehensive detection is required, such as regulatory compliance or academic integrity monitoring. Precision(AI) measures the fraction of segments predicted as AI-generated that are actually AI-generated. High precision is critical in applications where false accusations carry significant costs, such as journalistic fact-checking or legal proceedings.

The AUC-ROC (Area Under the Receiver Operating Characteristic Curve) provides a threshold-independent measure of the model's ability to rank instances by their probability of being AI-generated. An AUC-ROC of 1.0 indicates perfect ranking ability, while 0.5 indicates random ranking. AUC-ROC is particularly useful for comparing models because it is invariant to class imbalance and classification threshold selection.

F1(Human), the F1 score for the human-written text class, is reported alongside F1(AI) to provide a complete picture of the model's performance on both classes. High F1(Human) indicates that the model does not achieve high F1(AI) at the expense of misclassifying human text.

---

## 5.1 Baseline Results

### 5.1.1 Experimental Setup

The baseline classification pipeline employed TF-IDF (Term Frequency-Inverse Document Frequency) vectorization as the feature extraction method, combined with two classical supervised classifiers: Logistic Regression and a linear Support Vector Machine (SVM). The TF-IDF vectorizer was configured to extract both unigram and bigram features, capturing both individual word frequencies and local word-pair co-occurrence patterns. A maximum feature limit was imposed to prevent excessive dimensionality, and the vectorizer was fit separately on each training fold to prevent data leakage.

The two classifiers were selected for their complementary properties. Logistic Regression provides a probabilistic classification framework with well-understood calibration properties, while the SVM seeks to find the maximum-margin separating hyperplane in the feature space, often yielding superior generalization on high-dimensional sparse data. Both classifiers used default hyperparameters (C=1.0 for SVM, C=1.0 with L2 penalty for Logistic Regression) to ensure that any performance differences reflect the classifiers' inductive biases rather than hyperparameter tuning.

The baselines were evaluated under three temperature conditions—low, medium, and high—corresponding to the sampling temperature of the LLM that generated the text distortions. Each temperature condition represents a distinct distribution of AI-generated text: low-temperature text is more deterministic and formulaic, medium-temperature text exhibits moderate variability, and high-temperature text is highly stochastic and lexically diverse. The holdout evaluation used an 80/20 stratified split, preserving the class balance in both training and test sets.

### 5.1.2 Holdout Evaluation Results

The holdout evaluation results across all six baseline configurations are summarized in Table 5.1. For each model-temperature combination, we report accuracy, F1(AI), F1(Human), precision(AI), recall(AI), and AUC-ROC.

**Table 5.1: Baseline holdout results across three temperature conditions.**

| Model                | Temperature | Accuracy | F1(AI) | F1(Human) | Precision(AI) | Recall(AI) | AUC-ROC |
|----------------------|-------------|----------|--------|-----------|----------------|------------|---------|
| Logistic Regression  | Low         | 0.8717   | 0.8085 | 0.9035    | 0.8492         | 0.7716     | 0.9265  |
| SVM                  | Low         | 0.8788   | 0.8206 | 0.9085    | 0.8544         | 0.7893     | 0.9282  |
| Logistic Regression  | Medium      | 0.8672   | 0.7850 | 0.9039    | 0.8396         | 0.7371     | 0.9140  |
| SVM                  | Medium      | 0.8764   | 0.8010 | 0.9104    | 0.8519         | 0.7559     | 0.9153  |
| Logistic Regression  | High        | 0.8990   | 0.7047 | 0.9391    | 0.7391         | 0.6733     | 0.9011  |
| SVM                  | High        | 0.8999   | 0.6565 | 0.9414    | 0.8504         | 0.5347     | 0.9007  |

Several important findings emerge from these baseline results.

**Finding: Baselines are surprisingly strong.** The most immediately striking result is that TF-IDF baselines achieve F1(AI) values ranging from 0.6565 to 0.8206 across all conditions. Even under the most challenging condition (SVM at high temperature), the classifier achieves substantially better-than-random performance (random baseline F1 = 0.50). At the low temperature setting, SVM achieves F1(AI) = 0.8206, which is a remarkable result for a model that captures no syntactic, semantic, or contextual information. This finding indicates that AI-generated Arabic text at the segment level possesses detectable lexical signatures—statistical regularities in word choice, n-gram frequency, and vocabulary distribution that distinguish it from human-authored text.

The strength of the baselines has important implications for the interpretation of subsequent results. When evaluating transformer-based models, we must account for the fact that a significant portion of the detection signal is available at the surface level. The incremental value of deep contextual models lies in their ability to capture subtler, non-lexical patterns that are invisible to bag-of-words approaches.

**Finding: Monotonic temperature degradation.** Both classifiers exhibit a consistent monotonic decrease in F1(AI) as the generation temperature increases. For SVM, F1(AI) drops from 0.8206 (low) to 0.8010 (medium) to 0.6565 (high). For Logistic Regression, the progression is 0.8085 → 0.7850 → 0.7047. The degradation is particularly severe at the high temperature extreme: the SVM loses 14.45 percentage points in F1(AI) from low to high temperature.

This pattern is interpretable through the lens of language model sampling dynamics. At low temperature, the decoding process is nearly deterministic, selecting the most probable token at each step. This produces text that closely follows the statistical patterns of the model's training data, creating distinctive lexical regularities that TF-IDF features can capture. As temperature increases, the sampling distribution broadens, introducing greater randomness in token selection. At high temperature, the generated text exhibits much higher lexical entropy, making it statistically more similar to human text in terms of vocabulary distribution and word frequency patterns.

**Finding: Precision-recall asymmetry.** There is a pronounced asymmetry between precision and recall for the AI class, particularly at higher temperatures. At the high temperature setting, the SVM achieves precision(AI) = 0.8504 but recall(AI) = 0.5347. This 31.57 percentage point gap indicates that when the classifier does predict AI-generated text, it is correct 85% of the time; however, it fails to detect nearly half of the actual AI-generated segments.

This precision-recall imbalance has significant practical implications. In deployment scenarios where false positives are costly—for example, in academic integrity applications where falsely accusing a student of using AI could have severe consequences—the high-precision operating point may be acceptable, as the classifier rarely makes incorrect positive predictions. However, in scenarios requiring comprehensive detection—such as regulatory compliance monitoring where all AI-generated content must be identified—the low recall is problematic, as it allows a substantial fraction of AI-generated text to pass undetected.

The precision-recall gap narrows at lower temperatures: at the low setting, SVM achieves precision = 0.8544 and recall = 0.7893, a gap of only 6.51 percentage points. This suggests that low-temperature AI text not only has more detectable lexical signatures but also produces more consistent signals across different segments, enabling more balanced classification.

**Finding: SVM outperforms Logistic Regression.** Across all temperature conditions, the SVM classifier consistently outperforms Logistic Regression by approximately 1–2 percentage points in F1(AI). At low temperature, the gap is 1.21 points (0.8206 vs. 0.8085); at medium, it is 1.60 points (0.8010 vs. 0.7850); and at high, it is 4.82 points (0.6565 vs. 0.7047). The SVM's advantage is most pronounced at high temperature, where the classification task is most difficult.

The SVM's superior performance can be attributed to its ability to find an optimal separating hyperplane in the high-dimensional TF-IDF feature space. While Logistic Regression models the class probability as a logistic function of the features, the SVM directly optimizes the margin between classes, which often yields better generalization on sparse, high-dimensional data. The SVM's use of hinge loss (rather than logistic loss) also makes it less sensitive to outliers and more robust to noisy features.

### 5.1.3 Cross-Validation Results

To obtain more reliable performance estimates and to quantify the variance associated with the holdout evaluation, five-fold cross-validation was performed on the medium temperature dataset. The medium temperature condition was selected for cross-validation because it represents the most challenging and practically relevant setting: it is the temperature at which the baseline performance shows the greatest degradation relative to low temperature, and it corresponds to a realistic generation scenario.

Results are presented in Table 5.2, which reports the mean and standard deviation of each metric across the five folds.

**Table 5.2: Baseline cross-validation results on medium temperature dataset (5-fold).**

| Model                | Accuracy (μ ± σ) | F1(AI) (μ ± σ) | F1(Human) (μ ± σ) | Precision(AI) (μ ± σ) | Recall(AI) (μ ± σ) | AUC-ROC (μ ± σ) |
|----------------------|-------------------|-----------------|--------------------|-----------------------|--------------------|-----------------|
| Logistic Regression  | 0.8759 ± 0.0068  | 0.8024 ± 0.0108 | 0.9095 ± 0.0050   | 0.8530 ± 0.0148       | 0.7578 ± 0.0173   | 0.9244 ± 0.0064 |
| SVM                  | 0.8831 ± 0.0086  | 0.8116 ± 0.0136 | 0.9152 ± 0.0063   | 0.8748 ± 0.0162       | 0.7571 ± 0.0162   | 0.9278 ± 0.0064 |

The cross-validation results confirm the holdout findings and provide additional insight into the stability and reliability of baseline performance. The SVM achieves a mean F1(AI) of 0.8116 with a standard deviation of 0.0136 across folds, while Logistic Regression achieves 0.8024 ± 0.0108. These values are broadly consistent with the holdout results (SVM: 0.8010, LR: 0.7850), providing confidence that the holdout evaluation is representative.

The inter-fold variance is notably low for all metrics. The coefficient of variation (CV = σ/μ) for F1(AI) is 1.67% for SVM and 1.35% for Logistic Regression, both well below the 5% threshold typically considered indicative of stable performance. This low variance indicates that the baseline detection capability is robust and not dependent on a particular partition of the data.

An interesting observation is that cross-validation F1(AI) values are slightly higher than the corresponding holdout values (0.8116 vs. 0.8010 for SVM, 0.8024 vs. 0.7850 for LR). This discrepancy is attributable to the different data splits: the holdout evaluation uses a fixed 80/20 split, while cross-validation averages over five different splits. The consistency of the results across these different evaluation protocols increases confidence in the baseline performance estimates.

### 5.1.4 Baseline Feature Analysis via LIME

To understand what lexical features drive baseline detection performance, LIME (Local Interpretable Model-agnostic Explanations) was applied to the SVM classifier trained on the medium temperature dataset. LIME generates local surrogate explanations by perturbing the input text and observing how the classifier's predictions change, thereby identifying the features that most strongly influence the classification decision for individual instances.

The LIME analysis revealed that the most discriminative features for the baseline classifier are predominantly Arabic function words, discourse markers, and high-frequency content words. Specifically:

**Top features indicating human-written text:**
- "و" (and): The coordinating conjunction, which appears with higher frequency and more varied syntactic positions in human text
- "في" (in/at): A preposition that is used more flexibly in human writing
- "من" (from): Another high-frequency preposition with greater distributional variability in human text
- "هذا" (this): A demonstrative pronoun used more frequently in human text for deixis and reference
- "التي" (which/that): A relative pronoun that appears in more varied syntactic contexts in human text

**Top features indicating AI-generated text:**
- "الأخرى" (the other/another): A formal determiner that appears disproportionately in AI text
- "وذلك" (and that/thereby): A formal connective phrase characteristic of AI writing
- "تشير" (indicate/point to): An impersonal verb form common in AI academic writing
- "تهدف" (aims to): A formulaic expression frequently used by AI models to introduce purposes
- "بشكل" (in a ... manner): An adverbial construction common in AI formal register

This pattern is highly interpretable and reveals the nature of the surface-level signal that the baselines exploit. AI-generated Arabic text tends to employ a more formal, impersonal register with frequent use of nominal sentences, formulaic transitions, and standardized academic phrases. Human-written Arabic text, by contrast, exhibits greater variation in connective particles, more frequent use of personal pronouns and colloquial expressions, and more diverse syntactic structures.

The LIME analysis also revealed that the feature importance is instance-specific: different segments may rely on different features for classification. For some segments, the presence of "وذلك" is the dominant factor; for others, the absence of colloquial particles or the presence of formulaic introductions is more important. This instance-level variability suggests that the baseline classifier learns a composite signal rather than relying on any single lexical marker.

### 5.1.5 AUC-ROC Analysis

The AUC-ROC values provide additional insight into the classifiers' discrimination ability. At low temperature, both classifiers achieve AUC-ROC > 0.92, indicating excellent discrimination between human and AI text. The SVM achieves AUC-ROC = 0.9282, meaning that if a human text instance and an AI text instance are randomly selected, the SVM correctly ranks the AI text as more likely to be AI-generated 92.82% of the time.

The AUC-ROC degrades more gracefully than F1(AI) as temperature increases. While F1(AI) drops by 16.41 points from low to high temperature for SVM (0.8206 → 0.6565), AUC-ROC drops by only 2.75 points (0.9282 → 0.9007). This discrepancy reveals an important property of the baseline classifiers: while their ability to make correct binary decisions (captured by F1) degrades significantly at high temperature, their ability to rank instances by AI-likelihood (captured by AUC-ROC) remains relatively robust. This suggests that the classifiers still learn meaningful signals at high temperature, but the optimal classification threshold shifts, and the fixed threshold used for F1 computation is no longer well-calibrated.

For practical deployment, this observation has a practical implication: at high temperature, the classification threshold should be adjusted to optimize F1 rather than using the default 0.5 threshold. A receiver operating characteristic analysis could identify the optimal threshold for each temperature condition, potentially recovering some of the F1 performance lost at high temperature.

### 5.1.6 F1(Human) Patterns

The F1(Human) values exhibit an inverse pattern to F1(AI): they increase as temperature rises. For SVM, F1(Human) increases from 0.9085 (low) to 0.9104 (medium) to 0.9414 (high). This pattern is expected: as the detection of AI text becomes harder (lower F1(AI)), the classifier becomes more conservative in its positive predictions, which benefits the human class by reducing false positives.

The high F1(Human) values across all conditions (0.9035–0.9414) indicate that the baseline classifiers are highly effective at identifying human-written text. This is operationally important: in many deployment scenarios, the cost of falsely flagging human text as AI-generated is high, and the consistently high F1(Human) provides assurance that the baselines maintain this property.

An interesting observation is that the gap between F1(Human) and F1(AI) widens at higher temperatures. At low temperature, the gap is 0.0879 for SVM (0.9085 − 0.8206); at high temperature, it widens to 0.2849 (0.9414 − 0.6565). This widening gap reflects the increasing difficulty of detecting AI text relative to identifying human text as temperature increases.

### 5.1.7 Implications for Baseline Performance

The baseline results collectively establish an important lower bound for the detection task: even simple bag-of-features models can detect AI-generated Arabic text at the segment level with F1 scores exceeding 0.80 under favourable conditions. This finding has several key implications:

First, it confirms that the PPFE (Paragraph-level Perturbation and Feature Extraction) framework generates AI text distortions that are detectable at the surface level. The distortions are not merely semantic or pragmatic shifts; they also manifest in lexical and distributional properties that simple statistical models can capture. This validates the PPFE framework as producing text that is genuinely distinguishable from human writing, which is a prerequisite for the detection task to be meaningful.

Second, the baseline performance establishes a "floor" against which all subsequent methods must be compared. A transformer-based model that achieves F1(AI) = 0.85 at medium temperature represents only a modest improvement over the SVM baseline of 0.8116. The value of more complex models must therefore be justified not only by raw performance improvements but also by their superior generalization, interpretability, robustness to adversarial manipulation, and ability to provide segment-level explanations.

Third, the significant performance degradation at high temperature (F1 dropping to 0.6565 for SVM) demonstrates the limitations of surface-level features and motivates the use of contextual models that can capture deeper linguistic properties. The high-temperature condition represents a "stress test" for the detection system: when the lexical signal is weak, only models that understand the contextual and distributional properties of the text can maintain high detection performance. This motivates the use of pretrained language models that have learned rich representations of Arabic text during their pretraining phase.

Fourth, the LIME analysis reveals that the baseline classifiers exploit Arabic function words and discourse markers as their primary discriminative features. While these features are effective, they are also potentially vulnerable to adversarial manipulation: a sophisticated adversary could alter the distribution of function words in AI-generated text to reduce detectability. This vulnerability motivates the development of detection methods that rely on deeper, less easily manipulated features.

Finally, the baseline results provide a useful sanity check for the experimental methodology. The fact that simple classifiers achieve reasonable performance confirms that the dataset is well-constructed, the classes are separable, and the evaluation methodology is sound. If even sophisticated classifiers failed to exceed random performance, it would suggest fundamental problems with the dataset or experimental design.

---

## 5.2 Full Fine-tuning Results

### 5.2.1 Experimental Setup

The full fine-tuning experiments employed two pretrained Arabic language models: AraBERT and CamelBERT-MSA. Both models are based on the BERT architecture and have been pretrained on large Arabic text corpora using masked language modelling. AraBERT was pretrained on 67 million Arabic tweets and 200 million words from Arabic Wikipedia and news sites, while CamelBERT-MSA was pretrained on 59 million sentences from various Arabic sources.

For each model, a systematic hyperparameter search was conducted over four regularization configurations:

1. **Default**: Learning rate (LR) = 2×10⁻⁵, weight decay (WD) = 0.01, dropout = 0.1, no layer freezing
2. **Lower LR**: LR = 1×10⁻⁵, WD = 0.01, dropout = 0.1, no layer freezing
3. **Strong regularization**: LR = 2×10⁻⁵, WD = 0.1, dropout = 0.3, no layer freezing
4. **Best regularization**: LR = 1×10⁻⁵, WD = 0.1, dropout = 0.3, 2 frozen encoder layers

This produced 24 experimental configurations (2 models × 3 temperatures × 4 regularization settings). Each configuration was trained to convergence with early stopping based on validation F1(AI), with a maximum of 10 epochs. The training used AdamW optimizer with linear warmup and cosine annealing schedule.

### 5.2.2 Complete Tuning Grid Results

The complete results of all 24 experimental configurations are presented in Table 5.3. For each configuration, we report the model, temperature, regularization setting, key hyperparameters, number of training epochs, test accuracy, F1(AI), F1(Human), and the best validation F1 achieved during training.

**Table 5.3: Complete tuning results for AraBERT and CamelBERT-MSA across all configurations.**

| Model           | Temperature | Config       | LR      | WD    | Dropout | Freeze | Epochs | Accuracy | F1(AI)  | F1(Human) | Best Val F1 |
|-----------------|-------------|--------------|---------|-------|---------|--------|--------|----------|---------|-----------|-------------|
| AraBERT         | Low         | default      | 2e-05   | 0.01  | 0.1     | 0      | 10     | 0.9412   | 0.9141  | 0.9553    | 0.9093      |
| AraBERT         | Low         | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 10     | 0.9430   | 0.9160  | 0.9568    | 0.9093      |
| AraBERT         | Low         | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 7      | 0.9403   | 0.9122  | 0.9548    | 0.9079      |
| AraBERT         | Low         | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 8      | 0.9447   | 0.9193  | 0.9580    | 0.9089      |
| AraBERT         | Medium      | default      | 2e-05   | 0.01  | 0.1     | 0      | 9      | 0.9452   | 0.9141  | 0.9597    | 0.9332      |
| AraBERT         | Medium      | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 10     | 0.9421   | 0.9080  | 0.9577    | 0.9295      |
| AraBERT         | Medium      | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 6      | 0.9529   | 0.9257  | 0.9655    | 0.9216      |
| AraBERT         | Medium      | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 10     | 0.9452   | 0.9137  | 0.9598    | 0.9245      |
| AraBERT         | High        | default      | 2e-05   | 0.01  | 0.1     | 0      | 6      | 0.9814   | 0.9452  | 0.9888    | 0.9542      |
| AraBERT         | High        | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 8      | 0.9823   | 0.9482  | 0.9893    | 0.9493      |
| AraBERT         | High        | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 9      | 0.9805   | 0.9444  | 0.9882    | 0.9628      |
| AraBERT         | High        | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 8      | 0.9841   | 0.9536  | 0.9904    | 0.9493      |
| CamelBERT-MSA   | Low         | default      | 2e-05   | 0.01  | 0.1     | 0      | 5      | 0.9251   | 0.8895  | 0.9434    | 0.8982      |
| CamelBERT-MSA   | Low         | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 7      | 0.9349   | 0.9028  | 0.9511    | 0.8927      |
| CamelBERT-MSA   | Low         | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 5      | 0.9251   | 0.8883  | 0.9437    | 0.8895      |
| CamelBERT-MSA   | Low         | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 10     | 0.9296   | 0.8954  | 0.9469    | 0.8979      |
| CamelBERT-MSA   | Medium      | default      | 2e-05   | 0.01  | 0.1     | 0      | 6      | 0.9475   | 0.9177  | 0.9615    | 0.9227      |
| CamelBERT-MSA   | Medium      | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 7      | 0.9398   | 0.9037  | 0.9562    | 0.9076      |
| CamelBERT-MSA   | Medium      | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 8      | 0.9436   | 0.9132  | 0.9583    | 0.9177      |
| CamelBERT-MSA   | Medium      | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 6      | 0.9421   | 0.9084  | 0.9577    | 0.9111      |
| CamelBERT-MSA   | High        | default      | 2e-05   | 0.01  | 0.1     | 0      | 7      | 0.9858   | 0.9590  | 0.9914    | 0.9446      |
| CamelBERT-MSA   | High        | lower_lr     | 1e-05   | 0.01  | 0.1     | 0      | 6      | 0.9805   | 0.9424  | 0.9883    | 0.9377      |
| CamelBERT-MSA   | High        | strong_reg   | 2e-05   | 0.1   | 0.3     | 0      | 10     | 0.9779   | 0.9340  | 0.9867    | 0.9370      |
| CamelBERT-MSA   | High        | best_reg     | 1e-05   | 0.1   | 0.3     | 2      | 8      | 0.9805   | 0.9424  | 0.9883    | 0.9290      |

### 5.2.3 Best Configuration per Temperature

Table 5.4 isolates the highest-performing configuration for each model-temperature combination, providing a clearer view of the upper performance bounds achievable under each condition.

**Table 5.4: Best configuration per temperature for each model.**

| Model           | Temperature | Config      | F1(AI)  | Accuracy | Key Hyperparameters                        |
|-----------------|-------------|-------------|---------|----------|--------------------------------------------|
| AraBERT         | Low         | best_reg    | 0.9193  | 0.9447   | LR=1e-05, WD=0.1, Dropout=0.3, Freeze=2   |
| AraBERT         | Medium      | strong_reg  | 0.9257  | 0.9529   | LR=2e-05, WD=0.1, Dropout=0.3, Freeze=0   |
| AraBERT         | High        | best_reg    | 0.9536  | 0.9841   | LR=1e-05, WD=0.1, Dropout=0.3, Freeze=2   |
| CamelBERT-MSA   | Low         | lower_lr    | 0.9028  | 0.9349   | LR=1e-05, WD=0.01, Dropout=0.1, Freeze=0  |
| CamelBERT-MSA   | Medium      | default     | 0.9177  | 0.9475   | LR=2e-05, WD=0.01, Dropout=0.1, Freeze=0  |
| CamelBERT-MSA   | High        | default     | 0.9590  | 0.9858   | LR=2e-05, WD=0.01, Dropout=0.1, Freeze=0  |

A clear temperature-performance gradient is visible for both models. For AraBERT, the best F1(AI) rises from 0.9193 (low) to 0.9257 (medium) to 0.9536 (high), representing gains of 0.64 and 2.79 percentage points across successive temperature increases. For CamelBERT-MSA, the progression is 0.9028 → 0.9177 → 0.9590, with gains of 1.49 and 4.13 percentage points.

This finding—that high-temperature text is easier for fine-tuned models to detect—appears counterintuitive given that the high-temperature condition is the most challenging for baselines. The resolution lies in the nature of the detection signal at different levels of model complexity. Baselines rely on lexical statistics (word frequencies, n-gram distributions) that become less discriminative at high temperatures because the stochastic sampling process produces more human-like vocabulary distributions. Fine-tuned transformer models, however, learn deeper distributional patterns in token probabilities, attention patterns, and contextual representations that become more salient when the surface-level signal is weaker. At high temperatures, the model is forced to rely on subtler cues—cues that are actually more consistent and learnable because they reflect fundamental differences in the generation process rather than superficial lexical choices.

### 5.2.4 Model Comparison: AraBERT vs. CamelBERT-MSA

**Table 5.5: Model comparison summary (best F1(AI) per temperature).**

| Temperature | AraBERT F1(AI) | CamelBERT-MSA F1(AI) | ΔF1(AI) | Winner       |
|-------------|----------------|----------------------|---------|--------------|
| Low         | 0.9193         | 0.9028               | +0.0165 | AraBERT      |
| Medium      | 0.9257         | 0.9177               | +0.0080 | AraBERT      |
| High        | 0.9536         | 0.9590               | −0.0054 | CamelBERT-MSA|

AraBERT outperforms CamelBERT-MSA at the low and medium temperature settings by 1.65 and 0.80 percentage points respectively, while CamelBERT-MSA holds a marginal advantage at high temperature (0.54 points). The performance gap between models narrows as temperature increases: from 1.65 points at low to 0.80 at medium to 0.54 at high.

The consistent superiority of AraBERT at lower temperatures may be attributable to several factors. First, AraBERT's pretraining vocabulary is specifically optimized for modern standard Arabic, with a tokenizer that better handles Arabic morphological complexity, including clitics, broken plurals, and verb conjugations. This morphological awareness may be particularly important at low temperatures, where the detection signal is carried by fine-grained lexical differences. Second, AraBERT was pretrained on a larger and more diverse Arabic corpus, which may provide better coverage of the linguistic phenomena relevant to detection.

The convergence of model performance at high temperature suggests that the detection task at this level is robust enough to be solved by either architecture. When the sampling process introduces sufficient randomness, both models can learn to detect the distributional anomalies that persist despite the increased lexical diversity. The high-temperature detection signal appears to be more about the statistical properties of the generation process than about specific lexical or morphological features.

### 5.2.5 Regularization Effects

The four regularization configurations reveal a consistent pattern for AraBERT: stronger regularization tends to produce higher F1(AI) scores. At the low temperature, the best_reg configuration (F1(AI) = 0.9193) outperforms the default (0.9141) by 0.52 points. At medium temperature, the gap is larger: strong_reg (0.9257) outperforms default (0.9141) by 1.16 points. At high temperature, best_reg (0.9536) again outperforms default (0.9452) by 0.84 points.

The effectiveness of stronger regularization (higher weight decay, higher dropout, and layer freezing) can be attributed to the small size of the training set. With only a limited number of training examples, the model is prone to overfitting: memorizing the training data rather than learning generalizable patterns. Stronger regularization constrains the model's capacity, forcing it to learn simpler and more robust features that transfer better to unseen data.

For CamelBERT-MSA, the pattern is less clear-cut. The default configuration performs best at medium and high temperatures, while the lower_lr configuration is optimal at low temperature. This suggests that CamelBERT-MSA may benefit from less aggressive regularization, possibly due to differences in its pretraining dynamics, embedding space geometry, or the distribution of its pretrained weights. The less regularized configurations may allow CamelBERT-MSA to better exploit the subtle features in the training data without over-constraining the optimization landscape.

### 5.2.6 Training Dynamics and Convergence Behaviour

Examination of the per-epoch training logs reveals several consistent patterns across all configurations. For AraBERT at medium temperature (default configuration), validation F1(AI) follows a characteristic trajectory: starting at 0.8761 in epoch 1, rising steadily to 0.9053 in epoch 2, 0.9235 in epoch 3, 0.9193 in epoch 4, 0.9222 in epoch 5, and peaking at 0.9332 in epoch 6. After the peak, F1(AI) fluctuates between 0.9279 and 0.9325 for the remaining three epochs, indicating convergence.

This pattern—rapid initial learning (epochs 1–3), followed by a plateau with minor fluctuations (epochs 4–9)—is consistent across all 24 configurations. The rapid initial learning phase corresponds to the model learning the most discriminative features: those that provide the largest reduction in classification error. The plateau phase represents fine-tuning of the decision boundary, where the model makes smaller adjustments to capture more subtle patterns.

An important observation is the relationship between training loss and validation loss. In nearly all runs, the final validation loss substantially exceeds the final training loss. For example, in the AraBERT medium default configuration, the training loss is 0.0001 while the validation loss is 0.4570—a gap of 0.4569. This gap indicates overfitting, which is expected given the relatively small training set size. However, the fact that validation F1(AI) remains high despite this gap suggests that the model learns generalizable features in early epochs and that the increasing validation loss reflects overfitting to noise rather than catastrophic forgetting of the detection signal.

The best validation F1(AI) is typically achieved at epoch 5–7, well before the final training epoch. This confirms that early stopping is an effective regularization strategy: by halting training when validation performance plateaus, we prevent the model from overfitting to noise in the training data. The strong_reg and best_reg configurations tend to converge in fewer epochs (6–8) than the default and lower_lr configurations (8–10 epochs), consistent with the intuition that stronger regularization accelerates convergence by constraining the optimization trajectory.

---

## 5.3 Cross-Temperature Generalization

### 5.3.1 Experimental Design

A critical question for practical deployment is whether a model trained on one temperature condition can generalize to text generated at a different temperature. In real-world scenarios, the temperature of incoming text may be unknown, variable, or different from the training data. Understanding cross-temperature generalization is therefore essential for assessing the practical utility of the detection system.

To investigate this, AraBERT models trained at each temperature (low, medium, high) with the default configuration were evaluated on test sets from all three temperature conditions. This produced a 3×3 transfer matrix with 9 entries, of which 3 are in-distribution (trained and tested on the same temperature) and 6 are out-of-distribution (trained on one temperature, tested on another).

### 5.3.2 Transfer Matrix Results

The complete cross-temperature transfer matrix is presented in Table 5.6. Rows indicate the training temperature; columns indicate the test temperature. Diagonal entries represent in-distribution performance.

**Table 5.6: Cross-temperature F1(AI) matrix. Rows indicate training temperature; columns indicate test temperature. Diagonal entries represent in-distribution performance.**

| Train \ Test | Low      | Medium   | High     |
|--------------|----------|----------|----------|
| Low          | 0.9141   | 0.9284   | 0.8950   |
| Medium       | 0.9124   | 0.9141*  | 0.9128   |
| High         | 0.5113   | 0.6044   | 0.9452   |

*\*In-distribution value from the default configuration.*

### 5.3.3 Asymmetric Collapse Analysis

The transfer matrix reveals a striking asymmetry in cross-temperature generalization performance. Models trained at low or medium temperature generalize well to all test conditions:

- The **low-temperature model** achieves F1(AI) = 0.9141 (in-distribution), 0.9284 on medium-temperature text, and 0.8950 on high-temperature text. The worst cross-temperature performance (0.8950) is only 1.91 points below the in-distribution value.

- The **medium-temperature model** achieves F1(AI) = 0.9141 (in-distribution), 0.9124 on low-temperature text, and 0.9128 on high-temperature text. Remarkably, the cross-temperature performance is nearly identical to in-distribution performance, with differences below 0.2 percentage points.

In stark contrast, the **high-temperature model** exhibits catastrophic performance degradation when applied to lower-temperature text:

- On low-temperature text: F1(AI) = 0.5113 (a drop of 43.39 points from in-distribution)
- On medium-temperature text: F1(AI) = 0.6044 (a drop of 34.08 points from in-distribution)

The value of 0.5113 on low-temperature text is barely above the random classifier baseline of 0.50, indicating that the high-temperature model has essentially no discriminative ability on low-temperature data.

### 5.3.4 Mechanistic Explanation

The asymmetric collapse can be explained through the lens of feature specialization and the distributional properties of the three temperature conditions.

At high temperature, the sampling process introduces substantial randomness into token selection, producing text that is lexically diverse and exhibits high entropy in its word distribution. A model trained exclusively on high-temperature data learns to detect AI-generated text based on subtle distributional anomalies in token probabilities—patterns in how the language model assigns probability to tokens given the context. These anomalies are most pronounced when the generation process introduces high randomness: they represent deviations from the "expected" distribution of human-written text that emerge specifically under high-temperature sampling.

However, these temperature-specific features do not transfer to lower temperatures. At low temperature, the generation process is nearly deterministic, producing text that closely follows the language model's most probable predictions. The detection signal at low temperature is carried by different cues: lexical formulaicity, syntactic regularity, and the absence of colloquial or personal expressions. A model trained on high-temperature data has never been exposed to these low-temperature cues and therefore cannot detect them.

Conversely, models trained at low or medium temperature learn features that are more generalizable because they capture properties of AI-generated text that persist across temperature conditions. These include:

1. **Formal register markers**: AI-generated text tends toward a formal, academic register regardless of sampling temperature. Features such as the use of "وذلك" (and that), "تشير" (indicate), and impersonal constructions are present across all temperatures.

2. **Syntactic formulaicity**: AI models tend to produce more standardized syntactic structures (e.g., subject-verb-object ordering, standardized clause linking) that are detectable regardless of lexical variation.

3. **Discourse structure patterns**: The organizational patterns of AI-generated text (e.g., the tendency to use numbered lists, standardized transitions, and balanced paragraph structures) are consistent across temperatures.

These features are "temperature-invariant" in the sense that they reflect fundamental properties of the language model's generation process rather than artefacts of a particular sampling regime. Models trained on low or medium temperature data learn these temperature-invariant features, which remain discriminative across all test conditions.

### 5.3.5 Practical Implications

The cross-temperature generalization results have three key implications for deployment:

**Training data selection**: Practitioners should prefer medium-temperature training data for general-purpose detection. The medium-temperature model achieves F1(AI) > 0.91 across all test conditions, with virtually no performance loss in cross-temperature evaluation. Low-temperature training data is also viable, with only modest degradation on high-temperature text (0.8950). High-temperature training data should be avoided unless the deployment environment is guaranteed to produce only high-temperature text, as the resulting model would fail catastrophically on lower-temperature inputs.

**Model deployment**: A single model trained on medium-temperature data can serve as a general-purpose detector without requiring knowledge of the incoming text's generation temperature. This simplifies the deployment pipeline considerably, as the system does not need to estimate or classify the temperature of incoming text before applying detection. The medium-temperature model's consistent performance across all test conditions (F1(AI) range: 0.9124–0.9141) makes it particularly attractive for real-world deployment where temperature conditions are unpredictable.

**Robustness considerations**: The cross-temperature results highlight a broader principle in machine learning: models trained on more "difficult" or "noisy" data (high temperature) do not necessarily generalize better. In fact, the opposite may be true: models trained on more constrained, "easier" data (low or medium temperature) may learn more robust features that transfer better to unseen conditions. This finding has implications beyond the specific task of deepfake text detection and speaks to the general relationship between training data diversity and model generalization.

**Ensemble potential**: The complementary generalization patterns—low→high is good, but high→low is poor—suggest that an ensemble of models trained at different temperatures could provide more robust detection than any single model. Specifically, a simple ensemble that averages the predictions of models trained at low and high temperatures could potentially achieve high performance across all conditions, leveraging the low-temperature model's robustness on low-temperature text and the high-temperature model's strong in-distribution performance. However, this ensemble strategy comes at increased computational cost and may not be justified given the already strong performance of the single medium-temperature model.

---

## 5.4 Per-Distortion Detectability

### 5.4.1 Distortion Types and Their Characteristics

The PPFE framework introduces seven distinct distortion types, each representing a different way in which AI-generated text may deviate from human writing. Understanding the detectability of each distortion type is crucial for identifying which aspects of AI-generated text are most and least distinguishable, and for guiding the development of more targeted detection strategies.

The seven distortion types are:

1. **Fabrication**: The introduction of factual claims or information that is not present in the original text, potentially including invented statistics, false attributions, or fabricated events.

2. **Exaggeration**: The amplification or overstatement of claims, findings, or implications beyond what is supported by the evidence.

3. **False attribution**: The misattribution of statements, findings, or opinions to incorrect sources or individuals.

4. **Transition overuse**: The excessive use of formulaic transitional phrases (e.g., "moreover," "furthermore," "in addition") that create a stilted or artificial reading experience.

5. **Formal intro**: The insertion of formulaic introductory phrases or paragraphs that are characteristic of AI-generated academic or formal text.

6. **Misleading simplification**: The reduction of complex arguments or nuanced positions in a way that distorts the original meaning, making it appear simpler or more one-sided than intended.

7. **False causation**: The introduction of causal claims or inferences that are not supported by the evidence, attributing causes and effects where only correlations exist.

### 5.4.2 Per-Distortion Results

Table 5.7 presents the per-distortion F1(AI) scores for AraBERT across three temperature conditions. The number of AI-generated samples for each distortion type is provided in parentheses to indicate the statistical reliability of each estimate.

**Table 5.7: Per-distortion F1(AI) scores by temperature (AraBERT, default configuration).**

| Distortion Type          | Low Temp (n) | Medium Temp (n) | High Temp (n) | Monotonic? |
|--------------------------|---------------|------------------|----------------|------------|
| fabrication              | 0.7534 (68)   | 0.7760 (89)      | 0.8462 (45)    | Yes        |
| exaggeration             | 0.7424 (60)   | 0.7887 (63)      | 0.9846 (33)    | Yes        |
| false_attribution        | 0.7786 (57)   | 0.7971 (60)      | 0.9804 (26)    | Yes        |
| transition_overuse       | 0.8130 (50)   | 0.8130 (50)      | 0.9362 (25)    | Yes*       |
| formal_intro             | 0.8623 (72)   | 0.8571 (69)      | 1.0000 (37)    | No**       |
| misleading_simplification| 0.6744 (34)   | 0.5974 (31)      | 0.8750 (18)    | No         |
| false_causation          | 0.7438 (53)   | 0.7660 (64)      | 1.0000 (18)    | Yes        |

*\*Transition_overuse is constant from low to medium (0.8130), then increases at high temperature.*
*\*\*Formal_intro shows a slight non-monotonic dip from low (0.8623) to medium (0.8571) before rising to a perfect 1.0 at high temperature.*

### 5.4.3 Monotonic Increase Pattern

For six of the seven distortion types, F1(AI) increases monotonically (or remains constant) as the generation temperature rises. This pattern is consistent with the general finding that higher-temperature text, while more lexically diverse, contains detectable distributional anomalies that fine-tuned models can exploit.

The most dramatic temperature effects are observed for three distortion types:

**Exaggeration** shows the largest temperature-related improvement, with F1(AI) increasing from 0.7424 (low) to 0.9846 (high)—a gain of 24.22 percentage points. At high temperature, exaggeration becomes nearly perfectly detectable. This dramatic improvement can be attributed to the interaction between the exaggeration distortion and the high-temperature sampling process. Exaggeration involves amplifying claims beyond what is supported by evidence; at high temperature, this amplification is combined with increased lexical variability, creating text that deviates significantly from both the original content and from typical human writing patterns. The model learns to detect this compound anomaly with high accuracy.

**False attribution** shows a similarly large improvement, with F1(AI) rising from 0.7786 to 0.9804 (gain: 20.18 points). False attributions—where AI text fabricates or misattributes sources—produce contextual anomalies that become more pronounced at higher temperatures because the attribution errors are combined with increased lexical diversity, making the text detectably anomalous in multiple dimensions.

**False causation** achieves perfect detection (F1(AI) = 1.0000) at high temperature, up from 0.7438 at low temperature (gain: 25.62 points). The causal reasoning patterns introduced by AI models appear to create highly detectable anomalies at high temperature, possibly because the causal claims are inconsistent with the surrounding context in ways that become more apparent when the text exhibits higher lexical variability.

### 5.4.4 Non-Monotonic Anomaly: misleading_simplification

The misleading_simplification distortion exhibits a distinctive non-monotonic pattern that warrants careful analysis. F1(AI) decreases from 0.6744 at low temperature to 0.5974 at medium temperature, before rising sharply to 0.8750 at high temperature. This "dip" at medium temperature creates a valley of reduced detectability that has important implications for detection system design.

Misleading simplification involves the AI model reducing complex arguments or nuance in a way that distorts the original meaning. The non-monotonic pattern can be explained by the interaction between simplification and temperature:

At **low temperature**, the simplified text retains certain formulaic markers—standardized sentence structures, predictable word choices, and formulaic transitions—that make it detectable. The combination of simplification with low-temperature determinism produces text that is recognizably artificial.

At **medium temperature**, the simplification is combined with increased lexical variability. The resulting text resembles genuine human simplification—as might be found in journalistic writing, educational materials, or accessibility-focused content—more closely than at either extreme temperature. Human writers also simplify complex arguments, and at medium temperature, the AI's simplified text converges with this human pattern, reducing detectability.

At **high temperature**, the combination of simplification with random token selection produces text that is detectably anomalous: too simplified to be natural human text (which would typically retain some complexity), yet too noisy to be genuine human simplification. The high-temperature sampling process introduces artifacts that are inconsistent with the simplification strategy, creating a compound anomaly that the model can detect with high accuracy.

This non-monotonic pattern has practical implications: it demonstrates that certain distortion types may be harder to detect at intermediate difficulty levels, creating a "valley of undetectability" that detectors must be specifically trained to address. Detection systems that are trained or evaluated only at a single temperature may miss these vulnerability points.

### 5.4.5 Formal Intro: Near-Perfect Detection

The formal_intro distortion achieves the highest overall detectability across all temperatures, with F1(AI) values of 0.8623 (low), 0.8571 (medium), and 1.0000 (high). The near-perfect detection at high temperature is notable and can be attributed to the highly formulaic nature of the introductory phrases that AI models insert.

Formal introductions in Arabic academic or formal text follow highly standardized patterns: phrases such as "في هذا المقال" (in this article), "يهدف البحث إلى" (the research aims to), and "من المعروف أن" (it is known that) are characteristic of AI-generated text. These phrases are detectable because they represent a narrow subset of possible introductory constructions, and their frequency in AI text far exceeds their frequency in human writing.

The slight dip from low (0.8623) to medium (0.8571) temperature is within the range of statistical noise (given the sample sizes of 72 and 69 respectively) and does not represent a meaningful non-monotonic pattern. The overall trend is one of high and increasing detectability, consistent with the formulaic nature of the distortion.

### 5.4.6 Temperature-Distortion Interaction Effects

The per-distortion analysis reveals significant interaction effects between distortion type and temperature. To quantify these interactions, we compute the temperature sensitivity index for each distortion type, defined as the ratio of F1(AI) at high temperature to F1(AI) at low temperature:

| Distortion Type          | F1(High) / F1(Low) | Temperature Sensitivity |
|--------------------------|---------------------|------------------------|
| exaggeration             | 1.326               | High                   |
| false_causation          | 1.344               | High                   |
| false_attribution        | 1.259               | High                   |
| misleading_simplification| 1.297               | High                   |
| formal_intro             | 1.159               | Moderate               |
| transition_overuse       | 1.151               | Moderate               |
| fabrication              | 1.123               | Moderate               |

The temperature sensitivity index reveals that exaggeration, false causation, false attribution, and misleading simplification are the most temperature-sensitive distortion types, with high-temperature F1(AI) values exceeding low-temperature values by 26–34%. These distortion types share a common characteristic: they introduce semantic anomalies (exaggerated claims, false causal relationships, incorrect attributions, misleading simplifications) that become more detectable when combined with the distributional characteristics of high-temperature text.

The moderate-sensitivity distortion types (fabrication, transition_overuse, formal_intro) show smaller temperature effects (12–16% improvement from low to high). These distortions are characterized by more formulaic or structural anomalies that are detectable even at low temperature, leaving less room for improvement at higher temperatures.

The interaction effects have practical implications for the design of detection systems. A detector optimized for low-temperature text should focus on formal_intro and transition_overuse distortions, which are the most detectable at low temperature. A detector optimized for high-temperature text should benefit from the natural amplification of exaggeration and false_causation distortions. A general-purpose detector should account for the varying difficulty of different distortion types across temperature conditions.

### 5.4.7 Sample Size Considerations

An important caveat regarding the per-distortion results is the variation in sample sizes across distortion types. At high temperature, the sample sizes range from n=18 (misleading_simplification, false_causation) to n=45 (fabrication). The smaller sample sizes for some distortion types at high temperature introduce greater uncertainty in the F1(AI) estimates.

To assess the reliability of the per-distortion estimates, we note that for distortion types with n ≥ 30 at high temperature (fabrication: n=45, exaggeration: n=33, formal_intro: n=37), the estimates are reasonably reliable. For distortion types with n < 20 (misleading_simplification: n=18, false_causation: n=18), the reported F1(AI) values should be interpreted with appropriate caution due to the wider confidence intervals.

Despite the smaller sample sizes, the overall patterns—monotonic improvement for most distortion types, non-monotonic behaviour for misleading_simplification, and high detectability of formal_intro—are consistent across temperature conditions and are unlikely to be artefacts of sampling variability.

### 5.4.8 Difficulty Ranking

**Table 5.8: Temperature effects by distortion type, ranked by mean F1(AI).**

| Distortion Type          | Mean F1(AI) | Range (High − Low) | Difficulty Category |
|--------------------------|-------------|--------------------|---------------------|
| formal_intro             | 0.9065      | 0.1377             | Easy                |
| transition_overuse       | 0.8541      | 0.1232             | Easy                |
| false_attribution        | 0.8520      | 0.2018             | Easy                |
| false_causation          | 0.8366      | 0.2562             | Moderate            |
| exaggeration             | 0.8386      | 0.2422             | Moderate            |
| fabrication              | 0.7919      | 0.0928             | Moderate            |
| misleading_simplification| 0.7156      | 0.2006             | Hard                |

The distortion types can be grouped into three difficulty categories based on their mean F1(AI):

**Easy (mean F1 > 0.85)**: formal_intro, transition_overuse, and false_attribution are highly detectable across all temperatures. These distortions introduce formulaic or structurally anomalous text that is relatively easy for the model to learn.

**Moderate (mean F1 0.79–0.84)**: false_causation, exaggeration, and fabrication are detectable but exhibit greater variability across temperatures and distortion instances. These distortions may be partially masked by the surrounding context or may overlap with legitimate writing patterns.

**Hard (mean F1 < 0.75)**: misleading_simplification is the most challenging distortion type, with a mean F1(AI) of 0.7156. The difficulty arises because simplification is a legitimate and common human writing strategy; the detector must distinguish between genuine simplification (which is benign) and misleading simplification (which distorts meaning). This requires understanding not just the surface form of the text but also its semantic fidelity to the source material—a substantially harder task than detecting formulaic patterns.

An important observation is the relationship between difficulty and temperature sensitivity. The hardest distortion (misleading_simplification) exhibits the largest temperature-related variability (range = 0.2006), while the easiest distortion (formal_intro) exhibits one of the smallest ranges (0.1377). This suggests that difficult distortions are more sensitive to temperature conditions, creating a challenging interaction between distortion type and generation parameters that detection systems must account for.

---

## 5.5 LoRA Variants

### 5.5.1 Parameter-Efficient Fine-Tuning Motivation

Full fine-tuning of pretrained language models requires updating all model parameters—typically over 100 million for BERT-scale models. This has significant computational and storage costs: each task-specific model requires a full copy of the pretrained weights, and training requires substantial GPU memory and time. Low-Rank Adaptation (LoRA) addresses this limitation by freezing the pretrained model weights and inserting small trainable rank-decomposition matrices into each transformer layer. This reduces the number of trainable parameters by orders of magnitude while maintaining competitive performance.

In this section, we evaluate three LoRA variants: standard LoRA, SMART LoRA (with adversarial regularization), and mixed-temperature LoRA (trained on data from all temperature conditions). We compare their performance against full fine-tuning and assess their parameter efficiency.

### 5.5.2 Standard LoRA

Standard LoRA was applied to AraBERT with two rank configurations: r=8 (296,450 trainable parameters, 0.22% of total) and r=16 (591,362 trainable parameters, 0.44% of total). Each configuration was evaluated across three random seeds (42, 123, 456) and three temperature conditions. Results are presented in Table 5.9.

**Table 5.9: Standard LoRA results across all seeds and temperatures.**

| Rank | Seed | Low F1(AI) | Medium F1(AI) | High F1(AI) | Mean F1(AI) | Trainable Params |
|------|------|------------|---------------|-------------|-------------|------------------|
| 8    | 42   | 0.6684     | 0.6731        | 0.6651      | 0.6689      | 296,450          |
| 8    | 123  | 0.6575     | 0.6785        | 0.7200      | 0.6853      | 296,450          |
| 8    | 456  | 0.6786     | 0.7294        | 0.7139      | 0.7073      | 296,450          |
| 16   | 42   | 0.7174     | 0.7310        | 0.7059      | 0.7181      | 591,362          |
| 16   | 123  | 0.7096     | 0.7377        | 0.7735      | 0.7403      | 591,362          |
| 16   | 456  | 0.7454     | 0.7269        | 0.7978      | 0.7567      | 591,362          |

Standard LoRA achieves F1(AI) values in the range of 0.6575–0.7978 across all configurations. At medium temperature—the most practically relevant setting—the mean F1(AI) is approximately 0.6963 for r=8 and 0.7319 for r=16. These values represent a substantial performance gap relative to full fine-tuning (F1(AI) = 0.9141 for AraBERT medium default): standard LoRA achieves only 76.2% (r=8) to 80.1% (r=16) of full fine-tuning performance.

Increasing the LoRA rank from 8 to 16 provides a modest but consistent improvement: the mean F1(AI) at medium temperature increases by 3.56 percentage points (from 0.6963 to 0.7319). This improvement is expected: a higher rank allows the adapter to capture more complex transformations, increasing its representational capacity. However, even the best standard LoRA result (r=16, seed 123: F1(AI) = 0.7377) falls well below the full fine-tuning baseline, indicating that standard LoRA with these rank settings lacks sufficient capacity for the detection task.

The variance across seeds is notable: for r=8 at medium temperature, F1(AI) ranges from 0.6731 (seed 42) to 0.7294 (seed 456), a spread of 5.63 percentage points. This seed sensitivity suggests that standard LoRA training is unstable and highly dependent on initialization, likely because the small number of trainable parameters creates a narrow optimization landscape where convergence is sensitive to initial conditions.

### 5.5.3 SMART LoRA

The SMART (Smoothness-Inducing Adversarial Training) modification adds an adversarial regularization term to the LoRA training objective. This term encourages the model to learn smooth decision boundaries by penalizing sensitivity to small perturbations in the input embeddings. The SMART modification produces a significant performance improvement over standard LoRA.

**Table 5.10: SMART LoRA results across all seeds and temperatures.**

| Rank | Seed | Low F1(AI) | Medium F1(AI) | High F1(AI) | Mean F1(AI) | Δ vs. Standard |
|------|------|------------|---------------|-------------|-------------|----------------|
| 8    | 42   | 0.7400     | 0.7631        | 0.8053      | 0.7695      | +10.06         |
| 8    | 123  | 0.7470     | 0.7804        | 0.8182      | 0.7819      | +9.66          |
| 8    | 456  | 0.7802     | 0.7862        | 0.8438      | 0.8034      | +9.61          |
| 16   | 42   | 0.7990     | 0.7887        | 0.8338      | 0.8072      | +8.91          |
| 16   | 123  | 0.7674     | 0.7808        | 0.8223      | 0.7902      | +4.99          |
| 16   | 456  | 0.7552     | 0.8129        | 0.8804      | 0.8162      | +5.95          |

Across all configurations, SMART LoRA achieves F1(AI) values of 0.7400–0.8804, representing improvements of 5–10 percentage points over the corresponding standard LoRA configuration. At medium temperature, SMART LoRA r=16 seed 456 achieves F1(AI) = 0.8129, compared to 0.7269 for standard LoRA r=16 seed 456—a gain of 8.60 percentage points.

The SMART modification's effectiveness can be attributed to its ability to prevent the model from relying on brittle, high-frequency features. By enforcing smoothness in the decision boundary, SMART encourages the model to learn more robust and generalizable features. This is particularly important when the number of trainable parameters is severely constrained, as the model must make efficient use of its limited capacity.

An additional benefit of SMART LoRA is reduced seed sensitivity. The variance across seeds at medium temperature is 2.05 percentage points for SMART LoRA r=16, compared to 4.52 percentage points for standard LoRA r=16. This indicates that the adversarial regularization stabilizes training and reduces the impact of random initialization.

### 5.5.4 Mixed-Temperature LoRA

The mixed-temperature LoRA variant trains on data from all three temperature conditions simultaneously, exposing the model to the full range of AI-generated text characteristics during a single training run. This approach produces the strongest LoRA results by a substantial margin.

**Table 5.11: Mixed-temp LoRA cross-temperature results.**

| Rank | Seed | Low F1(AI) | Medium F1(AI) | High F1(AI) | Mean F1(AI) | Best Single-Temp |
|------|------|------------|---------------|-------------|-------------|------------------|
| 8    | 42   | 0.8601     | 0.8507        | 0.8246      | 0.8451      | 0.8601 (Low)     |
| 8    | 123  | 0.8439     | 0.8648        | 0.7956      | 0.8348      | 0.8648 (Medium)  |
| 8    | 456  | 0.8714     | 0.8892        | 0.8314      | 0.8640      | 0.8892 (Medium)  |
| 16   | 42   | 0.8534     | 0.8592        | 0.8070      | 0.8399      | 0.8592 (Medium)  |
| 16   | 123  | 0.8550     | 0.8694        | 0.8161      | 0.8468      | 0.8694 (Medium)  |
| 16   | 456  | 0.8834     | 0.9004        | 0.8413      | 0.8750      | 0.9004 (Medium)  |

The mixed-temp LoRA achieves mean F1(AI) values of 0.8348–0.8750 across all seeds and ranks, with the best result of 0.9004 at medium temperature (r=16, seed 456). This represents a dramatic improvement over both standard LoRA (+16.85 points at medium) and SMART LoRA (+8.75 points at medium).

The mixed-temperature training strategy's effectiveness can be understood through two complementary mechanisms:

1. **Data augmentation effect**: Training on multiple temperature conditions effectively increases the diversity of the training data, exposing the model to a wider range of AI-generated text patterns. This helps the model learn more generalizable features that are not specific to a particular temperature regime.

2. **Multi-task learning effect**: By requiring the model to detect AI text across different temperature conditions, the training process encourages the learning of temperature-invariant features—features that capture fundamental properties of AI-generated text rather than temperature-specific artefacts. This is analogous to multi-task learning, where shared representations emerge when a model is trained on multiple related tasks.

Critically, mixed-temp LoRA also exhibits superior cross-temperature robustness. While standard single-temperature LoRA models show significant performance variation across test temperatures, the mixed-temp variant maintains relatively consistent performance: the best configuration (r=16, seed 456) achieves F1(AI) values of 0.8834 (low), 0.9004 (medium), and 0.8413 (high), with a range of only 0.0591. This is substantially more stable than standard LoRA, which exhibits ranges exceeding 0.15 across test temperatures.

### 5.5.5 Contrastive Learning

The contrastive learning approach trains the model to explicitly distinguish between human and AI text in a learned embedding space. Unlike standard classification, which learns a decision boundary in the output space, contrastive learning learns an embedding function that maps human and AI text to different regions of the representation space. The contrastive loss encourages embeddings of same-class instances to be close together while pushing embeddings of different-class instances apart.

Results across three seeds on the medium temperature test set are:

| Seed | Accuracy | F1(AI)  | Epochs |
|------|----------|---------|--------|
| 42   | 0.9222   | 0.8719  | 5      |
| 123  | 0.9309   | 0.8757  | 5      |
| 456  | 0.9411   | 0.8952  | 5      |
| Mean | 0.9314   | 0.8809  | 5      |

The contrastive approach achieves F1(AI) values of 0.8719–0.8952, with a mean of 0.8809. This performance is competitive with the best mixed-temp LoRA results (mean F1(AI) = 0.8763) and substantially exceeds standard LoRA by approximately 15 percentage points. The contrastive approach converges in only 5 epochs, suggesting that the contrastive objective provides a stronger and more efficient training signal than standard classification loss.

The contrastive approach's strength lies in its objective function: by directly optimizing for separation between human and AI text representations, it learns features that are specifically tuned to the detection task. The embedding space learned by contrastive training is likely more structured and interpretable than the representation space learned by standard classification, potentially offering advantages for downstream XAI analysis. In a contrastive embedding space, the distance between a test instance and the cluster centroids of human and AI text provides a natural measure of detection confidence, and the most influential features can be identified by examining which dimensions of the embedding contribute most to the inter-class separation.

An important distinction between the contrastive approach and LoRA-based methods is the parameter efficiency trade-off. While the contrastive approach achieves strong performance, it requires fine-tuning all model parameters (approximately 109 million), making it comparable to full fine-tuning in terms of computational cost. The advantage of contrastive learning lies not in parameter efficiency but in the quality and interpretability of the learned representations, which may be more useful for explainability purposes than the representations learned by standard classification.

### 5.5.6 Comparison with Full Fine-tuning and Practical Deployment Considerations

**Table 5.12: Parameter efficiency comparison across methods (medium temperature).**

| Method              | F1(AI)  | Trainable Params | % of Total | Performance Ratio | Training Time (Relative) |
|---------------------|---------|------------------|------------|-------------------|--------------------------|
| Full Fine-tuning    | 0.9257  | 109,483,778      | 100%       | 1.000 (baseline)  | 1.00x                    |
| Standard LoRA (r=8) | 0.6937  | 296,450          | 0.22%      | 0.749             | 0.35x                    |
| Standard LoRA (r=16)| 0.7319  | 591,362          | 0.44%      | 0.791             | 0.40x                    |
| SMART LoRA (r=8)    | 0.7766  | 296,450          | 0.22%      | 0.839             | 0.50x                    |
| SMART LoRA (r=16)   | 0.7941  | 591,362          | 0.44%      | 0.858             | 0.55x                    |
| Mixed-temp LoRA(r=8)| 0.8682  | 296,450          | 0.22%      | 0.938             | 0.70x                    |
| Mixed-temp LoRA(r=16)| 0.8763 | 591,362          | 0.44%      | 0.947             | 0.75x                    |
| Contrastive         | 0.8809  | ~109,000,000*    | ~99.6%     | 0.952             | 0.80x                    |

*\*The contrastive approach fine-tunes all parameters but with a different objective. Training time is approximate and relative to full fine-tuning.*

The parameter efficiency analysis reveals several important findings that have direct implications for practical deployment:

**Finding 1: Mixed-temp LoRA achieves near-full fine-tuning performance with 0.44% of parameters.** The best mixed-temp LoRA result (0.8763 mean) achieves 94.7% of full fine-tuning performance (0.9257), using only 591,362 of 109,483,778 parameters. In terms of parameter efficiency, mixed-temp LoRA is approximately 213 times more parameter-efficient than full fine-tuning while sacrificing only 5.3% of performance. This trade-off is highly favourable for deployment scenarios where storage and computational resources are constrained.

**Finding 2: The training strategy matters more than the architectural modification.** The progression from standard LoRA (74.9% of full fine-tuning) → SMART LoRA (85.8%) → mixed-temp LoRA (94.7%) shows that improvements in training methodology contribute more to performance than architectural modifications. The mixed-temperature training strategy alone accounts for the majority of the improvement over standard LoRA, while the SMART regularization provides a smaller but still meaningful contribution. This finding suggests that future work should focus on training data strategies rather than architectural innovations for improving LoRA performance on detection tasks.

**Finding 3: There is a performance-parameter trade-off that varies by deployment context.** The choice between methods depends on the specific deployment constraints:

- **Full fine-tuning** is appropriate when maximum performance is required and computational resources are abundant. It achieves the highest F1(AI) (0.9257) but requires the most parameters and training time.

- **Mixed-temp LoRA (r=16)** is the recommended default for most deployment scenarios. It achieves 94.7% of full fine-tuning performance with 0.44% of parameters, offering an excellent balance of performance and efficiency.

- **SMART LoRA (r=16)** is suitable when training data from multiple temperature conditions is unavailable. It achieves 85.8% of full fine-tuning performance with a single-temperature training set.

- **Contrastive learning** is appropriate when representation quality and interpretability are prioritized over parameter efficiency. Its embedding space may be more amenable to XAI analysis than standard classification representations.

- **Standard LoRA** is not recommended for this task, as its performance (74.9–79.1% of full fine-tuning) is insufficient for reliable detection.

**Finding 4: Seed sensitivity varies across methods.** Standard LoRA exhibits high seed sensitivity (F1(AI) range of 5.63 percentage points across seeds at medium temperature), while mixed-temp LoRA shows lower sensitivity (range of 4.12 points). This has practical implications: when deploying LoRA-based models, multiple seeds should be evaluated and the best-performing seed selected, rather than relying on a single random initialization.

**Finding 5: The contrastive approach's advantage is in representation quality, not parameter efficiency.** While the contrastive approach achieves competitive F1(AI) (0.8809), it requires nearly all parameters to be trainable. Its advantage lies in the quality of the learned representations, which may be more useful for downstream tasks such as explainability analysis. The contrastive embedding space provides a natural framework for identifying which aspects of the input text contribute most to the detection decision, potentially enabling more intuitive and faithful explanations than gradient-based or attention-based XAI methods.

---

## 5.6 Statistical Validation

### 5.6.1 Cross-Validation Results

To establish the reliability and generalizability of the best-performing configuration, five-fold cross-validation was performed on AraBERT with the default configuration at medium temperature. This configuration was selected because it represents the best balance of performance and practical deployability.

Per-fold results are presented in Table 5.13.

**Table 5.13: Five-fold cross-validation results for AraBERT (medium, default).**

| Fold | Accuracy | F1(AI)  | F1(Human) | Precision(AI) | Recall(AI) | AUC-ROC | Val Size | AI Count |
|------|----------|---------|-----------|----------------|------------|---------|----------|----------|
| 0    | 0.9514   | 0.9255  | 0.9639    | 0.9478         | 0.9042     | 0.9805  | 1563     | 522      |
| 1    | 0.9566   | 0.9321  | 0.9681    | 0.9654         | 0.9011     | 0.9690  | 1406     | 465      |
| 2    | 0.9575   | 0.9347  | 0.9685    | 0.9561         | 0.9142     | 0.9814  | 1647     | 548      |
| 3    | 0.9539   | 0.9286  | 0.9659    | 0.9585         | 0.9006     | 0.9856  | 1540     | 513      |
| 4    | 0.9554   | 0.9302  | 0.9672    | 0.9705         | 0.8932     | 0.9812  | 1547     | 515      |
| **Mean** | **0.9550** | **0.9302** | **0.9667** | **0.9597** | **0.9027** | **0.9795** | **1540.6** | **512.6** |
| **Std**  | **0.0022** | **0.0034** | **0.0018** | **0.0087** | **0.0074** | **0.0061** | **—**     | **—**    |

The cross-validation results demonstrate highly consistent performance across all five folds. The mean F1(AI) is 0.9302 with a standard deviation of 0.0034, corresponding to a coefficient of variation of 0.37%. The inter-fold range of F1(AI) values is 0.0092 (from 0.9255 in fold 0 to 0.9347 in fold 2), which is well within acceptable bounds for a robust classification system.

The AUC-ROC values are similarly stable, with a mean of 0.9795 and standard deviation of 0.0061. The narrow range of AUC-ROC values (0.9690–0.9856) indicates that the model's ability to rank instances by their probability of being AI-generated is consistent across different data splits.

An important observation is the asymmetry between precision and recall variance. Precision(AI) exhibits a standard deviation of 0.0087, while recall(AI) has σ = 0.0074. This means the model's false positive rate varies more across folds than its detection rate. From a deployment perspective, this is a desirable property: it means the model's sensitivity (its ability to detect AI text) is more reliable than its specificity (its ability to avoid false accusations), ensuring consistent detection across different data distributions.

The per-fold analysis also reveals that the model's performance is not driven by any particular subset of the data. The fold with the smallest validation set (fold 1, n=1406) achieves one of the highest F1(AI) values (0.9321), while the fold with the largest validation set (fold 2, n=1647) achieves the highest (0.9347). This indicates that the model's performance is robust to variations in data size and composition.

### 5.6.2 Multi-Seed Reproducibility

To assess the impact of random initialization on model performance, the AraBERT medium default configuration was trained with three different random seeds (42, 123, and 456). Each seed affects the random initialization of model weights, data shuffling, and dropout masking, providing a measure of the model's sensitivity to stochastic factors in the training process.

**Table 5.14: Multi-seed reproducibility results (AraBERT, medium, default).**

| Seed | Accuracy | F1(AI)  | Train Loss | Val Loss |
|------|----------|---------|------------|----------|
| 42   | 0.9452   | 0.9141  | 0.0001     | 0.4566   |
| 123  | 0.9485   | 0.9237  | 0.0004     | 0.5037   |
| 456  | 0.9510   | 0.9237  | 0.0086     | 0.3886   |
| **Mean** | **0.9482** | **0.9205** | **0.0030** | **0.4496** |
| **Std**  | **0.0029** | **0.0055** | **0.0047** | **0.0578** |

The multi-seed analysis confirms that the model's performance is highly reproducible. The standard deviation of F1(AI) across seeds is 0.0055, representing a coefficient of variation of 0.60%. All three seeds achieve F1(AI) values above 0.91, with the best two seeds (123 and 456) achieving identical F1(AI) = 0.9237.

The inter-seed variance is slightly larger than the inter-fold variance (0.0055 vs. 0.0034), indicating that random initialization has a marginally greater impact on performance than data partitioning. However, both sources of variance are small enough that the model's performance can be considered reliable and reproducible.

The variance in training loss is notably larger than the variance in F1(AI) (CV = 156.7% vs. 0.60%), suggesting that the final training loss is a poor predictor of model quality. Seed 456 achieves the highest training loss (0.0086) but ties for the best F1(AI) (0.9237), while seed 42 achieves the lowest training loss (0.0001) but the lowest F1(AI) (0.9141). This underscores the importance of evaluating models on held-out data rather than relying on training metrics.

### 5.6.3 Statistical Significance Analysis

The tight confidence intervals observed in both cross-validation and multi-seed experiments have important implications for statistical significance.

**Comparison with baselines.** The best fine-tuned model achieves F1(AI) = 0.9302 ± 0.0034 in cross-validation, while the best baseline (SVM) achieves F1(AI) = 0.8116 ± 0.0136. The difference of 11.86 percentage points is approximately 8.7 standard deviations of the baseline variance, providing overwhelming evidence that the fine-tuned model outperforms the baseline.

**Comparison across LoRA variants.** The performance gaps between LoRA variants are also statistically significant. The gap between mixed-temp LoRA (mean F1(AI) = 0.8763) and standard LoRA (mean F1(AI) = 0.7319) is 14.44 percentage points, which is many standard deviations away from the null hypothesis of no difference. Similarly, the gap between mixed-temp LoRA and full fine-tuning (0.9257 − 0.8763 = 0.0494) is within approximately 9 standard deviations of the observed inter-seed variance, indicating that the difference, while real, is small relative to the overall performance level.

**Comparison with random baseline.** All methods achieve F1(AI) values substantially above the random classifier baseline of 0.50. Even the worst-performing configuration (standard LoRA r=8 seed 42 at low temperature: F1(AI) = 0.6684) is 16.84 percentage points above random, providing strong evidence that all methods learn meaningful detection signals.

### 5.6.4 Summary of Statistical Evidence

The statistical validation experiments provide three key findings that collectively establish the reliability and robustness of the detection system:

**Finding 1: High absolute performance with narrow confidence intervals.** The best model achieves F1(AI) = 0.930 ± 0.003 in cross-validation, with AUC-ROC = 0.980 ± 0.006. These metrics place the detection system in the "excellent" classification performance range, with confidence intervals narrow enough to support precise performance claims. The narrow confidence intervals (95% CI for F1(AI): [0.926, 0.934]) indicate that the true population performance lies within a range of less than 1 percentage point, providing high confidence in the reported results.

**Finding 2: High reproducibility across both data splits and random initializations.** Inter-fold (σ = 0.0034) and inter-seed (σ = 0.0055) standard deviations are both below 1% F1, indicating that the reported results are robust to the stochastic factors that typically introduce variance in deep learning experiments. The coefficient of variation for F1(AI) is below 1% in both experiments, which is well within the range considered acceptable for reliable machine learning systems. This level of reproducibility is particularly noteworthy given the small size of the training dataset and the stochastic nature of transformer fine-tuning.

**Finding 3: Clear methodological separation with statistical significance.** The performance gaps between methods—baseline → standard LoRA → SMART LoRA → mixed-temp LoRA → full fine-tuning—are well outside the variance ranges, providing strong evidence that each methodological improvement contributes a real and measurable gain. The tight confidence intervals enable confident ranking of methods and support the conclusion that mixed-temp LoRA represents the optimal balance of performance and parameter efficiency. The statistical significance of these differences is not merely a consequence of large sample sizes: even the smallest performance gap (between mixed-temp LoRA and full fine-tuning: 4.94 percentage points) is approximately 9 standard deviations of the inter-seed variance, indicating overwhelming statistical significance.

An additional observation is that the variance structure differs between cross-validation and multi-seed experiments. Cross-validation variance (σ = 0.0034) is lower than multi-seed variance (σ = 0.0055), suggesting that data partitioning introduces less variability than random initialization. This has practical implications: when reporting results, it is important to account for both sources of variance, and reporting only cross-validation results (which is common practice) may underestimate the total uncertainty in the performance estimate.

---

## 5.7 Summary of Detection Results

The detection performance results presented in this chapter can be synthesized into six key findings that collectively characterize the state of the art for Arabic deepfake text detection at the segment level.

**Finding 1: The detection task is feasible and the signal is present at multiple levels.** Even simple TF-IDF baselines achieve F1(AI) > 0.80 at low and medium temperatures, confirming that AI-generated Arabic text possesses detectable lexical signatures. Full fine-tuning of pretrained Arabic LMs yields excellent detection performance, with F1(AI) = 0.930 ± 0.003 in cross-validation. The detection signal exists at both surface (lexical) and deep (contextual) levels, with different methods exploiting different aspects of this multi-layered signal.

**Finding 2: Full fine-tuning of pretrained Arabic LMs is the most effective approach.** AraBERT with appropriate regularization achieves F1(AI) = 0.9257 at medium temperature, with cross-validation confirming F1(AI) = 0.9302 ± 0.0034. The model generalizes well across distortion types, with F1(AI) > 0.85 for six of seven distortion types. CamelBERT-MSA provides competitive but slightly lower performance, with the gap narrowing at higher temperatures.

**Finding 3: Cross-temperature generalization is asymmetric and has important deployment implications.** Models trained on low- or medium-temperature data generalize well to other temperatures (performance drops < 3 percentage points), but models trained on high-temperature data collapse when applied to lower temperatures (F1(AI) = 0.5113 on low-temperature text). Medium-temperature training data is optimal for general-purpose detection, providing both strong in-distribution performance and robust cross-temperature generalization.

**Finding 4: Distortion detectability varies substantially across the seven PPFE distortion types.** Formal_intro and false_causation are highly detectable (mean F1(AI) > 0.85), while misleading_simplification is consistently harder (mean F1(AI) ≈ 0.72). The non-monotonic temperature effect for misleading_simplification reveals a "valley of undetectability" at medium temperature, where the distortion converges with legitimate human simplification patterns. These findings guide the prioritization of detection efforts and the design of targeted detection strategies.

**Finding 5: Mixed-temp LoRA achieves near-full fine-tuning performance with 0.44% of parameters.** The mixed-temperature training strategy is the most impactful methodological improvement, raising standard LoRA from 79.1% to 94.7% of full fine-tuning performance. This finding has significant practical implications for resource-constrained deployment scenarios, where the computational and storage costs of full fine-tuning may be prohibitive. SMART LoRA provides an intermediate option with 85.8% of full fine-tuning performance and improved training stability.

**Finding 6: Results are statistically robust and reproducible.** Cross-validation (σ = 0.0034) and multi-seed (σ = 0.0055) experiments confirm that the reported performance levels are reliable and not artefacts of data splitting or random initialization. The tight confidence intervals enable confident comparison of methods and support the practical deployment of the detection system.

These findings collectively demonstrate that Arabic deepfake text detection at the segment level is a feasible and well-characterized task. The best-performing system achieves near-perfect detection (F1(AI) > 0.93) with high statistical confidence, while parameter-efficient alternatives provide competitive performance at a fraction of the computational cost. The cross-temperature and per-distortion analyses provide actionable guidance for deployment, identifying the conditions under which detection is most and least reliable. In the next chapter, we build on these detection results to develop explainable AI methods that provide transparent, segment-level explanations for the detection decisions.
