# CHAPTER 4: EXPERIMENTAL SETUP

This chapter presents a comprehensive description of the experimental methodology employed in this research, encompassing the computing environment, the complete experiment pipeline, and detailed specifications of each individual experiment. All experiments were designed to investigate the interplay between LLM generation temperature, model architecture, regularization strategies, and explainability methods in the context of Arabic deepfake text detection. The experiments are organized into a sequential pipeline, where each stage builds upon the outputs of its predecessors, and a crash-recovery mechanism ensures reproducibility across extended execution windows.

---

## 4.1 Computing Environment

All experiments in this thesis were conducted on a single workstation equipped with an NVIDIA GPU accelerator. The hardware configuration comprised an NVIDIA GeForce RTX series graphics processor with sufficient video memory to accommodate the largest model configurations evaluated in this study, including full BERT-based models and their LoRA-adapted variants. The system was provisioned with sufficient system RAM to support in-memory processing of the full dataset corpus (approximately 8,019 text segments per temperature variant) and the associated tokenization pipelines.

The software stack was anchored by the Python programming language (version 3.10+), selected for its extensive machine learning ecosystem and native compatibility with the deep learning frameworks employed. The primary deep learning framework was PyTorch (version 2.0 or later), which provided the computational backbone for all neural network training, inference, and gradient-based explainability computations. Model architectures and tokenizers were loaded through the HuggingFace Transformers library (version 4.30.0 or later), which offers unified interfaces for a wide range of pre-trained language models, including the Arabic-specific BERT variants used in this study.

Three categories of XAI libraries were employed for explanation generation and evaluation. First, LIME (Local Interpretable Model-agnostic Explanations, version 0.2.0+) was used as the primary perturbation-based explanation method, providing local linear approximations of model behavior around individual text segments. Second, SHAP (SHapley Additive exPlanations, version 0.42.0+) was employed as the game-theoretic counterpart, computing Shapley values that attribute prediction contributions to individual tokens. Third, self-attention weight extraction from the transformer encoder layers provided the model-intrinsic explanation baseline, requiring no additional library beyond the base Transformers installation.

Additional software dependencies included scikit-learn (version 1.2.0+) for classical machine learning baselines (TF-IDF with Logistic Regression and Linear SVM), evaluation metric computation, and cross-validation utilities; NumPy (version 1.24.0+) and pandas (version 2.0.0+) for data manipulation and tabular result aggregation; SciPy (version 1.10.0+) for statistical computations; matplotlib (version 3.7.0+) for figure generation; and the PEFT (Parameter-Efficient Fine-Tuning) library for LoRA adapter implementation. SentencePiece and Sacremoses were included as tokenizer dependencies for the Arabic BERT models. The complete dependency specification is enumerated in the project's `requirements.txt` file.

The operating system environment was Windows, with the PowerShell shell providing the command-line interface for experiment orchestration. All experiment scripts were executed as standalone Python processes, with the central orchestrator script (`run_all.py`) managing the sequential execution of the experiment chain.

---

## 4.2 Experiment Pipeline

The experimental pipeline consists of eleven sequentially ordered stages, each implemented as an independent Python script with its own crash-recovery state management. The pipeline is orchestrated by the `run_all.py` script, which validates the environment, checks for prerequisite files, executes each experiment in order, and skips completed work upon re-execution. The complete execution chain is as follows:

1. **Dataset Generation** (`generate_datasets.py`): Produces three temperature-varied JSONL dataset files from raw text sources using the Qwen 2.5 7B model via the Ollama API.
2. **Hyperparameter Tuning** (`experiment_tuning.py`): Conducts a systematic grid search over two models, three temperature datasets, and four hyperparameter configurations, yielding 24 training runs.
3. **Cross-Validation** (`experiment_cv.py`): Performs K=5 Stratified Group K-Fold cross-validation on the AraBERT model with the medium-temperature dataset to estimate variance in performance metrics.
4. **XAI Temperature Comparison** (`xai_temperature_comparison.py`): Compares LIME, SHAP, and self-attention explanations across three temperature variants using a fixed AraBERT checkpoint.
5. **Cross-Temperature Generalization** (`experiment_cross_temp.py`): Evaluates generalization by training on one temperature and testing on another, covering all six cross-temperature pairs.
6. **Multi-Seed Reproducibility** (`experiment_multi_seed.py`): Assesses result stability across three random seeds (42, 123, 456) for the AraBERT model on the medium-temperature dataset.
7. **Error Analysis by Temperature** (`experiment_errors_by_temp.py`): Performs false positive and false negative analysis across temperature variants, categorized by distortion type and domain.
8. **Cross-Model XAI Comparison** (`xai_cross_model.py`): Compares LIME explanation outputs between AraBERT and CamelBERT on identical test segments.
9. **AOPC Analysis** (`xai_aopc.py`): Computes the Area Over the Perturbation Curve as a quantitative faithfulness metric for LIME explanations.
10. **XAI Stability Analysis** (`xai_stability.py`): Measures LIME explanation consistency across multiple runs with different random seeds on the same text segments.
11. **Results Reporting** (`report_results.py`): Aggregates all CSV outputs into formatted comparison tables suitable for thesis inclusion.

Each experiment within the pipeline consumes outputs from preceding stages and produces structured CSV or JSONL results. The pipeline is designed to be re-entrant: if any stage crashes, the user may fix the underlying issue and re-run the pipeline from the point of failure, as the crash-recovery layer (described in Section 4.15) preserves completed work units.

---

## 4.3 Experiment 1: Dataset Generation

The first experiment in the pipeline generates three temperature-varied datasets from raw Arabic text sources. The implementation is contained in the script `generate_datasets.py`, located in the `code/common/` directory.

### 4.3.1 Input Data

The source material consists of 1,120 raw text files stored in `data/raw/`, each containing Arabic academic or journalistic text. These files are preprocessed by the `preprocess_raw.py` script into a structured JSONL format (`dataset_human.jsonl`), where each line represents a document with metadata (document ID, domain, segments) and a list of text segments. The preprocessing step extracts individual sentences or paragraphs from the raw text files, producing a total of approximately 8,019 segments across all documents.

### 4.3.2 Generation Process

The `generate_datasets.py` script reads the human-only source dataset and applies AI-generated distortions to approximately 45% of segments in each document (the `AI_RATIO` parameter). For each segment selected for distortion, one of seven distortion types is deterministically assigned based on a seeded random number generator. The seven distortion types are:

- **Fabrication**: Insertion of fabricated statistics or claims.
- **Exaggeration**: Amplification of numerical values or importance claims.
- **False Attribution**: Attribution of claims to fictitious institutions or researchers.
- **Transition Overuse**: Excessive use of transitional phrases and connectors.
- **Formal Intro**: Addition of artificial formal introductions.
- **Misleading Simplification**: Oversimplification that alters the original meaning.
- **False Causation**: Insertion of spurious causal relationships.

Each distortion type has an associated Arabic-language prompt template that instructs the language model to rewrite the original segment with the specified distortion. A system prompt enforces strict Arabic-only output, maintains approximate length consistency (within ±30% of the original), and prohibits prompt leakage.

### 4.3.3 Language Model and API Configuration

Text generation is performed via the Ollama API (endpoint: `http://localhost:11434/api/generate`), using the `qwen2.5:7b-instruct-q4_K_M` model. Three temperature configurations are employed to produce distinct generation profiles:

| Dataset | Temperature | Top-p | Characterization |
|---------|-------------|-------|------------------|
| Low     | 0.1         | 0.5   | Highly deterministic, minimal randomness |
| Medium  | 0.7         | 0.9   | Balanced, moderate randomness |
| High    | 1.5         | 1.0   | Highly random, maximal diversity |

The `num_predict` parameter is set to 256 tokens, limiting the maximum generation length. Each API call includes a deterministic seed derived from the document index and attempt number (`SEED + attempt`), ensuring reproducibility. A maximum of 10 retry attempts per segment is configured, with exponential backoff for server-busy or timeout responses.

### 4.3.4 Quality Control

A multi-stage quality control pipeline filters out failed or low-quality generations. Each generated segment is validated against the following criteria:

1. **Non-empty output**: The generated text must contain at least one character.
2. **Arabic script dominance**: At least 50% of characters must belong to the Arabic Unicode block (U+0600–U+06FF). Non-Arabic scripts (Chinese, Japanese) are rejected.
3. **Prompt leakage detection**: Segments beginning with phrases such as "أعد صياغة" (rewrite) or "النص الأصلي" (original text) are flagged and rejected.
4. **Length ratio**: The ratio of generated-to-original word count must fall within the range [0.4, 2.5]. Extreme deviations indicate generation failure.
5. **No foreign language contamination**: Presence of CJK characters (Chinese, Japanese, Korean) triggers rejection.

Segments that fail quality control are marked with `generation_failed = True` in the output dataset, retaining the original human text for those segments. This ensures that all 8,019 segments are preserved in the final dataset, with failed generations contributing to the human-labeled pool.

### 4.3.5 Output Format

The output consists of three JSONL files, one per temperature configuration:

- `data/dataset_temp_low.jsonl`
- `data/dataset_temp_medium.jsonl`
- `data/dataset_temp_high.jsonl`

Each line represents a document containing all its segments, with AI-disturbed segments carrying additional metadata: `distortion_type`, `distortion_ar` (Arabic name), `distortion_en` (English name), `difficulty` (easy/medium/hard), `original_text` (the pre-distortion text), and context fields (`context_before`, `context_after`) containing truncated text from adjacent segments.

### 4.3.6 Crash Recovery

The generation process employs the `SafeState` class to save progress after each document is processed. The state file (`state/generate_low_progress.json`, etc.) records the list of completed document IDs. Upon re-execution, the script loads the state file and skips documents that have already been generated, enabling the process to resume from the last checkpoint without duplicating work. Estimated total generation time is approximately 20 hours across all three temperature configurations, making crash recovery essential for long-running executions.

---

## 4.4 Experiment 2: Hyperparameter Tuning

The second experiment conducts a systematic hyperparameter search across two Arabic BERT models, three temperature datasets, and four regularization configurations. The implementation is contained in `experiment_tuning.py`.

### 4.4.1 Model Architectures

Two pre-trained Arabic BERT models are evaluated:

- **AraBERT** (`aubmindlab/bert-base-arabertv2`): A BERT-base model pre-trained on Arabic text using the AraBERTv2 methodology, which employs subword tokenization optimized for Modern Standard Arabic and dialectal variants.
- **CamelBERT-MSA** (`CAMeL-Lab/bert-base-arabic-camelbert-mix`): A BERT-base model from the CAMeL Lab, trained on a mixture of Arabic corpora including Modern Standard Arabic, dialectal, and code-mixed text.

Both models share the same BERT-base architecture (12 transformer layers, 768-dimensional hidden representations, 12 attention heads) but differ in their pre-training corpora and tokenization strategies. The classification head consists of a linear layer mapping the [CLS] token representation to two output logits (Human, AI), initialized randomly and fine-tuned during training.

### 4.4.2 Hyperparameter Grid

Four hyperparameter configurations are defined in the `TUNING_GRID` variable, each targeting a different regularization strategy:

| Configuration | Learning Rate | Weight Decay | Dropout | Freeze Layers |
|---------------|---------------|--------------|---------|---------------|
| `default`     | 2e-5          | 0.01         | 0.1     | 0             |
| `lower_lr`    | 1e-5          | 0.01         | 0.1     | 0             |
| `strong_reg`  | 2e-5          | 0.1          | 0.3     | 0             |
| `best_reg`    | 1e-5          | 0.1          | 0.3     | 2             |

The `default` configuration serves as the baseline with standard BERT fine-tuning parameters. The `lower_lr` configuration reduces the learning rate by a factor of two to investigate whether slower convergence yields better generalization. The `strong_reg` configuration increases weight decay (L2 regularization) by an order of magnitude and triples the dropout rate, creating a more aggressively regularized model. The `best_reg` configuration combines a reduced learning rate with strong regularization and freezes the embedding layer plus the first transformer layer, implementing a progressive fine-tuning strategy inspired by the ULMFiT approach (Howard and Ruder, 2018).

### 4.4.3 Training Protocol

All training runs share the following fixed parameters:

- **Maximum sequence length**: 128 tokens
- **Training batch size**: 16
- **Evaluation batch size**: 32
- **Number of epochs**: 10 (with early stopping)
- **Warmup ratio**: 10% of total training steps
- **Early stopping patience**: 3 epochs (monitoring validation F1 for the AI class)
- **Random seed**: 42
- **Mixed precision**: FP16 enabled when CUDA is available
- **Class weighting**: Balanced class weights computed from training set label distribution, applied via weighted cross-entropy loss

The training procedure employs the HuggingFace `Trainer` API with a custom `WeightedTrainer` subclass that overrides the loss computation to incorporate class-balanced weighting. This addresses the potential class imbalance between human-authored and AI-generated segments within each training split.

Model selection is based on the validation F1 score for the AI class (`metric_for_best_model="f1_ai"`), with `load_best_model_at_end=True` ensuring that the final test evaluation uses the checkpoint with the highest validation F1.

### 4.4.4 Data Splitting

All experiments employ document-level stratified splitting to prevent data leakage between train, validation, and test sets. The splitting procedure, implemented in `data_loader.py`, operates as follows:

1. Compute the AI-segment ratio for each document.
2. Assign documents to three tiers based on their AI ratio: low (< 15%), medium (15–30%), and high (> 30%).
3. Within each tier, shuffle documents using a seeded random generator and split into 70% train, 15% validation, and 15% test.
4. Verify that no document ID appears in more than one split (enforced by assertion checks).

This tiered approach ensures that the distribution of human-AI mixtures is approximately uniform across the three splits, preventing scenarios where the test set contains documents with fundamentally different characteristics than the training data.

### 4.4.5 Total Runs and Output

The experiment matrix comprises 2 models × 3 temperature datasets × 4 configurations = 24 independent training runs. Each run produces per-epoch training and validation loss curves, final test set metrics (accuracy, F1 for AI, F1 for Human), and detailed epoch-by-epoch logs. All results are aggregated into a single CSV file (`results/tuning_results.csv`) with columns capturing the model, dataset, configuration, learning rate, weight decay, dropout, freeze layers, test accuracy, test F1 scores, training epochs, best validation F1, final training loss, final validation loss, and the train-val loss gap.

Estimated total execution time for this experiment is approximately 36 hours on the target GPU hardware, making the crash-recovery mechanism essential. The experiment uses `SafeState` to persist completed run identifiers after each training run finishes, enabling seamless resumption.

---

## 4.5 Experiment 3: Cross-Validation

The third experiment performs K=5 Stratified Group K-Fold cross-validation to obtain robust performance estimates with confidence intervals. The implementation is contained in `experiment_cv.py`.

### 4.5.1 Cross-Validation Protocol

The cross-validation procedure uses K=5 folds with document-level grouping. The `kfold_split` function in `data_loader.py` generates the folds as follows:

1. Compute per-document AI ratios and assign documents to three tiers (low, medium, high).
2. Within each tier, shuffle documents with a seeded random generator.
3. Distribute documents across 5 folds in round-robin fashion, ensuring balanced representation of each tier across folds.
4. For each fold, the held-out fold serves as the validation set, and the remaining four folds form the training set.

This grouping strategy ensures that no document's segments appear in both the training and validation sets of any fold, eliminating information leakage that would occur with random segment-level splitting.

### 4.5.2 Configuration

The cross-validation experiment uses the following settings:

- **Model**: AraBERT (`aubmindlab/bert-base-arabertv2`)
- **Dataset**: Medium temperature (`dataset_temp_medium.jsonl`, T=0.7)
- **Hyperparameter configuration**: `default` (lr=2e-5, wd=0.01, dropout=0.1, freeze=0)
- **Number of folds**: 5
- **Random seed**: 42

The medium temperature is selected as the primary evaluation dataset because it represents the most realistic generation scenario—neither maximally deterministic nor maximally random—and thus provides the most ecologically valid assessment of model performance.

### 4.5.3 Metrics

For each fold, the following metrics are computed on the held-out validation set:

- Accuracy
- F1 score (AI class)
- F1 score (Human class)
- Precision (AI class)
- Recall (AI class)
- AUC-ROC (area under the receiver operating characteristic curve)

Summary statistics (mean ± standard deviation) are reported across all five folds for each metric. Additionally, per-fold validation set sizes and AI segment counts are recorded to characterize the distribution across folds.

### 4.5.4 Output

Results are saved to `results/cv_results_arabert_medium.csv` (per-fold metrics) and `results/cv_summary_arabert_medium.csv` (aggregated mean ± standard deviation). Estimated execution time is approximately 8 hours for all five folds.

---

## 4.6 Experiment 4: XAI Temperature Comparison

The fourth experiment systematically compares three explainability methods across three temperature variants. The implementation is contained in `xai_temperature_comparison.py`.

### 4.6.1 Explainability Methods

Three XAI methods are evaluated:

**LIME (Local Interpretable Model-agnostic Explanations)**: Generates local surrogate models by perturbing the input text and observing prediction changes. Each segment is explained using 500 perturbation samples with up to 10 features (words) per explanation. The `LimeTextExplainer` from the `lime` library is configured with the "Human"/"AI" class labels.

**SHAP (SHapley Additive exPlanations)**: Computes Shapley values by marginalizing over feature subsets. The `shap.Explainer` with the `shap.maskers.Text` masker is employed, using the same tokenizer as the target model to ensure consistent tokenization between the model and the explainer.

**Self-Attention**: Extracts attention weights from the transformer encoder, averaged across all 12 layers and 12 attention heads. The CLS token's attention distribution over input tokens is used as the importance attribution, with WordPiece subword tokens aggregated to word-level scores by concatenation and mean pooling.

### 4.6.2 Sampling Strategy

For each temperature variant, 40 test segments are sampled: 5 segments per distortion type (7 types × 5 = 35 AI segments) plus 5 human-authored segments. Sampling is performed from the test split of each temperature dataset, with a minimum text length of 30 characters to ensure sufficient content for meaningful explanations. The sampling uses a fixed random seed to ensure reproducibility across runs.

### 4.6.3 Evaluation Metrics

For each segment-XAI method combination, the following metrics are computed:

**Faithfulness (AOPC)**: The Area Over the Perturbation Curve measures how much the model's prediction probability drops as the top-K most important words are progressively masked. A higher AOPC indicates more faithful explanations—words identified as important indeed contribute to the model's prediction.

**Monotonicity**: The proportion of perturbation steps where the prediction probability decreases monotonically as more important words are removed. A monotonicity of 100% indicates that each successive removal of an important word reduces the model's confidence.

**Sufficiency AUC**: The area under the sufficiency curve, measuring how quickly the model's prediction recovers when only the top-K most important words are retained. High sufficiency indicates that the explanation correctly identifies the words most critical for the model's decision.

**Sparsity (Gini Index)**: The Gini coefficient of the absolute attribution scores, measuring how concentrated the explanation is. A higher Gini index indicates that importance is concentrated on a few words (sparse explanation), while a lower value indicates more uniform distribution.

**Cross-method Agreement (Jaccard Similarity)**: The Jaccard index between the top-10 most important words identified by each pair of XAI methods (LIME-Attention, SHAP-LIME, SHAP-Attention). Agreement is computed as the intersection-over-union of the top-10 word sets, providing a measure of explanation consistency across methods.

### 4.6.4 Output

Results are saved to `results/xai_temperature_results_arabert.csv`, containing per-segment metrics for all three XAI methods across all three temperature variants. A summary table is printed showing mean metric values per temperature. Estimated execution time is approximately 4 hours.

---

## 4.7 Experiment 5: Cross-Temperature Generalization

The fifth experiment evaluates whether the trained model generalizes across temperature variants, or whether it merely learns temperature-specific artifacts. The implementation is contained in `experiment_cross_temp.py`.

### 4.7.1 Experimental Design

The cross-temperature experiment trains a model on one temperature dataset and evaluates it on test segments from a different temperature. Six cross-temperature pairs are evaluated:

1. Train on low (T=0.1), test on high (T=1.5)
2. Train on high (T=1.5), test on low (T=0.1)
3. Train on medium (T=0.7), test on low (T=0.1)
4. Train on medium (T=0.7), test on high (T=1.5)
5. Train on low (T=0.1), test on medium (T=0.7)
6. Train on high (T=1.5), test on medium (T=0.7)

### 4.7.2 Split Consistency

A critical design consideration is ensuring that the same document IDs appear in the test set regardless of which temperature dataset is loaded. This is achieved by performing the document-level split once using the training temperature's dataset, then filtering the test temperature's dataset to retain only those documents whose IDs appear in the reference test split. Since all three temperature datasets share identical document IDs (they are generated from the same source documents), this approach guarantees that train-test document assignment is consistent across temperature comparisons.

### 4.7.3 Training Configuration

All cross-temperature experiments use the `default` hyperparameter configuration (lr=2e-5, wd=0.01, dropout=0.1, freeze=0) with the AraBERT model. The training protocol is identical to the tuning experiments (Section 4.4.3), with the same early stopping, class weighting, and evaluation metrics.

### 4.7.4 Interpretation

If the model achieves high cross-temperature F1 scores, it suggests that the model detects genuine AI-generated text features that are invariant to the specific generation temperature. Conversely, a significant performance drop when testing on a different temperature indicates that the model has overfit to temperature-specific artifacts, such as the particular stylistic characteristics of low-temperature (deterministic) or high-temperature (random) text.

### 4.7.5 Output

Results are saved to `results/cross_temp_results_arabert.csv`, containing per-pair accuracy and F1 scores. Estimated execution time is approximately 3 hours for all six pairs.

---

## 4.8 Experiment 6: Multi-Seed Reproducibility

The sixth experiment assesses the stability of model performance across different random initializations. The implementation is contained in `experiment_multi_seed.py`.

### 4.8.1 Configuration

Three random seeds are used: 42, 123, and 456. For each seed, the following procedure is executed:

1. Set the random seed for all libraries (Python `random`, NumPy, PyTorch CPU, PyTorch CUDA).
2. Generate a new document-level train/val/test split using the specified seed.
3. Initialize model weights (the seed affects the random initialization of the classification head).
4. Train the model with the `default` configuration (lr=2e-5, wd=0.01, dropout=0.1, freeze=0).
5. Evaluate on the held-out test set.

The use of the same hyperparameters across all seeds isolates the effect of random initialization and data splitting on performance.

### 4.8.2 Model and Dataset

The experiment uses the AraBERT model on the medium-temperature dataset with the `default` configuration. This configuration represents the most representative experimental setting, and the multi-seed evaluation quantifies the variance attributable to stochastic factors.

### 4.8.3 Metrics

For each seed, the following metrics are reported: test accuracy, test F1 (AI), final training loss, and final validation loss. Summary statistics (mean ± standard deviation) are computed across all three seeds.

### 4.8.4 Output

Results are saved to `results/multi_seed_results_arabert.csv`. Estimated execution time is approximately 4.5 hours for all three seeds.

---

## 4.9 Experiment 7: Error Analysis

The seventh experiment conducts a detailed analysis of model errors across temperature variants, categorizing false positives and false negatives by distortion type and domain. The implementation is contained in `experiment_errors_by_temp.py`.

### 4.9.1 Error Classification

Each misclassified test segment is classified into one of two error types:

- **False Positive (FP)**: A human-authored segment incorrectly predicted as AI-generated.
- **False Negative (FN)**: An AI-generated segment incorrectly predicted as human-authored.

For each error, the following metadata is recorded: the true label, predicted label, error type, distortion type (for AI segments), difficulty level (for AI segments), domain, and a truncated text excerpt (first 200 characters).

### 4.9.2 Per-Temperature Analysis

The error analysis is conducted independently for each of the three temperature datasets (low, medium, high), using the fine-tuned AraBERT model. For each temperature, the following statistics are reported:

- Total number of test segments
- Number of false positives
- Number of false negatives
- Overall accuracy

### 4.9.3 Error Patterns

The analysis enables investigation of several important questions:

1. **Distortion-specific error patterns**: Which distortion types are most frequently missed (false negatives)? Are certain distortion types more easily detected than others?
2. **Domain-specific error patterns**: Do errors cluster in specific text domains (e.g., scientific, journalistic, opinion)?
3. **Temperature-dependent error patterns**: Does the distribution of false positives vs. false negatives change across temperature variants?
4. **Difficulty-level analysis**: Do "hard" distortion types (fabrication, false attribution, false causation) exhibit higher false negative rates than "easy" types (transition overuse, formal intro)?

### 4.9.4 Output

Error details are saved to `results/errors_by_temp_arabert.csv`, with additional per-segment prediction files (`results/predictions_arabert_*.csv`) containing the full prediction vectors. Estimated execution time is approximately 1 hour.

---

## 4.10 Experiment 8: Cross-Model XAI Comparison

The eighth experiment compares the explanations generated by two different Arabic BERT models on identical input segments. The implementation is contained in `xai_cross_model.py`.

### 4.10.1 Experimental Design

The experiment loads both the AraBERT and CamelBERT-MSA fine-tuned models and generates LIME, SHAP, and self-attention explanations for the same set of test segments from the medium-temperature dataset. The comparison uses 300 total segments, with approximately 37 segments per distortion type (7 distortion types × 37 ≈ 260 AI segments) plus approximately 40 human segments.

### 4.10.2 Evaluation

For each model-XAI method combination, the following metrics are computed:

- **Faithfulness**: The probability drop when the top-5 most important words are masked (token-level faithfulness).
- **Top-5 important words**: The five most important words identified by each XAI method.
- **Cross-model feature agreement**: The overlap between the top features identified by each model for the same input segment.

### 4.10.3 Interpretation

Differences in explanation patterns between AraBERT and CamelBERT reveal whether the two models attend to different linguistic features when making detection decisions. If both models consistently identify the same words as important, this suggests that the detected features are genuine indicators of AI-generated text rather than model-specific artifacts. Conversely, divergent explanations may indicate that the models have learned different decision strategies, which has implications for ensemble approaches and explanation reliability.

### 4.10.4 Output

Results are saved to `results/xai_cross_model_results.csv`, with per-segment explanations for both models. Estimated execution time is approximately 4 hours.

---

## 4.11 Experiment 9: AOPC Analysis

The ninth experiment computes the Area Over the Perturbation Curve (AOPC) as a quantitative faithfulness metric for LIME explanations. The implementation is contained in `xai_aopc.py`.

### 4.11.1 AOPC Computation

The AOPC metric measures the average decrease in the model's prediction probability as the top-K most important words are progressively masked. For a given segment with important words ranked by LIME scores, the AOPC is computed as:

$$\text{AOPC} = \frac{1}{K} \sum_{k=1}^{K} \left( P_{\text{orig}} - P_{\text{masked}(k)} \right)$$

where $P_{\text{orig}}$ is the model's original prediction probability for the AI class, and $P_{\text{masked}(k)}$ is the prediction probability after masking the top-$k$ most important words.

### 4.11.2 Configuration

The experiment evaluates 20 AI-generated test segments from the medium-temperature dataset. For each segment:

1. Generate a LIME explanation with 10 features and 500 perturbation samples.
2. Sort the identified words by absolute importance score.
3. Progressively mask the top-1, top-2, ..., top-20 words.
4. Compute the model's prediction probability after each masking step.
5. Average the probability drops across all 20 steps to obtain the AOPC value.

The masking procedure operates at the WordPiece token level, with a mapping from full words to their constituent subword tokens. Each token belonging to a masked word is replaced with the model's `[MASK]` token.

### 4.11.3 Interpretation

A higher AOPC indicates that the LIME explanation is more faithful—removing the identified important words causes a larger drop in the model's prediction confidence. An AOPC of zero would indicate that the explanation is uninformative (masking important words has no effect on the prediction). The AOPC is reported in percentage points, representing the average probability drop across perturbation steps.

### 4.11.4 Output

Results are saved to `results/xai_aopc_results.csv`, with per-segment AOPC values and distortion type labels. Summary statistics (mean, standard deviation) are reported overall and per distortion type. Estimated execution time is approximately 2 hours.

---

## 4.12 Experiment 10: Stability Analysis

The tenth experiment measures the stability of LIME explanations across multiple runs with different random seeds. The implementation is contained in `xai_stability.py`.

### 4.12.1 Stability Protocol

For each of 3 AI-generated test segments from the medium-temperature dataset, LIME is run 5 times with different random seeds (0, 100, 200, 300, 400). Each run generates an independent explanation with 10 features and 500 perturbation samples.

### 4.12.2 Stability Metric

Explanation stability is measured using the Jaccard similarity between the top-5 most important words across all pairs of runs for each segment. The Jaccard similarity between two sets A and B is defined as:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

For each segment, all $\binom{5}{2} = 10$ pairwise Jaccard similarities are computed, and the mean is reported as the stability score for that segment.

### 4.12.3 Interpretation

A high Jaccard similarity (close to 1.0) indicates that LIME consistently identifies the same set of important words across runs, suggesting that the explanation is robust to the stochastic perturbation process inherent in LIME. A low Jaccard similarity indicates instability, meaning that the explanation may not be reliable for interpretability purposes.

### 4.12.4 Output

Results are saved to `results/xai_stability_results.csv`, with per-segment, per-run top-5 word lists and pairwise Jaccard similarities. Estimated execution time is approximately 2 hours.

---

## 4.13 Experiment 11: Results Reporting

The final experiment aggregates all experiment outputs into formatted comparison tables. The implementation is contained in `report_results.py`.

### 4.13.1 Report Contents

The reporting script generates the following summary tables:

1. **Tuning Results**: A formatted table of all 24 hyperparameter tuning runs, with accuracy and F1 scores displayed as percentages. The best configuration per model is highlighted.
2. **Cross-Validation Summary**: Mean ± standard accuracy, F1, precision, recall, and AUC-ROC across 5 folds, reported per model.
3. **XAI Temperature Comparison**: Mean LIME faithfulness, attention faithfulness, sparsity, and LIME-Attention agreement per temperature variant.
4. **Cross-Temperature Generalization**: Per-pair accuracy and F1 scores for all six train-test temperature combinations.
5. **Multi-Seed Summary**: Mean ± standard accuracy and F1 across three random seeds.
6. **AOPC Summary**: Mean AOPC with standard deviation, overall and per distortion type.
7. **Baseline Results**: TF-IDF + Logistic Regression and TF-IDF + SVM performance on hold-out and cross-validation settings.

### 4.13.2 Output

The script outputs formatted tables to the console and is designed to facilitate direct copy-paste into the thesis document. No external files are generated beyond the console output. Estimated execution time is approximately 1 minute.

---

## 4.14 LoRA Experiments

In addition to the full fine-tuning experiments described in Sections 4.4–4.13, a series of parameter-efficient fine-tuning experiments using Low-Rank Adaptation (LoRA) were conducted. These experiments investigate whether LoRA adapters can achieve comparable performance to full fine-tuning while reducing the number of trainable parameters and mitigating overfitting.

### 4.14.1 Standard LoRA

The standard LoRA experiments use two adapter configurations:

| Configuration | Rank (r) | Alpha | Dropout | Target Modules | Learning Rate | Weight Decay |
|---------------|----------|-------|---------|----------------|---------------|--------------|
| `lora_r8`     | 8        | 16    | 0.1     | query, value   | 1e-4          | 0.1          |
| `lora_r16`    | 16       | 32    | 0.1     | query, value   | 1e-4          | 0.1          |

Both configurations apply LoRA adapters to the query and value projection matrices of each transformer layer. The alpha parameter is set to twice the rank, following the convention established in the original LoRA paper (Hu et al., 2021). The learning rate for LoRA is set to 1e-4, which is an order of magnitude higher than the full fine-tuning learning rate, reflecting the reduced parameter count and different optimization landscape.

The training protocol for LoRA experiments differs from full fine-tuning in several respects:

- **Epochs**: 3 (reduced from 10 for full fine-tuning, as LoRA converges faster)
- **Early stopping patience**: 2 epochs
- **Learning rate scheduler**: Cosine annealing
- **Batch size**: 32 (training), 64 (evaluation)
- **Gradual unfreezing**: A ULMFiT-style callback freezes embedding and early transformer layers during the first epoch, then unfreezes all parameters.

The standard LoRA experiments evaluate 2 configurations × 3 temperature datasets × 3 seeds = 18 training runs per model, yielding a total of 36 runs across AraBERT and CamelBERT-MSA. Estimated execution time is approximately 10 hours total for both models.

### 4.14.2 SMART LoRA

The SMART LoRA experiments extend the standard LoRA approach with Smoothness-Inducing Adversarial Regularization (SMART), following the methodology of Jiang et al. (2020). The SMART regularization adds a KL-divergence term to the training loss:

$$\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda \cdot D_{\text{KL}}(P \| Q)$$

where $P$ is the original softmax distribution, $Q$ is the softmax distribution under small embedding perturbations, and $\lambda = 0.1$ is the regularization strength.

The adversarial perturbation is applied directly to the input embeddings by adding uniform noise in the range $[-0.1, 0.1]$, masked by the attention mask to preserve padding semantics. This encourages the model to have locally Lipschitz decision boundaries, reducing sensitivity to small input perturbations and improving robustness to out-of-distribution inputs.

SMART LoRA uses the same adapter configurations as standard LoRA (`lora_r8` and `lora_r16`), applied to the same target modules with the same training hyperparameters. The only difference is the custom `SMARTTrainer` subclass that computes the combined loss. Estimated execution time is approximately 10 hours for 18 runs.

### 4.14.3 Mixed-Temperature LoRA

The mixed-temperature LoRA experiment trains a single model on all three temperature datasets combined, testing the hypothesis that exposure to diverse generation patterns improves cross-temperature generalization. The implementation is contained in `run_mixed_temp.py`.

The procedure loads all three temperature datasets, splits each using the document-level stratification, and concatenates the training and validation splits across temperatures. The combined training set is approximately three times larger than a single-temperature training set. After training, the model is evaluated on the test split of each temperature independently, producing per-temperature accuracy and F1 scores.

This experiment uses the `lora_r8` configuration with AraBERT across 3 seeds, yielding 3 training runs. Each run produces 3 test evaluations (one per temperature). Estimated execution time is approximately 3 hours.

### 4.14.4 Contrastive Learning with Domain Adversarial Training

The contrastive learning experiment implements a multi-task training framework inspired by DeTeCtive (Guo et al., 2024) and EAGLE (Bhattacharjee et al., 2024). The architecture extends the AraBERT + LoRA encoder with three output heads:

1. **Classification head**: Standard linear head for AI vs. Human classification, trained with weighted cross-entropy loss ($\alpha = 0.5$).
2. **Projection head**: A two-layer MLP (hidden → hidden → 128-dim) producing L2-normalized embeddings for supervised contrastive learning, trained with the SupCon loss ($\beta = 0.3$).
3. **Domain classifier head**: A two-layer MLP (hidden → 64 → 3) with gradient reversal, trained to predict the temperature source (low/medium/high) with adversarial training ($\gamma = 0.2$).

The combined loss is:

$$\mathcal{L} = 0.5 \cdot \mathcal{L}_{\text{CE}} + 0.3 \cdot \mathcal{L}_{\text{SupCon}} + 0.2 \cdot \mathcal{L}_{\text{domain\_adv}}$$

The gradient reversal layer (Ganin and Lempitsky, 2015) ensures that the encoder learns features that are useful for classification while being invariant to the temperature source. The supervised contrastive loss encourages segments with the same label (Human or AI) to have similar representations, regardless of their distortion type or generation temperature.

Training uses the `lora_r8` configuration with a learning rate of 1e-4 and weight decay of 0.1, for 5 epochs. The experiment is conducted across 3 seeds, yielding 3 training runs. Estimated execution time is approximately 3 hours.

### 4.14.5 LoRA Experiment Summary

| Experiment | Runs | Seeds | Configurations | Total |
|------------|------|-------|----------------|-------|
| Standard LoRA | 2 configs × 3 temps × 3 seeds | 3 | lora_r8, lora_r16 | 18 |
| SMART LoRA | 2 configs × 3 temps × 3 seeds | 3 | lora_r8, lora_r16 | 18 |
| Mixed-Temperature LoRA | 1 config × 3 seeds | 3 | lora_r8 | 3 |
| Contrastive + Domain Adv | 3 seeds | 3 | contrastive_eagle | 3 |
| **Total** | | | | **42** |

---

## 4.15 Crash Recovery Mechanism

Given the extended execution times of the full experiment pipeline (estimated at over 90 hours for all stages), a robust crash-recovery mechanism is essential. The mechanism is implemented in the `run_safe.py` module and is used by all experiment scripts.

### 4.15.1 Atomic State Management

The `SafeState` class maintains a JSON file in the `state/` directory that tracks completed work units. After each unit of work (e.g., one training run, one document generation, one fold in cross-validation), the experiment script calls `state.mark_completed(item_id)` followed by `state.save()`. The save operation uses an atomic write pattern:

1. Write the state data to a temporary file with a unique name (including the process ID).
2. Atomically rename the temporary file to the target state file.

This ensures that the state file is never in a partially written state, even if the process is interrupted during the write operation. On Windows, a retry loop with 0.5-second delays handles file locking issues that may occur with concurrent file access.

### 4.15.2 Progress Tracking

Each experiment maintains its own state file with a naming convention that includes the experiment identifier. For example:

- `state/tuning_arabert_camelbert-msa_low_medium_high_progress.json`
- `state/cv_arabert_medium_default_progress.json`
- `state/xai_temp_arabert_progress.json`

The state file contains:
- `completed`: A list of work unit identifiers that have been successfully processed.
- `current`: The identifier of the work unit being processed (set before starting, cleared after completion).
- `metadata`: Additional information such as the completion status and timestamp.
- `updated_at`: The timestamp of the last state update.

### 4.15.3 Resume Protocol

When an experiment script is re-executed after a crash, the `SafeState.load()` method reads the existing state file and populates the `completed` list. The main experiment loop checks each work unit against this list and skips units that have already been completed. This enables seamless resumption without duplicating work.

### 4.15.4 Result Accumulation

In addition to state tracking, experiments use the `ExperimentResult` class to accumulate results incrementally. Each completed work unit appends its results to a list, and the full result set is saved to a CSV file after each unit. This ensures that partial results are preserved even if the experiment crashes before completion.

### 4.15.5 Logging

The `log_experiment` function appends timestamped log entries to files in the `logs/` directory. Each entry records the experiment name, status (started, completed, crashed), and a message. The `atomic_run` wrapper catches exceptions, logs the error with a traceback, and re-raises the exception, providing both crash recovery and diagnostic information.

### 4.15.6 Orchestrator

The `run_all.py` orchestrator provides additional recovery capabilities:

- `--validate`: Run environment validation without executing experiments.
- `--skip-generate`: Skip the dataset generation stage if datasets already exist.
- `--from <experiment>`: Start execution from a specific experiment in the pipeline.
- `--plan`: Display the execution plan with estimated times and completion status.

The orchestrator checks for required files (e.g., dataset files must exist before tuning can begin) and reports missing dependencies, allowing the user to address issues before proceeding.

---

## 4.16 Total Experiment Count

The complete experimental suite encompasses approximately 120 training runs across all experiment categories, plus approximately 45 XAI per-checkpoint analysis files. The breakdown is as follows:

| Category | Training Runs | Key Output Files |
|----------|---------------|------------------|
| Baselines (TF-IDF + LR/SVM) | 6 evaluations + 5-fold CV | `baseline_holdout_results.csv`, `baseline_cv_results.csv` |
| Full Fine-Tuning (2 models × 3 temps × 4 configs) | 24 | `tuning_results.csv` |
| Cross-Validation (5 folds) | 5 | `cv_results_arabert_medium.csv`, `cv_summary_arabert_medium.csv` |
| Cross-Temperature Generalization (6 pairs) | 6 | `cross_temp_results_arabert.csv` |
| Multi-Seed Reproducibility (3 seeds) | 3 | `multi_seed_results_arabert.csv` |
| Error Analysis | 3 (one per temperature) | `errors_by_temp_arabert.csv` |
| XAI Temperature Comparison | 3 (one per temperature) | `xai_temperature_results_arabert.csv` |
| Cross-Model XAI | 2 models | `xai_cross_model_results.csv` |
| AOPC Analysis | 1 | `xai_aopc_results.csv` |
| XAI Stability | 1 | `xai_stability_results.csv` |
| Standard LoRA | 36 (2 configs × 3 temps × 3 seeds × 2 models) | `lora_tuning_results.csv` |
| SMART LoRA | 36 (2 configs × 3 temps × 3 seeds × 2 models) | `lora_smart_results.csv` |
| Mixed-Temperature LoRA | 6 (3 configs × 3 seeds, tested on 3 temps each) | `lora_mixed_results.csv` |
| Contrastive + Domain Adversarial | 3 (3 seeds) | `contrastive_results.csv` |
| **Total Training Runs** | **~120** | |
| XAI Per-Checkpoint Files | ~45 CSV files | `08_xai_lora_naopc/` |

The total estimated execution time for the complete experimental suite is approximately 90–100 hours on the target GPU hardware, assuming sequential execution without parallelization. The crash-recovery mechanism and incremental result saving ensure that all work is preserved across sessions, enabling the experiments to be completed over multiple execution windows.

---

## 4.17 Summary

This chapter has presented a detailed description of the experimental setup for the Arabic deepfake text detection research. The experimental pipeline comprises 11 sequentially ordered stages, supplemented by LoRA-based parameter-efficient fine-tuning experiments, covering dataset generation, hyperparameter tuning, cross-validation, explainability analysis, generalization evaluation, reproducibility assessment, and error analysis. The computing environment, software stack, model architectures, training protocols, evaluation metrics, and crash-recovery mechanisms have been fully specified. The resulting experimental framework produces approximately 120 training runs and 45 XAI analysis files, providing a comprehensive evidence base for the findings presented in subsequent chapters.
