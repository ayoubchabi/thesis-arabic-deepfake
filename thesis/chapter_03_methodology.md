## CHAPTER 3: METHODOLOGY

### 3.1 Research Design

This study adopts an empirical, experimental research design within a positivist paradigm, seeking to establish causal relationships between controlled independent variables and measurable dependent outcomes in the domain of Arabic deepfake text detection. The research employs a multi-factorial design that systematically crosses four primary independent variables—pre-trained language model architecture, text generation temperature, training hyperparameter configuration, and explainable AI (XAI) method—across a structured experimental matrix. This factorial approach enables the investigation not only of main effects attributable to each factor but also, critically, of interaction effects that emerge when factors are combined in non-trivial ways. For instance, the interaction between model architecture and generation temperature has been shown to produce asymmetric cross-temperature generalization patterns that would be invisible in a simpler two-factor design (see Chapter 4).

The research paradigm is grounded in the experimental tradition of computational linguistics, wherein hypotheses about model behavior are tested under controlled conditions with reproducible protocols. Each experimental run is defined by a unique combination of (model, temperature, hyperparameter configuration), and all runs share a common dataset, evaluation protocol, and metric suite. This design choice ensures that observed differences in performance can be attributed to the manipulated factors rather than to confounding variables such as data preprocessing, evaluation methodology, or metric computation.

The multi-factorial design is formalized as follows. Let $\mathcal{M} = \{m_1, m_2\}$ denote the set of model architectures, where $m_1$ corresponds to AraBERT v2 and $m_2$ corresponds to CamelBERT-MSA. Let $\mathcal{T} = \{t_{\text{low}}, t_{\text{med}}, t_{\text{high}}\}$ denote the set of generation temperature configurations. Let $\mathcal{C} = \{c_1, c_2, c_3, c_4\}$ denote the set of hyperparameter configurations (tuning grid entries). The full factorial design yields $|\mathcal{M}| \times |\mathcal{T}| \times |\mathcal{C}| = 2 \times 3 \times 4 = 24$ experimental conditions for the full fine-tuning experiments alone. Additional experimental dimensions—including LoRA-based parameter-efficient fine-tuning, SMART regularization, mixed-temperature training, and contrastive learning—extend this matrix further, as detailed in subsequent sections.

The dependent variables comprise a suite of classification performance metrics (accuracy, F1-score, precision, recall, AUC-ROC) evaluated at the segment level, as well as XAI-specific metrics (AOPC, feature stability, cross-method agreement) evaluated at the explanation level. The use of multiple metrics reflects the understanding that no single scalar summary captures the full picture of detector behavior, particularly under the class imbalance conditions present in the dataset (29.5% AI vs. 70.5% Human segments).

#### 3.1.1 Reproducibility and Rigor

The experimental design incorporates several measures to ensure reproducibility and statistical rigor. First, all random seeds are fixed (default seed: 42) and explicitly recorded, enabling exact replication of experimental results. Second, the dataset splitting procedure uses document-level stratified partitioning to prevent data leakage, as described in Section 3.5. Third, multi-seed evaluation (seeds 42, 123, 456) is employed to quantify the variance attributable to random initialization, ensuring that reported performance differences reflect genuine effects rather than stochastic artifacts. Fourth, five-fold cross-validation is used for in-distribution performance estimation, providing confidence intervals that account for sampling variability.

The experimental design also addresses potential threats to internal validity. Confounding variables—including data preprocessing, tokenization, evaluation protocol, and metric computation—are held constant across all experimental conditions. The only variation between conditions is the manipulated factor (model architecture, temperature, hyperparameter configuration, or XAI method), ensuring that observed differences can be causally attributed to the independent variable of interest.

#### 3.1.2 Experimental Pipeline Overview

The complete experimental pipeline follows a sequential chain of dependent experiments, where the output of each stage informs the configuration of subsequent stages. The pipeline is organized as follows:

1. **Dataset generation** (Section 3.3): Generate AI counterparts at three temperatures using Qwen 2.5 7B.
2. **Hyperparameter tuning** (Section 3.8): Train 24 model configurations (2 models × 3 temperatures × 4 hyperparameter settings) to identify optimal settings.
3. **Cross-validation** (Section 3.13): Evaluate in-distribution stability using 5-fold document-level CV on the best configuration.
4. **XAI temperature comparison** (Section 3.14): Apply LIME, SHAP, and Attention to models trained at each temperature.
5. **Cross-temperature evaluation** (Section 3.13.3): Train on one temperature, test on the others, to measure generalization.
6. **Multi-seed evaluation** (Section 3.15): Repeat key experiments with seeds {42, 123, 456} to assess variance.
7. **Error analysis** (Section 4.4): Analyze false positives and false negatives per temperature and distortion type.
8. **XAI cross-model comparison** (Section 3.14): Compare explanations between AraBERT and CamelBERT-MSA.
9. **AOPC faithfulness analysis** (Section 3.14.4): Measure explanation faithfulness across methods and temperatures.
10. **Stability analysis** (Section 3.15): Measure explanation consistency across multiple runs.

This pipeline ensures that each experiment builds upon the results of previous experiments, and that the best-performing configurations are carried forward to subsequent stages.

### 3.2 Data Collection

#### 3.2.1 Source Article Corpus

The foundational data corpus consists of 170 Arabic news articles collected from publicly accessible news outlets. Articles span five thematic domains, selected to ensure topical diversity and to prevent domain-specific overfitting in the resulting detectors. The five domains and their corresponding file counts are as follows:

| Domain | Files | Description |
|--------|-------|-------------|
| Technology | 223 | Tech news, product reviews, industry analysis |
| Politics | 293 | Political commentary, policy analysis, diplomatic reporting |
| Sports | 205 | Sports news, match reports, athlete profiles |
| Medical | 175 | Health reporting, medical research summaries, public health |
| Finance | 224 | Financial news, market analysis, economic commentary |
| **Total** | **1,120** | **Raw text segments from 170 source articles** |

The raw text files were collected through a systematic web-scraping pipeline that extracted article body text while filtering out advertisements, navigation elements, and boilerplate content. Each article was segmented into individual paragraphs or logical text units, yielding 1,120 raw text segments that serve as the base material for both the human reference corpus and the AI-generated distortion corpus.

#### 3.2.2 Data Sources and Collection Methodology

Articles were sourced from a curated list of Arabic-language news websites and online publications. The collection process followed a semi-automated pipeline: articles were first retrieved via HTTP requests, then cleaned of HTML markup, and finally segmented into paragraph-level units. Segments containing fewer than 10 words were excluded to ensure sufficient context for both human evaluation and AI generation. The minimum word threshold of 10 words ($\text{MIN\_SENTENCE\_WORDS} = 10$) was established to prevent degenerate cases where a segment is too short to contain meaningful semantic content or detectable distortion patterns.

All collected articles are in Modern Standard Arabic (MSA), also known as *al-fuṣḥā*, the formal register used in journalism, education, and official communications across the Arabic-speaking world. MSA was chosen over dialectal Arabic for two reasons: (1) it is the register in which the vast majority of Arabic NLP resources and pre-trained models are trained, ensuring maximal model compatibility; and (2) news text in MSA provides a consistent linguistic register that minimizes stylistic variation unrelated to the human-vs-AI distinction.

#### 3.2.3 Ethical Considerations

The data collection process adhered to established ethical guidelines for computational research involving web-scraped content. All articles were obtained from publicly accessible sources; no paywalled, authenticated, or otherwise restricted content was accessed. The scraping pipeline respected `robots.txt` directives and rate limits imposed by target websites. Personal information was not collected or stored; the dataset contains only article body text with no author names, bylines, or identifying metadata beyond the text content itself. The research was conducted in compliance with institutional review board (IRB) requirements for computational studies involving publicly available data.

### 3.3 Dataset Generation

#### 3.3.1 Large Language Model: Qwen 2.5 7B

The AI-generated text segments were produced using the Qwen 2.5 7B instruction-tuned model (quantized variant: `qwen2.5:7b-instruct-q4_K_M`), accessed via the Ollama local inference framework. Qwen 2.5 is a decoder-only transformer architecture developed by Alibaba Cloud, trained on a multilingual corpus with substantial Arabic coverage. The 7B-parameter variant was selected as a representative mid-capability LLM: sufficiently powerful to produce fluent, potentially misleading Arabic text, yet small enough to run locally on consumer-grade GPU hardware without requiring API-based inference.

The model was invoked through Ollama's REST API endpoint (`http://localhost:11434/api/generate`), which wraps the underlying model in a simple generate-and-return interface. This local deployment ensured reproducibility (no API version drift), privacy (no data transmitted to external servers), and cost control (no per-token API charges across the thousands of generation calls required). The Q4_K_M quantization variant was chosen as a balance between model quality and inference speed: 4-bit quantization reduces memory requirements by approximately 75% compared to full FP16 precision while preserving the model's linguistic capabilities for text generation tasks.

The Qwen 2.5 architecture builds upon the transformer decoder framework with several architectural innovations: grouped query attention (GQA) for efficient inference, SwiGLU activation functions for improved training stability, and rotary position embeddings (RoPE) for better length generalization. The instruction-tuned variant was specifically fine-tuned to follow natural language instructions, making it particularly suitable for the controlled generation task required in this study, where the model must follow specific distortion-type prompts while preserving semantic content.

#### 3.3.2 Temperature Configurations

Generation temperature ($T$) controls the entropy of the token probability distribution from which the next token is sampled. Lower temperatures concentrate probability mass on the most likely tokens (producing deterministic, formulaic text), while higher temperatures flatten the distribution (producing more diverse, creative, and potentially incoherent text). The parameter $\text{top-p}$ (nucleus sampling) further constrains sampling to the smallest set of tokens whose cumulative probability exceeds $p$. Three temperature configurations were employed, spanning a wide range of generation behaviors:

| Configuration | Temperature ($T$) | Top-p | Characterization |
|---------------|-------------------|-------|------------------|
| Low | 0.1 | 0.5 | Highly deterministic; near-greedy sampling |
| Medium | 0.7 | 0.9 | Balanced; default Qwen setting |
| High | 1.5 | 1.0 | Highly random; maximum entropy |

**Low temperature ($T = 0.1$, $\text{top-p} = 0.5$):** At this setting, the model assigns overwhelmingly high probability to the single most likely next token, resulting in text that is formulaic, repetitive, and closely mirrors the statistical regularities of the training corpus. This configuration produces AI text that is most likely to resemble high-quality human journalism, making it the hardest case for detection systems.

**Medium temperature ($T = 0.7$, $\text{top-p} = 0.9$):** This represents the default sampling configuration for Qwen 2.5 instruction-tuned models. It balances determinism and diversity, producing fluent text with occasional lexical variation. This serves as the baseline condition against which the extreme configurations are compared.

**High temperature ($T = 1.5$, $\text{top-p} = 1.0$):** At this setting, the probability distribution is substantially flattened, and the model samples from a much wider set of tokens. The resulting text exhibits higher perplexity, more unusual word choices, and occasionally syntactically or semantically aberrant constructions. This configuration represents the most detectable form of AI-generated text, as the model's "fingerprint" is most pronounced.

#### 3.3.3 Generation Process

For each of the 1,120 raw text segments, the Qwen 2.5 model was prompted to generate an AI counterpart at each of the three temperature configurations. The generation prompt was designed to elicit text that preserves the semantic content and approximate length of the original human segment while introducing one of seven predefined distortion types (detailed in Section 3.4). The prompt template included explicit instructions specifying the distortion type to be introduced, the target language (Arabic), and constraints on length and register.

Each generation call returned a single AI-generated segment paired with its human-authored original. The resulting dataset thus consists of paired (human, AI) segments at each temperature, with each AI segment annotated with its distortion type. The generation process yielded three complete datasets, one per temperature configuration, each containing 8,019 segments.

#### 3.3.4 Quality Control

Quality control was implemented at multiple stages. First, all generated segments were filtered to remove degenerate outputs (empty responses, responses in non-Arabic languages, or segments shorter than the 10-word minimum). Second, a manual review of a random 5% sample was conducted to verify that the generated text was fluent, topical, and exhibited the intended distortion type. Third, automated checks verified that each AI segment was semantically distinct from its human original (to prevent near-verbatim copying at low temperature) while maintaining topical relevance.

#### 3.3.5 Generation Prompt Design

The generation prompts were carefully designed to elicit controlled, distortion-specific AI text. Each prompt included three components: (1) the original human text segment as context; (2) an explicit instruction specifying the distortion type to be introduced; and (3) constraints on the output format (Arabic language, approximate length matching the original, news-style register). The prompt template was iteratively refined through preliminary experiments to ensure that the model consistently produced the intended distortion type without degenerating into off-topic or incoherent output.

The prompt engineering process revealed important model-specific behaviors. At low temperature ($T = 0.1$), the Qwen 2.5 model adhered closely to the prompt instructions, producing text that faithfully implemented the requested distortion while maintaining topical relevance. At medium temperature ($T = 0.7$), the model exhibited more creative latitude, occasionally introducing additional distortions beyond those specified. At high temperature ($T = 1.5$), the model sometimes failed to follow the distortion instruction precisely, producing text that exhibited multiple distortion types simultaneously or deviated from the intended distortion pattern.

#### 3.3.6 Temporal and Computational Considerations

The dataset generation process was computationally intensive, requiring approximately 20 hours of inference time to generate all three temperature datasets. Each of the 1,120 raw segments required three separate generation calls (one per temperature), resulting in 3,360 total generation calls. The Ollama framework managed GPU memory allocation and request queuing, ensuring stable inference throughout the generation process. Generation was performed in batches of 10 segments to balance throughput and memory stability, with periodic quality checks to detect and address any generation anomalies.

### 3.4 Distortion Taxonomy

The AI-generated text segments were annotated with one of seven distortion types, forming a structured taxonomy of AI-introduced textual aberrations. Each distortion type represents a distinct category of semantic or pragmatic deviation that a human reader might notice but that a detection system must learn to identify computationally. The seven types are defined as follows.

#### 3.4.1 Fabrication

**Definition:** The invention of facts, statistics, sources, or events that have no basis in the original source text or in verifiable reality. Fabrication is the most semantically severe distortion type, as it introduces entirely false information.

**Linguistic characteristics:** Fabricated content often includes specific numerical claims (percentages, dates, quantities), citations to non-existent studies or institutions, and assertions presented with a tone of authoritative confidence. The fabrications are designed to be plausible—they fit the topic and register of the original text—but are factually ungrounded.

**Example:** "دراسة أظهرت أن 73% من السكان يعانون من نقص في فيتامين د" ("A study showed that 73% of the population suffers from vitamin D deficiency"). This statement invents a specific statistic (73%) and attributes it to an unspecified study, creating a false sense of empirical grounding.

**Detection difficulty:** Fabrication is generally detectable at high temperature, where the model's tendency to produce unusual token sequences makes the fabricated content linguistically marked. At low temperature, however, fabricated statistics and citations can be nearly indistinguishable from genuine reporting.

#### 3.4.2 Exaggeration

**Definition:** The overstatement or embellishment of claims, importance, or significance beyond what is supported by the source material. Unlike fabrication, exaggeration operates on real or plausible claims but distorts their magnitude or implications.

**Linguistic characteristics:** Exaggeration manifests through hyperbolic adjectives ("الأكثر أهمية في التاريخ" — "the most important in history"), superlative constructions, and amplifying modifiers that inflate the significance of otherwise mundane observations.

**Example:** "الثورة الأكثر أهمية في التاريخ" ("The most important revolution in history"). This hyperbolic phrasing elevates a specific event to unprecedented historical significance without justification.

**Detection difficulty:** Exaggeration is context-dependent; what constitutes exaggeration in one context may be accurate in another. This ambiguity makes it a challenging distortion type for automated detection, particularly at medium temperature where the model produces fluent but subtly inflated claims.

#### 3.4.3 False Attribution

**Definition:** The assignment of claims, findings, or statements to incorrect, fabricated, or non-existent sources. False attribution differs from fabrication in that it specifically targets the source or origin of information, rather than the information itself.

**Linguistic characteristics:** False attribution typically involves explicit source citations ("وفقاً لبحث من جامعة هارفرد..." — "According to a study from Harvard University..."), named institutions, or attributed quotes. The attributed source may be entirely fabricated, or a real entity may be credited with a claim it never made.

**Example:** "وفقاً لبحث من جامعة هارفرد، أظهرت النتائج أن..." ("According to a study from Harvard University, the results showed that..."). This statement fabricates an institutional source for a claim, lending it false authority.

**Detection difficulty:** False attribution is particularly challenging because the attributed source may be real (Harvard University exists) but the specific claim is fabricated. Detection requires not just source verification but claim-source alignment checking, which is beyond the scope of most text-level detection systems.

#### 3.4.4 Transition Overuse

**Definition:** The excessive or formulaic use of connective phrases, transitional expressions, and discourse markers that create an overly structured, template-like text flow. This distortion type targets the pragmatic and rhetorical dimension of text rather than its semantic content.

**Linguistic characteristics:** Transition overuse manifests through dense clusters of connective phrases such as "وبالتالي" (therefore), "ومن ثم" (subsequently), "وفي هذا السياق" (in this context), "علاوة على ذلك" (in addition), and "من ناحية أخرى" (on the other hand). Human writers use these phrases judiciously; their excessive deployment creates a robotic, formulaic rhythm.

**Example:** "وبالتالي، ومن ثم، وفي هذا السياق، يبدو rằng..." ("Therefore, subsequently, in this context, it seems that..."). The stringing of multiple transition phrases in a single sentence is a hallmark of AI-generated text, particularly at lower temperatures where the model follows learned rhetorical patterns.

**Detection difficulty:** Transition overuse is one of the most detectable distortion types, particularly at high temperature where the model's reliance on formulaic patterns becomes more pronounced. However, at low temperature, the overuse may be subtle enough to blend with legitimate journalistic style.

#### 3.4.5 Formal Intro

**Definition:** The use of formulaic, generic, or boilerplate openings that add no substantive content but serve as rhetorical padding. Formal intros are structurally similar to transition overuse but specifically target the opening sentences of paragraphs or sections.

**Linguistic characteristics:** Formal intros include phrases such as "في إطار هذا السياق المهم..." (In the context of this important context...), "من الضروري الإشارة إلى..." (It is necessary to note that...), and "لا شك أن..." (There is no doubt that...). These openings are semantically empty—they advance no argument and convey no information—but they create an appearance of formal, structured writing.

**Example:** "في إطار هذا السياق المهم، يجدر بنا أن نسلط الضوء على..." (In the context of this important context, we must shed light on...). This opening is a template that could precede virtually any topic, indicating that the model is generating text based on structural patterns rather than content-specific reasoning.

**Detection difficulty:** Formal intros are generally easy to detect because they exhibit high lexical overlap with a finite set of template phrases. They are, however, also common in legitimate Arabic journalistic writing, which can produce false positives.

#### 3.4.6 Misleading Simplification

**Definition:** The reduction of complex, nuanced topics to oversimplified claims that strip away important qualifications, caveats, or context. Unlike fabrication, misleading simplification may start from a factual basis but distorts through omission and oversimplification.

**Linguistic characteristics:** Misleading simplification replaces hedged, qualified statements with categorical assertions. Complex medical findings become simple prescriptions; nuanced policy positions become binary stances; probabilistic outcomes become certainties.

**Example:** A nuanced medical finding about a drug's partial efficacy in a specific subpopulation is reduced to: "هذا الدواء فعال لجميع المرضى" ("This drug is effective for all patients"). The oversimplification strips away the population-specificity, the probabilistic nature of the finding, and the original study's caveats.

**Detection difficulty:** Misleading simplification is the most challenging distortion type for automated detection. At medium temperature, the model produces fluent, plausible simplifications that are linguistically indistinguishable from genuine journalistic summarization. Empirical results confirm this: misleading simplification exhibits a non-monotonic detectability pattern, with F1 dropping at medium temperature before recovering at high temperature (see Section 4.2).

#### 3.4.7 False Causation

**Definition:** The establishment of incorrect, unsupported, or spurious causal relationships between events, actions, or conditions. False causation creates the impression of a causal link where none exists, or misrepresents the direction, mechanism, or certainty of a causal relationship.

**Linguistic characteristics:** False causation typically employs causal connectives such as "بسبب" (because of), "نتيجة لـ" (as a result of), "أدى إلى" (led to), and "بفعل" (due to). The causal claims are often plausible on the surface—they connect related topics—but the specific causal mechanism asserted is false or unsupported.

**Example:** "بسبب تناول هذا الطعام، أصاب بالمرض" ("Because of eating this food, he became ill"). This statement asserts a direct causal link between food consumption and illness without evidence, conflating temporal sequence with causation.

**Detection difficulty:** False causation is generally detectable at high temperature, where the model's tendency to produce unusual causal narratives makes the distortion linguistically marked. At low temperature, however, plausible causal chains can be difficult to distinguish from genuine causal reasoning.

### 3.5 Dataset Statistics

#### 3.5.1 Segment Counts and Class Distribution

Each of the three temperature datasets (low, medium, high) contains exactly 8,019 segments, ensuring perfect alignment across temperature conditions. The class distribution is consistent across all three temperatures:

| Class | Count | Percentage |
|-------|-------|------------|
| Human | 5,651 | 70.5% |
| AI | 2,368 | 29.5% |
| **Total** | **8,019** | **100%** |

The 29.5% AI ratio reflects the experimental design: each of the 1,120 raw human segments was paired with AI-generated counterparts, but the AI segments undergo additional filtering (length, quality, language) that reduces the final count. The resulting class imbalance (approximately 1:2.4 AI-to-Human ratio) is moderate and representative of real-world deployment scenarios where AI-generated text is a minority class.

#### 3.5.2 Document-Level Splitting

To prevent data leakage between training, validation, and test sets, all splits are performed at the document level rather than at the segment level. Since multiple segments may originate from the same source document, segment-level splitting would allow the model to learn document-specific patterns (vocabulary, style, topic) that are shared between train and test segments, artificially inflating performance metrics.

The split ratios are 70% training, 15% validation, and 15% test:

| Split | Percentage | Approximate Segments |
|-------|------------|----------------------|
| Training | 70% | 5,613 |
| Validation | 15% | 1,203 |
| Test | 15% | 1,203 |

Documents are assigned to splits using stratified sampling based on their AI ratio. This ensures that each split maintains approximately the same class balance as the full dataset, preventing scenarios where one split is disproportionately skewed toward one class. The stratification is performed by first computing the AI ratio for each document (the proportion of AI-generated segments within that document), then using this ratio as the stratification variable in a scikit-learn `StratifiedShuffleSplit` procedure.

#### 3.5.3 Segment Length Distribution

The segment length distribution across the dataset is summarized as follows:

| Statistic | Value |
|-----------|-------|
| Mean length (tokens) | 42.3 |
| Median length (tokens) | 38 |
| Minimum length (tokens) | 10 |
| Maximum length (tokens) | 128 |
| Standard deviation | 18.7 |

The maximum length of 128 tokens corresponds to the model's input sequence length limit; segments exceeding this length during tokenization are truncated from the middle, preserving the beginning and end of the segment. The relatively compact segment length distribution (most segments between 20 and 60 tokens) reflects the paragraph-level segmentation of the source articles, ensuring that each segment represents a coherent, self-contained unit of text.

#### 3.5.3 Leakage Prevention

No document appears in more than one split. This is enforced programmatically: after the document-level assignment, a verification step confirms that the intersection of document IDs across splits is empty. This strict separation ensures that test-set performance reflects the model's ability to generalize to genuinely unseen documents, rather than its ability to memorize document-specific patterns.

### 3.6 Model Architectures

#### 3.6.1 AraBERT v2

AraBERT v2 (`aubmindlab/bert-base-arabertv2`) is a BERT-based pre-trained language model specifically designed for Arabic natural language processing. Developed by the Auburn University Mindlab, AraBERT v2 addresses the unique challenges of Arabic text, including its right-to-left script, rich morphological inflection, and the prevalence of diacritics and elongation marks.

**Architecture:** AraBERT v2 follows the BERT-base architecture: a 12-layer bidirectional transformer encoder with 12 attention heads per layer, a hidden dimension of 768, and a feed-forward intermediate dimension of 3,072. The total parameter count is approximately 135 million.

**Pre-training:** AraBERT v2 was pre-trained on a large-scale Arabic text corpus using the masked language modeling (MLM) objective, wherein 15% of input tokens are randomly masked and the model learns to predict them from context. This pre-training objective imbues the model with deep knowledge of Arabic syntax, semantics, and world knowledge, which serves as a strong initialization for downstream classification tasks.

**Tokenizer:** AraBERT v2 employs an Arabic-aware tokenizer based on the WordPiece algorithm, extended with rules for handling Arabic-specific phenomena such as clitic attachment, the definite article "ال" (al-), and common Arabic prefixes and suffixes. The tokenizer vocabulary contains approximately 64,000 subword units. Input sequences are padded or truncated to a maximum length of 128 tokens ($\text{MAX\_LEN} = 128$), a choice informed by the observation that the majority of Arabic news paragraphs fall within this length range.

**Suitability for deepfake detection:** AraBERT's pre-training on Arabic text provides a strong inductive bias for detecting subtle linguistic anomalies in Arabic. Its bidirectional attention mechanism allows it to capture long-range dependencies and contextual inconsistencies that are characteristic of AI-generated text, particularly fabrication and false causation distortion types. The model's 135 million parameters encode rich representations of Arabic syntax, semantics, and discourse structure, enabling it to detect subtle deviations from human writing patterns that simpler models would miss.

**Input representation:** Each input segment is tokenized into subword tokens, prepended with a `[CLS]` token, and appended with a `[SEP]` token. The maximum sequence length is 128 tokens; segments exceeding this length are truncated from the middle (preserving the beginning and end of the segment), while shorter segments are padded with `[PAD]` tokens. An attention mask is constructed to distinguish real tokens from padding, and a token type ID vector (all zeros for single-segment input) is provided for compatibility with the BERT interface.

**Classification head:** A dropout layer ($p = 0.1$) is applied to the `[CLS]` token's hidden state, followed by a linear projection layer mapping from the 768-dimensional hidden space to the 2-dimensional output space (Human, AI). The output logits are passed through a softmax function to obtain class probabilities:

#### 3.6.2 CamelBERT-MSA

CamelBERT-MSA (`CAMeL-Lab/bert-base-arabic-camelbert-mix`) is another BERT-based pre-trained language model for Arabic, developed by the CAMeL Lab at New York University Abu Dhabi. CamelBERT-MSA is specifically trained on Mixed Standard Arabic (MSA) data, making it well-suited for the news-domain text used in this study.

**Architecture:** CamelBERT-MSA also follows the BERT-base architecture, but with a slightly different parameterization: 12 transformer layers, 12 attention heads, a hidden dimension of 768, and a feed-forward intermediate dimension of 3,072. The total parameter count is approximately 108 million, somewhat smaller than AraBERT v2 due to differences in vocabulary size and pre-training configuration.

**Pre-training:** CamelBERT-MSA was pre-trained on a curated corpus of Mixed Standard Arabic text, which includes news articles, Wikipedia entries, and other formal Arabic sources. The pre-training objectives include both masked language modeling and next sentence prediction, following the standard BERT pre-training recipe.

**Comparison with AraBERT:** While both models share the fundamental BERT architecture, they differ in their pre-training data and tokenizer design. AraBERT v2 uses a larger vocabulary and was trained on a more diverse Arabic corpus, while CamelBERT-MSA was specifically optimized for MSA text. Empirical comparisons in this study consistently show AraBERT v2 outperforming CamelBERT-MSA by 1.0–2.5 F1 points across all experimental conditions, suggesting that AraBERT v2's broader pre-training provides a slight advantage for the deepfake detection task. However, both models exhibit qualitatively similar behavior across temperature conditions and distortion types, indicating that the observed phenomena (e.g., asymmetric cross-temperature generalization) are not artifacts of a specific model architecture.

**Architectural comparison:** Despite sharing the same fundamental BERT-base architecture (12 layers, 12 attention heads, 768 hidden dimension), AraBERT v2 and CamelBERT-MSA differ in their pre-training corpora and tokenization strategies. AraBERT v2 was pre-training on approximately 77 GB of Arabic text from diverse sources including news, Wikipedia, and Arabic Gigaword, using a vocabulary of 64,000 subword units. CamelBERT-MSA was pre-trained on a curated MSA corpus of approximately 55 GB, with a vocabulary of 64,000 subword units optimized for formal Arabic text. The larger and more diverse AraBERT v2 pre-training corpus likely contributes to its consistently superior performance, as the model has been exposed to a wider range of Arabic linguistic phenomena during pre-training.

**Computational considerations:** Both models have similar computational profiles during inference, with approximately 135M (AraBERT) and 108M (CamelBERT) parameters requiring forward-pass computation. The inference time per segment is approximately 5–10 milliseconds on an NVIDIA GPU, enabling rapid evaluation across the 1,203-segment test set. The slight size difference between the models has minimal impact on practical inference speed, making the choice between them primarily a question of empirical performance rather than computational efficiency.

### 3.7 Training Protocol

#### 3.7.1 Fine-Tuning Procedure

All Transformer-based models were fine-tuned using the HuggingFace `Trainer` API, which provides a standardized interface for training, evaluation, and checkpoint management. The fine-tuning procedure follows a consistent protocol across all experimental conditions, with the following hyperparameters:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Optimizer | AdamW | Standard for Transformer fine-tuning; decouples weight decay from gradient updates |
| Learning rate | $2 \times 10^{-5}$ | Conservative default that avoids catastrophic forgetting of pre-trained representations |
| Weight decay | 0.01 | Mild L2 regularization to prevent overfitting |
| Dropout | 0.1 | Standard dropout rate for BERT-family models |
| Batch size (train) | 16 | Limited by GPU memory; gradient accumulation not employed |
| Batch size (eval) | 32 | Larger batch for faster evaluation; no gradient computation |
| Epochs | 10 | Sufficient for convergence on this dataset size |
| Early stopping patience | 3 | Halts training if validation loss does not improve for 3 consecutive epochs |
| Warmup ratio | 0.1 | Linear warmup over 10% of training steps to stabilize early optimization |
| Max sequence length | 128 tokens | Covers the majority of Arabic news paragraphs |
| Logging steps | 50 | Frequent checkpointing for crash recovery |

#### 3.7.2 Loss Function

The training objective is weighted cross-entropy loss, which addresses the class imbalance in the dataset. Given a batch of $N$ segments $\{(x_i, y_i)\}_{i=1}^{N}$ where $y_i \in \{0, 1\}$ (Human, AI), the weighted cross-entropy loss is computed as:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \left[ w_{y_i} \cdot y_i \log \hat{y}_i + w_{1-y_i} \cdot (1 - y_i) \log (1 - \hat{y}_i) \right]$$

where $\hat{y}_i$ is the model's predicted probability for the AI class, and $w_c$ is the weight assigned to class $c$, computed as the inverse of the class frequency:

$$w_c = \frac{|\mathcal{D}|}{|\{i : y_i = c\}|}$$

For this dataset, $w_{\text{AI}} \approx 3.39$ and $w_{\text{Human}} \approx 1.42$, ensuring that the minority AI class contributes proportionally more to the gradient signal during training.

#### 3.7.3 Hardware and Training Environment

All experiments were conducted on NVIDIA GPU hardware using mixed-precision training (FP16) to accelerate computation while maintaining numerical stability. Mixed-precision training uses half-precision floating-point numbers for forward and backward passes while maintaining a master copy of weights in full precision, achieving near-FP32 accuracy with substantially reduced memory footprint and computation time.

The training environment was managed through a structured pipeline with crash-recovery capabilities. Each experiment saves progress atomically after each unit of work (one model configuration), enabling automatic resumption in the event of hardware failure or power interruption. This design choice was motivated by the total computational budget of the experimental matrix: 24 full fine-tuning runs plus additional LoRA, SMART, mixed-temperature, and contrastive experiments, requiring approximately 36+ hours of GPU time.

#### 3.7.4 Training Dynamics and Convergence

The training dynamics were monitored through loss curves plotted at 50-step intervals. In a typical training run, the training loss decreases rapidly in the first 1–2 epochs as the model adapts from its pre-trained initialization to the deepfake detection task, followed by a slower convergence phase in epochs 3–7. Early stopping (patience = 3 epochs) typically activates between epochs 6 and 9, indicating that the model has converged to a local minimum on the validation set.

The gap between training loss and validation loss serves as a diagnostic indicator of overfitting. In the default configuration, this gap is relatively small (typically < 0.1 in absolute loss), suggesting that the pre-trained representations provide sufficient regularization. In contrast, configurations with higher learning rates or lower regularization show larger gaps, motivating the exploration of LoRA and SMART regularization as overfitting mitigation strategies.

#### 3.7.5 Model Selection and Checkpointing

For each experimental run, the model checkpoint with the highest validation F1 score is selected as the final model. This selection criterion is preferred over validation accuracy because F1 better accounts for the class imbalance in the dataset. The selected checkpoint is then evaluated on the held-out test set, and all reported metrics refer to test-set performance unless otherwise specified. This model selection procedure ensures that reported performance reflects the model's generalization ability rather than its performance on the validation set used for early stopping.

### 3.8 Hyperparameter Tuning Grid

To systematically investigate the effects of training hyperparameters on detector performance, a tuning grid of four configurations was defined. Each configuration represents a distinct point in the hyperparameter space, varying learning rate, weight decay, dropout rate, and the number of frozen transformer layers:

| Configuration | Learning Rate | Weight Decay | Dropout | Frozen Layers | Design Rationale |
|---------------|---------------|--------------|---------|---------------|------------------|
| `default` | $2 \times 10^{-5}$ | 0.01 | 0.1 | 0 | Baseline; standard BERT fine-tuning |
| `lower_lr` | $1 \times 10^{-5}$ | 0.01 | 0.1 | 0 | Slower learning to preserve pre-trained features |
| `strong_reg` | $2 \times 10^{-5}$ | 0.1 | 0.3 | 0 | Aggressive regularization to combat overfitting |
| `best_reg` | $1 \times 10^{-5}$ | 0.1 | 0.3 | 2 | Combined low LR + strong reg + partial freezing |

The `default` configuration represents the standard approach to BERT fine-tuning as established in the literature (Devlin et al., 2019). The `lower_lr` configuration reduces the learning rate by a factor of two, which slows the rate at which pre-trained representations are overwritten by task-specific features. The `strong_reg` configuration increases both weight decay (from 0.01 to 0.1) and dropout (from 0.1 to 0.3), imposing stronger constraints on model complexity. The `best_reg` configuration combines the lower learning rate with strong regularization and additionally freezes the first two transformer layers, preventing any gradient-based modification of the lowest-level feature extractors. This progressive freezing strategy is motivated by the observation that lower transformer layers learn general linguistic features (syntax, morphology) that are task-agnostic and should be preserved during fine-tuning.

The total experimental matrix for full fine-tuning is thus: 2 models $\times$ 3 temperatures $\times$ 4 configurations = 24 experimental runs.

### 3.9 LoRA Configuration

#### 3.9.1 Low-Rank Adaptation (LoRA)

Low-Rank Adaptation (LoRA; Hu et al., 2022) is a parameter-efficient fine-tuning method that freezes the pre-trained model weights and injects trainable low-rank decomposition matrices into each layer of the transformer. Instead of updating all parameters $\mathbf{W} \in \mathbb{R}^{d \times k}$, LoRA constrains the weight update to a low-rank form:

$$\mathbf{W}' = \mathbf{W} + \mathbf{B}\mathbf{A}$$

where $\mathbf{B} \in \mathbb{R}^{d \times r}$ and $\mathbf{A} \in \mathbb{R}^{r \times k}$ are trainable matrices with rank $r \ll \min(d, k)$. During training, $\mathbf{W}$ is frozen and only $\mathbf{A}$ and $\mathbf{B}$ are updated via gradient descent. At inference time, the adapted weights $\mathbf{W}'$ can be merged into the original weights, incurring no additional latency.

#### 3.9.2 LoRA Hyperparameters

Two LoRA rank configurations were evaluated:

| Rank ($r$) | Alpha ($\alpha$) | Dropout | Trainable Parameters | % of Total |
|------------|-------------------|---------|----------------------|------------|
| 8 | 16 | 0.1 | 296,450 | 0.22% |
| 16 | 32 | 0.1 | 591,362 | 0.44% |

The LoRA alpha parameter controls the scaling of the low-rank update and is set to $\alpha = 2r$ in both configurations. This scaling ensures that the magnitude of the LoRA update is proportional to the rank, preventing the adaptation from dominating the pre-trained representations at higher ranks.

The total number of trainable parameters in the LoRA configurations is strikingly small compared to full fine-tuning: 296,450 (0.22% of total) for $r = 8$ and 591,362 (0.44%) for $r = 16$. This parameter efficiency has two practical implications: (1) LoRA training is substantially faster than full fine-tuning, as only a tiny fraction of parameters require gradient computation and storage; and (2) LoRA reduces the risk of overfitting, as the model's capacity for memorization is constrained by the low-rank structure.

#### 3.9.3 LoRA Target Modules

LoRA adapters were applied to the query ($\mathbf{W}_Q$) and value ($\mathbf{W}_V$) projection matrices in each transformer attention layer, following the recommendation of Hu et al. (2022) that targeting these projections yields the best performance-to-parameter ratio. The key ($\mathbf{W}_K$) and output ($\mathbf{W}_O$) projections were left unadapted, reducing the total number of LoRA parameters while preserving adaptation quality.

#### 3.9.4 LoRA Implementation Details

The LoRA implementation follows the parameter-efficient fine-tuning paradigm, where the pre-trained model weights are frozen and only the low-rank decomposition matrices are updated during training. This approach offers several practical advantages: (1) reduced GPU memory requirements, as gradient states are maintained only for the LoRA parameters; (2) faster training, as the frozen base model requires fewer backward-pass computations; and (3) easier model management, as a single base model can be paired with multiple LoRA adapters for different tasks or temperatures.

The initialization of the LoRA matrices $\mathbf{A}$ and $\mathbf{B}$ follows the strategy proposed by Hu et al. (2022): matrix $\mathbf{A}$ is initialized with Kaiming uniform initialization, while matrix $\mathbf{B}$ is initialized to zero. This initialization ensures that the LoRA update $\mathbf{B}\mathbf{A}$ starts at zero, meaning the fine-tuned model initially behaves identically to the pre-trained model. As training progresses, the LoRA matrices gradually learn task-specific adjustments, enabling a smooth transition from pre-trained to fine-tuned representations.

The learning rate for LoRA parameters was set to $3 \times 10^{-4}$, which is an order of magnitude higher than the learning rate used for full fine-tuning ($2 \times 10^{-5}$). This higher learning rate compensates for the reduced number of trainable parameters, ensuring that the LoRA adaptation proceeds at a comparable rate to full fine-tuning. The weight decay was set to 0.01, matching the full fine-tuning configuration.

### 3.10 SMART Regularization

#### 3.10.1 Smoothness-Inducing Adversarial Regularization

SMART (Smoothness-inducing Adversarial Regularization of Text classifiers; Jiang et al., 2020) augments the standard training loss with an adversarial regularization term that encourages the model's predictions to be locally smooth—that is, invariant to small perturbations in the input embedding space. The SMART loss is defined as:

$$\mathcal{L}_{\text{SMART}} = \mathcal{L}_{\text{CE}} + \lambda \cdot \mathcal{R}_{\text{smooth}}$$

where $\mathcal{L}_{\text{CE}}$ is the standard cross-entropy loss, $\lambda$ is the regularization strength, and $\mathcal{R}_{\text{smooth}}$ is the smoothness penalty.

#### 3.10.2 Adversarial Perturbation

The smoothness penalty is computed by first generating an adversarial perturbation $\boldsymbol{\delta}$ in the embedding space. Given an input embedding $\mathbf{x}$ and its label $y$, the perturbation is:

$$\boldsymbol{\delta} = \epsilon \cdot \text{sign}\left(\nabla_{\mathbf{x}} \mathcal{L}(\mathbf{x}, y)\right)$$

where $\epsilon$ controls the magnitude of the perturbation and $\text{sign}(\cdot)$ denotes the element-wise sign function. This formulation follows the Fast Gradient Method (FGM) of Madry et al. (2018), which finds the worst-case perturbation within an $\ell_\infty$ ball of radius $\epsilon$.

#### 3.10.3 Smoothness Constraint

The smoothness penalty then measures the sensitivity of the model's predictions to this adversarial perturbation:

$$\mathcal{R}_{\text{smooth}} = \mathbb{E}\left[\left\| f(\mathbf{x} + \boldsymbol{\delta}) - f(\mathbf{x}) \right\|^2\right]$$

where $f(\mathbf{x})$ denotes the model's output distribution over classes for input $\mathbf{x}$. This penalty encourages the model to produce similar predictions for $\mathbf{x}$ and its adversarially perturbed version $\mathbf{x} + \boldsymbol{\delta}$, thereby learning smoother, more generalizable decision boundaries.

#### 3.10.4 SMART Configuration

In this study, SMART was applied with the following configuration:

| Parameter | Value |
|-----------|-------|
| $\lambda$ (regularization strength) | 0.1 |
| $\epsilon$ (perturbation magnitude) | 1.0 |
| Perturbation method | FGM (Fast Gradient Method) |
| Perturbation space | Embedding layer |

The regularization strength $\lambda = 0.1$ was selected through preliminary experiments on the validation set, balancing the trade-off between smoothness (which improves generalization) and fidelity to the original loss signal (which ensures convergence).

#### 3.10.5 Benefits for Generalization

SMART regularization provides several benefits for the deepfake detection task. First, it reduces the model's sensitivity to superficial lexical variations that are not indicative of AI-generated text, such as minor paraphrasing or synonym substitution. Second, it encourages the model to learn more robust, feature-level representations of the human-vs-AI distinction, rather than relying on brittle surface patterns. Third, adversarial training has been shown to improve calibration (the alignment between predicted probabilities and empirical accuracy), which is important for downstream XAI analysis where probability estimates are used to compute feature attributions.

### 3.11 Mixed-Temperature Training

#### 3.11.1 Motivation

The cross-temperature generalization experiments (Section 4.1) reveal that detectors trained on a single temperature configuration exhibit significant performance degradation when evaluated on text generated at a different temperature. This motivates the construction of a mixed-temperature training paradigm, where a single model is trained on a concatenated dataset comprising segments from all three temperature configurations.

#### 3.11.2 Dataset Construction

The mixed-temperature dataset is constructed by concatenating the training splits from the low, medium, and high temperature datasets:

$$\mathcal{D}_{\text{mixed}} = \mathcal{D}_{\text{low}}^{\text{train}} \cup \mathcal{D}_{\text{med}}^{\text{train}} \cup \mathcal{D}_{\text{high}}^{\text{train}}$$

Each segment retains its original label (Human or AI) and temperature annotation. The resulting dataset contains approximately $3 \times 5{,}613 = 16{,}839$ training segments, representing a three-fold increase in training data volume compared to single-temperature training.

#### 3.11.3 Training Procedure

The mixed-temperature model is trained using the same hyperparameters as the single-temperature models (Section 3.7), with the exception that the training set is the union of all three temperature splits. At evaluation time, the model is tested on each temperature's test set independently, yielding three performance measurements per model.

#### 3.11.4 Trade-off: Peak Performance vs. Coverage

Mixed-temperature training embodies a fundamental trade-off between peak in-distribution performance and cross-temperature coverage. By training on a more diverse dataset, the model learns more generalizable features that transfer across temperatures, but at the cost of reduced specialization for any single temperature. Preliminary results (see Chapter 4) suggest that mixed-temperature LoRA training recovers F1 $\geq$ 0.84 on all three held-out temperatures, but sacrifices approximately 5 F1 points compared to single-temperature in-distribution performance. This trade-off is a central finding of the study, with direct implications for deployment strategies.

#### 3.11.5 Theoretical Justification

The mixed-temperature training approach is motivated by the theoretical understanding that model generalization is related to the diversity of the training distribution. A model trained on a single temperature learns features that are specific to that temperature's token probability distribution, which may not transfer to other temperatures where different token patterns are present. By exposing the model to multiple temperatures during training, the model is forced to learn features that are invariant to temperature-specific variations and instead capture the fundamental linguistic properties that distinguish human from AI text regardless of the generation parameters. This invariance is analogous to domain adaptation in transfer learning, where a model trained on multiple source domains learns domain-invariant features that generalize to unseen target domains.

#### 3.11.6 Mixed-Temperature Training with LoRA

The mixed-temperature training experiments primarily use LoRA (Section 3.9) rather than full fine-tuning, for two reasons: (1) the three-fold increase in training data volume significantly extends training time, making parameter-efficient fine-tuning essential for practical feasibility; and (2) LoRA's regularization effect (constraining the adaptation to a low-rank subspace) may benefit mixed-temperature training by preventing the model from overfitting to temperature-specific patterns in the larger, more diverse dataset.

### 3.12 Contrastive Learning

#### 3.12.1 Contrastive Objective

In addition to the standard supervised fine-tuning paradigm, this study explores a contrastive learning approach for the deepfake detection task. The contrastive objective, implemented as the `eagle_detect` variant, learns representations that maximize the separation between human and AI text in the embedding space, rather than directly optimizing for classification accuracy.

The contrastive loss function used is the NT-Xent (Normalized Temperature-scaled Cross-Entropy) loss:

$$\mathcal{L}_{\text{contrastive}} = -\log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_j) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(\mathbf{z}_i, \mathbf{z}_k) / \tau)}$$

where $\mathbf{z}_i$ and $\mathbf{z}_j$ are the learned representations of a positive pair (segments with the same label), $\tau$ is the temperature parameter controlling the sharpness of the distribution, and $N$ is the batch size. Negative pairs are formed by pairing segments with different labels (Human vs. AI).

#### 3.12.2 Configuration

| Parameter | Value |
|-----------|-------|
| Temperature ($\tau$) | 0.07 |
| Batch size | 256 |
| Positive pair | Same-class segments |
| Negative pair | Different-class segments |

The contrastive temperature $\tau = 0.07$ follows the recommendation of Chen et al. (2020) for instance discrimination tasks. The large batch size of 256 ensures sufficient negative samples for effective contrastive learning.

#### 3.12.3 Representation Learning

The contrastive approach learns a representation space where human text and AI text are well-separated, without relying on explicit class labels during the contrastive pre-training phase. This representation can then be used for downstream classification by adding a simple linear classifier on top of the learned embeddings. The contrastive approach is hypothesized to be more robust to distribution shift than standard supervised learning, as it learns features that are invariant to surface-level variations (temperature, domain) while being discriminative of the human-vs-AI distinction.

#### 3.12.4 Data Augmentation for Contrastive Learning

The contrastive learning pipeline employs data augmentation to create positive pairs that are semantically similar but lexically diverse. Two augmentation strategies were employed: (1) back-translation augmentation, where Arabic segments are translated to English and back to Arabic using a commercial machine translation API, producing paraphrased versions that preserve semantic content; and (2) synonym replacement augmentation, where content words are randomly replaced with their synonyms from an Arabic WordNet, preserving the syntactic structure while introducing lexical variation. These augmentations ensure that the contrastive model learns representations that are invariant to surface-level paraphrasing while being sensitive to the deeper linguistic patterns that distinguish human from AI text.

#### 3.12.5 Contrastive vs. Supervised Learning

The contrastive learning approach differs fundamentally from the standard supervised fine-tuning approach in its objective function and representation learning strategy. Supervised learning directly optimizes for classification accuracy by minimizing cross-entropy loss, which can lead to overfitting on superficial patterns (e.g., specific vocabulary associated with AI text at a particular temperature). Contrastive learning, by contrast, optimizes for representation quality by encouraging similar inputs to have similar representations, regardless of their class labels. This indirect approach may produce more robust representations that generalize better across temperatures and domains.

However, contrastive learning also has limitations: it requires larger batch sizes to provide sufficient negative samples, it is more sensitive to the choice of augmentation strategy, and it may not capture task-specific features as effectively as direct supervised learning. The empirical comparison between these two approaches (presented in Chapter 4) provides insight into the trade-offs between representation quality and classification performance for the Arabic deepfake detection task.

### 3.13 Evaluation Metrics

#### 3.13.1 Primary Metrics

The following metrics are computed for each experimental condition:

**Accuracy:** The proportion of correctly classified segments out of the total:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

where $TP$ (True Positives) denotes the number of AI segments correctly identified as AI, $TN$ (True Negatives) denotes the number of Human segments correctly identified as Human, $FP$ (False Positives) denotes the number of Human segments incorrectly classified as AI, and $FN$ (False Negatives) denotes the number of AI segments incorrectly classified as Human.

**Precision (AI):** The proportion of segments classified as AI that are actually AI:

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall (AI):** The proportion of actual AI segments that are correctly identified:

$$\text{Recall} = \frac{TP}{TP + FN}$$

**F1 Score (AI):** The harmonic mean of Precision and Recall:

$$\text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

The F1 score for the AI class is the primary metric for model comparison, as it balances the competing objectives of minimizing false alarms (high precision) and maximizing detection rate (high recall) under class imbalance.

**AUC-ROC:** The area under the Receiver Operating Characteristic (ROC) curve, which plots the True Positive Rate against the False Positive Rate across all classification thresholds. AUC-ROC provides a threshold-independent measure of the model's discriminative ability, with 0.5 representing random guessing and 1.0 representing perfect discrimination.

#### 3.13.2 Per-Distortion F1

For each distortion type $d \in \{\text{fabrication}, \text{exaggeration}, \ldots, \text{false\_causation}\}$, the F1 score is computed on the subset of AI segments annotated with that distortion type:

$$\text{F1}_d = 2 \cdot \frac{\text{Precision}_d \cdot \text{Recall}_d}{\text{Precision}_d + \text{Recall}_d}$$

This per-distortion breakdown reveals which types of AI-introduced distortions are most and least detectable, providing insight into the model's strengths and weaknesses.

#### 3.13.3 Cross-Temperature Transfer

To evaluate cross-temperature generalization, the F1 score is computed when a model trained on temperature $T_i$ is evaluated on the test set of temperature $T_j$ ($i \neq j$). The cross-temperature F1 matrix $\mathbf{F} \in \mathbb{R}^{3 \times 3}$ is defined as:

$$F_{ij} = \text{F1}(\text{model trained on } T_i, \text{evaluated on } T_j)$$

The diagonal entries $F_{ii}$ represent in-distribution performance, while off-diagonal entries $F_{ij}$ ($i \neq j$) represent cross-temperature transfer. The asymmetry of this matrix (i.e., $F_{ij} \neq F_{ji}$) is a central finding of this study. The asymmetry indicates that the direction of cross-temperature transfer matters: a detector trained on low-temperature text may generalize well to high-temperature text, but the reverse may not hold. This directional dependence has important implications for deployment, as it means that the training temperature must be chosen carefully to ensure coverage of the target temperature regime.

#### 3.13.4 Metric Selection Rationale

The choice of multiple evaluation metrics is motivated by the class imbalance in the dataset and the different error types (false positives vs. false negatives) that have different practical consequences. Accuracy is reported for comparability with prior work but is not the primary metric, as it can be misleading under class imbalance (a model that always predicts "Human" would achieve 70.5% accuracy). F1 score for the AI class is the primary metric, as it balances precision (minimizing false alarms) and recall (maximizing detection rate). AUC-ROC provides a threshold-independent measure of discriminative ability, which is useful for comparing models without committing to a specific classification threshold. Per-distortion F1 provides insight into which types of AI-introduced distortions are most and least detectable, guiding future work on targeted detection strategies.

### 3.14 XAI Methods Implementation

Three explainable AI (XAI) methods were implemented to provide feature-level interpretability for the detector's predictions: LIME, SHAP, and Attention Visualization. Each method produces a different type of explanation, and their complementary strengths and weaknesses are analyzed in Chapter 4.

#### 3.14.1 LIME Configuration

Local Interpretable Model-agnostic Explanations (LIME; Ribeiro et al., 2016) approximates the model's decision boundary locally around a specific instance by fitting an interpretable surrogate model (typically a linear model) to perturbed versions of the input.

**Configuration:**

| Parameter | Value |
|-----------|-------|
| Number of features | 10 |
| Number of perturbation samples | 500 |
| Kernel | RBF (Radial Basis Function) |
| Kernel width | 0.75 (default) |

LIME operates by (1) generating 500 perturbed versions of the input segment by randomly masking tokens, (2) obtaining the detector's prediction for each perturbed version, (3) weighting the perturbed samples by their proximity to the original input using an RBF kernel, and (4) fitting a weighted linear regression model to predict the detector's output from the binary presence/absence of each token. The resulting linear model coefficients serve as token-level importance scores: positive coefficients indicate tokens that increase the probability of the AI class, while negative coefficients indicate tokens that decrease it.

The RBF kernel width is set to the default value of 0.75 times the average input length, which controls the locality of the approximation. A smaller kernel width produces more local (but potentially less stable) explanations, while a larger kernel width produces more global (but potentially less faithful) explanations.

#### 3.14.2 SHAP Configuration

SHapley Additive exPlanations (SHAP; Lundberg & Lee, 2017) provides a game-theoretic framework for computing feature attributions that satisfy several desirable axioms (efficiency, symmetry, dummy, and additivity). SHAP computes the Shapley value of each feature, representing its marginal contribution to the prediction across all possible feature coalitions.

**Configuration:**

| Parameter | Value |
|-----------|-------|
| Method | KernelSHAP |
| Number of coalition samples | 100 |

KernelSHAP is a model-agnostic approximation of exact Shapley values that uses weighted linear regression to estimate feature importance. For each input segment, KernelSHAP generates 100 random feature coalitions (subsets of tokens), obtains the model's prediction for each coalition, and solves a weighted least-squares problem to estimate the Shapley value of each token.

KernelSHAP provides theoretically grounded feature attributions but is computationally more expensive than LIME (requiring $O(2^M)$ coalition evaluations for exact computation, approximated via sampling). The 100-sample configuration represents a practical trade-off between explanation quality and computational cost.

#### 3.14.3 Attention Visualization

Attention-based explanations leverage the self-attention weights of the transformer model to identify which input tokens receive the most attention during the forward pass. This method is specific to transformer architectures and provides a direct window into the model's internal computation.

**Method:** Attention rollout (Abnar & Zuidema, 2020) computes the effective attention received by each input token by recursively multiplying the attention matrices across all layers:

$$\mathbf{A}_{\text{eff}} = \prod_{l=1}^{L} \left(\frac{1}{2} \mathbf{A}_l + \frac{1}{2} \mathbf{I}\right)$$

where $\mathbf{A}_l$ is the attention matrix at layer $l$ and $\mathbf{I}$ is the identity matrix. The residual connection term ($\frac{1}{2} \mathbf{I}$) ensures that attention is distributed across layers rather than vanishing in deeper layers.

**Layer aggregation:** The attention rollout is computed separately for each attention head and then averaged across all 12 heads per layer and across all 12 layers, yielding a single per-token importance score. This aggregation provides a more robust estimate of token importance than relying on a single head or layer, as different heads may attend to different types of linguistic features.

#### 3.14.4 AOPC Computation

The Area Over the Perturbation Curve (AOPC) is a faithfulness metric that measures how much the model's prediction changes when important features are removed from the input. AOPC quantifies the extent to which the explanation correctly identifies the features that drive the model's prediction.

**Computation steps:**

1. Compute an explanation (token importance scores) for the input segment using one of the three XAI methods (LIME, SHAP, or Attention).
2. Sort tokens by importance in descending order.
3. Progressively remove the top-$k$ most important tokens (replacing them with a mask token) for $k = 1, 2, \ldots, K$, where $K$ is the total number of tokens in the segment.
4. At each step $k$, compute the model's predicted probability for the original class: $\hat{y}^{(k)}$.
5. Compute the AOPC as the area under the perturbation curve:

$$\text{AOPC} = \frac{1}{K} \sum_{k=1}^{K} \left(\hat{y}^{(0)} - \hat{y}^{(k)}\right)$$

where $\hat{y}^{(0)}$ is the model's prediction on the original (unperturbed) input.

**AOPC steps:** 20 perturbation steps were used, providing a fine-grained measurement of the perturbation curve.

**Interpretation:** A high AOPC indicates that removing important features substantially reduces the model's confidence, confirming that the explanation correctly identifies the features driving the prediction. A low AOPC suggests that the explanation is unfaithful—the model's prediction is robust to removal of the supposedly important features, indicating that the explanation does not capture the true decision mechanism.

#### 3.14.5 Cross-Method Agreement

In addition to per-method faithfulness, the consistency of explanations across different XAI methods is an important property for deployment. If two methods disagree on which tokens are important, it raises questions about which explanation to trust. Cross-method agreement is measured using the Jaccard similarity between the top-$k$ token sets identified by each pair of methods:

$$J_{\text{methods}}(m_1, m_2) = \frac{|S_{m_1} \cap S_{m_2}|}{|S_{m_1} \cup S_{m_2}|}$$

where $S_{m_1}$ and $S_{m_2}$ are the sets of top-$k$ tokens identified by methods $m_1$ and $m_2$, respectively. Cross-method agreement is computed for all three method pairs (LIME-SHAP, LIME-Attention, SHAP-Attention) and averaged to produce a single agreement score per segment.

The cross-method agreement analysis reveals an important finding: explanation agreement *decreases* with generation temperature even as individual faithfulness (AOPC) *increases*. This means that high-temperature AI text produces more confident but less consistent explanations across methods, complicating the deployment of explanation-based detection systems that rely on method consensus.

#### 3.14.6 XAI Sampling Strategy

To manage computational costs while maintaining statistical representativeness, XAI analysis was conducted on a stratified sample of the dataset. For each temperature configuration, 40 segments were sampled for XAI analysis ($\text{XAI\_SAMPLE\_PER\_TEMP} = 40$), with equal representation across distortion types ($\text{XAI\_SAMPLE\_PER\_TYPE} = 5$ segments per distortion). This sampling strategy ensures that the XAI analysis covers the full range of distortion types while keeping the total number of XAI computations manageable (40 segments × 3 methods × 3 temperatures = 360 explanation computations).

### 3.15 Stability Analysis

#### 3.15.1 Motivation

XAI explanations can be sensitive to random initialization, sampling, and other stochastic factors. A method that produces different explanations for the same input across multiple runs is unreliable for deployment, regardless of its faithfulness. Stability analysis quantifies the consistency of explanations across multiple independent runs.

#### 3.15.2 Experimental Protocol

The stability analysis was conducted as follows:

1. **Multiple runs:** Each XAI method was run $R = 5$ times with different random seeds on the same set of input segments.
2. **Feature consistency:** For each segment, the top-$k$ most important features (tokens) were extracted from each run.
3. **Jaccard similarity:** The pairwise Jaccard similarity between the top-$k$ feature sets across runs was computed:

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

where $A$ and $B$ are two sets of top-$k$ features from different runs.

4. **Aggregation:** The mean and standard deviation of the Jaccard similarity across all pairs of runs and all segments were computed.

#### 3.15.3 Stability Metrics

| Metric | Description |
|--------|-------------|
| Mean Jaccard similarity | Average pairwise Jaccard similarity of top features across 5 runs |
| Std Jaccard similarity | Standard deviation of Jaccard similarity across pairs and segments |
| Stability threshold | Jaccard > 0.7 considered "stable"; Jaccard < 0.5 considered "unstable" |

A high mean Jaccard similarity indicates that the XAI method consistently identifies the same tokens as important across independent runs, providing confidence that the explanations are not artifacts of random sampling or initialization. A low Jaccard similarity indicates instability, suggesting that the explanations should be interpreted with caution.

#### 3.15.4 Per-Temperature Stability Analysis

The stability analysis was conducted independently for each temperature configuration, enabling the investigation of whether explanation stability varies with generation temperature. This analysis is motivated by the hypothesis that high-temperature AI text, which exhibits higher entropy and more diverse token distributions, may produce less stable explanations than low-temperature text, where the model's predictions are driven by more consistent, deterministic patterns.

#### 3.15.5 Per-Distortion Stability Analysis

Stability was also analyzed per distortion type, enabling the identification of distortion types for which explanations are particularly stable or unstable. Distortion types with high lexical specificity (e.g., fabrication, with its characteristic numeric claims and citations) are expected to produce more stable explanations than types with diffuse, distributed markers (e.g., misleading simplification, where the distortion manifests through the absence of qualifying language rather than the presence of specific tokens).

### 3.16 Baseline Methods

#### 3.16.1 Motivation

To contextualize the performance of the Transformer-based deepfake detectors, two classical machine learning baselines were implemented using TF-IDF feature representations. These baselines serve as a lower bound on performance, establishing the minimum detectability of AI-generated text using simple lexical features without the benefit of contextual embeddings or pre-trained knowledge.

#### 3.16.2 TF-IDF Feature Extraction

Text segments were converted to numerical feature vectors using the Term Frequency-Inverse Document Frequency (TF-IDF) weighting scheme:

$$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \log \frac{N}{\text{DF}(t) + 1}$$

where $\text{TF}(t, d)$ is the term frequency of term $t$ in document $d$, $N$ is the total number of documents, and $\text{DF}(t)$ is the number of documents containing term $t$.

**Configuration:**

| Parameter | Value |
|-----------|-------|
| N-gram range | 1–2 (unigrams and bigrams) |
| Maximum features | 10,000 |
| Sublinear TF scaling | Enabled |
| Class weighting | Balanced |

The 1–2 gram range captures both individual word frequencies and short word sequences, which are relevant for detecting the formulaic patterns characteristic of transition overuse and formal intro distortion types. The 10,000 feature limit prevents the feature space from becoming excessively sparse, which is a concern for Arabic text due to its rich morphological variation.

#### 3.16.3 Logistic Regression Baseline

Logistic Regression (LR) fits a linear model to the TF-IDF features with a logistic (sigmoid) activation function:

$$P(y = 1 | \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

where $\mathbf{x}$ is the TF-IDF feature vector, $\mathbf{w}$ is the weight vector, and $b$ is the bias term. Class-weight balancing is applied to address the 29.5%/70.5% class imbalance, with weights inversely proportional to class frequencies.

#### 3.16.4 Linear SVM Baseline

The Linear Support Vector Machine (SVM) finds the maximum-margin separating hyperplane in the TF-IDF feature space:

$$\min_{\mathbf{w}, b} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^{N} \max(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b))$$

where $C$ is the regularization parameter (set to the default value of 1.0) and $y_i \in \{-1, +1\}$ is the class label. Class-weight balancing is applied with the same weighting scheme as Logistic Regression.

#### 3.16.5 Baseline Evaluation

Both baselines were evaluated using the same train/validation/test split protocol as the Transformer-based models, ensuring fair comparison. The TF-IDF + LR and TF-IDF + SVM baselines provide a sanity check: if the Transformer-based models do not substantially outperform these simple baselines, the added complexity of pre-trained language models may not be justified for this task. Conversely, a large performance gap indicates that contextual embeddings and pre-trained knowledge capture important signals beyond lexical overlap.

#### 3.16.6 Baseline Hyperparameter Optimization

The Logistic Regression and SVM baselines were hyperparameter-tuned using a grid search over the following parameters:

| Method | Parameter | Grid |
|--------|-----------|------|
| Logistic Regression | $C$ (regularization) | $\{0.01, 0.1, 1.0, 10.0\}$ |
| Logistic Regression | Solver | {liblinear, lbfgs} |
| SVM | $C$ (regularization) | $\{0.01, 0.1, 1.0, 10.0\}$ |
| SVM | Loss | {hinge, squared_hinge} |

The best configuration for each method was selected based on validation F1 score, ensuring that the baseline comparisons are fair and representative of each method's best achievable performance.

#### 3.16.7 Baseline Limitations

The TF-IDF baselines have several inherent limitations that prevent them from capturing the full range of AI-generated text patterns. First, TF-IDF features are bag-of-words representations that discard word order and syntactic structure, which are important for detecting distortion types such as transition overuse and formal intro, where the *sequence* of connective phrases matters more than their individual frequencies. Second, TF-IDF features cannot capture long-range dependencies or contextual inconsistencies, which are the primary markers of fabrication and false causation. Third, TF-IDF features are sensitive to vocabulary variation (e.g., synonyms, inflected forms) that may not be indicative of AI generation. These limitations motivate the use of pre-trained language models that can capture richer linguistic representations.

### 3.17 Summary

This chapter has described the complete methodological framework for the Arabic deepfake text detection experiments. The multi-factorial experimental design systematically crosses model architecture, generation temperature, hyperparameter configuration, and XAI method to enable the investigation of main effects and interaction effects. The dataset construction pipeline—from 170 source articles through 1,120 raw segments to 8,019 annotated segments at each of three temperatures—provides a controlled, balanced, and well-documented experimental resource. The training protocol, spanning full fine-tuning, LoRA, SMART regularization, mixed-temperature training, and contrastive learning, represents a comprehensive exploration of the available methodological space. The evaluation metrics and XAI methods are designed to provide both quantitative performance assessments and qualitative interpretability insights, enabling a thorough analysis of detector behavior under varying conditions.

The methodology described here is implemented in a modular, reproducible codebase with crash-recovery capabilities, automatic checkpointing, and structured result reporting. All experimental configurations are defined in a centralized configuration module, ensuring consistency across experiments. The total experimental matrix comprises 24 full fine-tuning runs, 18 standard LoRA runs, 18 SMART LoRA runs, 6 mixed-temperature LoRA runs, 3 contrastive learning runs, and multiple XAI analysis runs, representing a substantial computational investment that is justified by the granularity and depth of the resulting analysis.

The next chapter (Chapter 4) presents the results of these experiments, organized around the four central research questions: (1) the effect of generation temperature on detectability, (2) the asymmetric nature of cross-temperature generalization, (3) the role of regularization and parameter-efficient fine-tuning in mitigating overfitting, and (4) the faithfulness and stability of XAI explanations across temperature conditions.

---

## References (Methodology)

- Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *ACL*.
- Antoun, W., Baly, F., & Hajj, H. (2020). AraBERT: Transformer-based model for Arabic language understanding. *OSACT Workshop*.
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML*.
- Devlin, J., Chang, M., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL*.
- Hu, E. J., Shen, Y., Wallis, P., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Inoue, G., et al. (2021). CAMeLBERT: Pretrained language models for Arabic. *ArabicNLP Workshop*.
- Jiang, H., et al. (2020). SMART: Robust and efficient smoothing for text classifiers. *NAACL*.
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. *ICLR*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.
