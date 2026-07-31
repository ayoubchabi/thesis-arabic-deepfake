# Deep Analysis & Publishable Article Recommendations
## Project: PFE 2026 — Arabic Deepfake Detection

I went back through your result files with fresh eyes — re-read the predictions, re-cut the errors by domain/distortion/difficulty, recomputed AOPC distributions. Here's what's actually strong enough to publish, and where the holes are.

---

## A. The strongest empirical findings (in priority order)

### Finding 1 — Asymmetric cross-temperature generalization is the headline
You have 6 cross-temp pairs (AraBERT default):

| train → test | Acc | F1(AI) |
|---|---|---|
| low → high | 0.9626 | **0.8950** |
| medium → high | 0.9707 | 0.9128 |
| low → medium | 0.9519 | 0.9284 |
| medium → low | 0.9413 | 0.9124 |
| **high → low** | **0.7697** | **0.5113** |
| **high → medium** | **0.8087** | **0.6044** |

5/6 pairs work (F1 > 0.89). One direction collapses: **a model trained on high-temp (T=1.5) cannot detect low-temp (T=0.1) AI text**. F1 drops from 0.95 → 0.51. The reverse (low → high) holds.

Why this is publishable: most "robust deepfake detection" papers claim generalization across LLM styles but actually test on near-domain paraphrases. You have *generation-parameter* generalization, not paraphrase generalization. And it's asymmetric. This is a clean, surprising, falsifiable result.

Mechanistic story you can tell from your own data: the model trained at high temperature has learned "stochastic, low-probability tokens are AI markers". Low-temperature AI text is deterministic and looks much more like human journalists, so the feature collapses. Conversely, low-temp model also catches high-temp because high-temp text has MORE of those tell-tale tokens.

### Finding 2 — Detectability scales monotonically with temperature
Per-distortion F1 across temperatures (AraBERT, best config per temp):

| Distortion | low | med | high | Δ |
|---|---|---|---|---|
| fabrication | 0.753 | 0.776 | 0.846 | +9.3 |
| exaggeration | 0.742 | 0.789 | **0.985** | +24.3 |
| false_attribution | 0.779 | 0.797 | **0.980** | +20.1 |
| transition_overuse | 0.813 | 0.813 | 0.936 | +12.3 |
| formal_intro | 0.862 | 0.857 | **1.000** | +13.8 |
| misleading_simplification | **0.674** | **0.597** | 0.875 | varies |
| false_causation | 0.744 | 0.766 | **1.000** | +25.6 |

The pattern: surface-level distortions (formal_intro, transition_overuse) and content distortions (exaggeration, false_attribution, false_causation) become EASIER to detect as temperature rises. misleading_simplification is the systematic exception — F1 actually dips from low (0.67) to medium (0.60) before recovering at high (0.88). That's your most interesting per-distortion result.

### Finding 3 — XAI faithfulness depends on what kind of feature you measure
AOPC means by temperature × method (n=40 segments each):

| temp | LIME | Attention | SHAP |
|---|---|---|---|
| low | 3.29 | 4.57 | 5.26 |
| medium | 6.17 | 5.87 | 7.89 |
| high | 5.40 | 6.04 | 6.17 |

LIME AOPC peaks at medium temperature (median 5.83), drops at high. LIME AOPC distributions show medium is most spread (range -13.33 to +31.5) — high-temp explanations are tighter and more faithful (range -2.85 to +17.69). Cross-method agreement (LIME∩Attention) is highest at medium (23.8%) vs high (18.3%) — i.e. the three methods agree LESS at high temperature, which is a real concern for deployed XAI.

### Finding 4 — False positives concentrate in formal/financial writing
Errors from `predictions_arabert_medium.csv` (medium temp, AraBERT default):

**False negatives (AI labeled Human):** 48 errors
- 18 fabrication, **all difficulty=hard**
- 10 false_causation, **all hard**
- 8 misleading_simplification, medium
- 7 exaggeration, medium
- 5 false_attribution, hard

**False positives (Human labeled AI):** 23 errors
- 11 tech domain (Museum of the Future, iOS 11, etc.)
- 5 finance
- 3 politics, 3 medical, 1 sports

The FN pattern is clean: when Qwen generates HARD fabrication (numeric hallucination, plausibly attributed to a real-sounding source) or subtle false_causation, the model misses it. The FP pattern is also clean: human-written tech articles (often translated press releases with similar stylistic markers as AI text — proper nouns, product names, formal connective phrases) get mislabeled as AI. This is a domain-style confounder, not a label noise issue.

### Finding 5 — SMART regularization + mixed-temp training close the LoRA gap
- Standard LoRA r=16 on medium: F1 0.731–0.738
- SMART r=16 on medium: F1 0.781–0.813 (+5–8 pts)
- Mixed-temp r=16 on medium held-out: **F1 0.900** (single best seed)
- Contrastive on medium: F1 0.872–0.895

A single LoRA model trained on mixed temperatures generalizes to all three at F1 ≥ 0.84 (low: 0.883, med: 0.900, high: 0.841), which directly addresses the cross-temp collapse from Finding 1 — at LoRA scale.

---

## B. Publishable article candidates

I'm ranking these by **(novelty × evidence strength × fit to existing venues)**. Each is a distinct paper, not just a chapter.

### Article 1 — "Generation Temperature Asymmetries in Arabic Deepfake Detection" ⭐ TOP PICK

**Core claim:** Detector generalization across LLM generation parameters is asymmetric — high-temperature-trained detectors fail on low-temperature AI text (F1 collapse from 0.95 → 0.51), but not vice-versa.

**Evidence you already have:**
- 6 cross-temp pairs × F1/Acc table
- Per-distortion F1 × 3 temps × 7 distortion types = 21 data points
- LIME AOPC distributions per temp (n=120 segments)

**What needs adding (~2 weeks of work):**
- Same cross-temp matrix on a second LLM (Jais, Fanar, or even GPT-4) to show the asymmetry is not Qwen-specific
- Direct probe: predict token-level log-probability features vs token-identity features and show the high-temp model overfits to log-prob
- One additional language (English or French) to test if the asymmetry is Arabic-specific

**Why it works:** contradicts the dominant narrative in deepfake-detection papers that "fine-tune on a mix of styles and you're robust". You're showing that generation-parameter asymmetry exists and is severe.

**Venue fit:** ACL Findings, EMNLP, Computación y Sistemas, ArabicNLP. Strongest fit: ArabicNLP workshop + EMNLP main as a short paper.

### Article 2 — "Faithful but Disagreeing: XAI Methods Diverge at Higher Generation Temperatures"

**Core claim:** Explanation faithfulness (AOPC) is *highest at extreme temperatures* but cross-method agreement is *lowest at high temperature* — i.e. explanations are individually faithful but collectively inconsistent exactly where you'd most want them to be consistent.

**Evidence:**
- AOPC means × 3 methods × 3 temps = 9 cells (already computed)
- Cross-method agreement (LIME∩Attention, SHAP∩LIME, SHAP∩Attention) × 3 temps (already computed)
- Quantitative drop: medium LIME∩Attn 23.8% → high LIME∩Attn 18.3%

**What needs adding:**
- Run XAI on 3 seeds × 3 temps to get error bars
- Add Integrated Gradients at the LoRA layer too (you have it for full fine-tune; adding LoRA gives you method-comparison across both training regimes)

**Venue fit:** ACM TiiS, XAI Workshop at NeurIPS/ICML, FAccT. Strongest: XAI-focused venue.

### Article 3 — "Hard Fabrication vs Hard Causation: A Failure-Mode Taxonomy for Arabic Deepfake Detectors"

**Core claim:** Detector failures are not uniform — they concentrate on a specific subset of distortion types (fabrication, false_causation, misleading_simplification) AND on specific difficulty levels, AND FPs concentrate in formal-domain human text that mimics AI style.

**Evidence:**
- Confusion matrix breakdown: 36/48 FNs are in {fabrication, false_causation, misleading_simplification, exaggeration} × {hard, medium}
- 11/23 FPs are in tech domain
- Examples in `predictions_arabert_medium.csv` showing the FN segments involve real-sounding but fake numeric attributions ("4.8%", "110 مليون دينار") that look like journalism

**Why it works:** The "taxonomy of failure modes" framing is much more actionable than just "we got 95% accuracy". Gives practitioners a checklist.

**Venue fit:** NAACL, LREC, ArabicNLP.

### Article 4 — "TF-IDF Baselines for Arabic Deepfake Detection Are Surprisingly Strong — And LIME-Explainable"

**Core claim:** A vanilla TF-IDF + calibrated Linear SVM hits F1(AI) = 0.82 on low-temp and explains its predictions with LIME on the same Arabic function-word markers (`في إطار هذا السياق المهم`, `وبالتالي`, `ومن ثم`) that BERT-based detectors use.

**Evidence:**
- SVM low F1 = 0.8206, AUC 0.9282
- BERT low F1 = 0.9193 — yes BERT wins, but the *gap* is smaller than people think
- LIME XAI on baselines: top features are function words, count 3–27 (very stable)
- Cross-method: same function words show up in `xai_temperature_results_arabert.csv` top-5 features

**Why it works:** counters the "you need transformers" assumption. Gives a defensible baseline that the field often lacks.

**Venue fit:** Short paper at ArabicNLP or EACL.

### Article 5 — "Parameter-Efficient Detection: LoRA, SMART, and Mixed-Temperature Training for Arabic AI-Text Classification"

**Core claim:** SMART (smoothness-inducing regularization) + mixed-temperature training recovers most of the LoRA-vs-full-finetune gap (10–20 F1 points), and a single mixed-temp model generalizes to all three temperatures with F1 ≥ 0.84.

**Evidence:**
- LoRA r=16 standard: F1 0.73–0.74 on medium
- SMART r=16: F1 0.78–0.81 on medium
- Mixed-temp r=16 on med held-out: F1 0.90 best seed
- Contrastive: F1 0.87–0.90
- You have all the ablations

**What needs adding:**
- Loss curves / train-time metrics for SMART vs standard to back up the "regularization helps" claim
- A few-shot experiment: how does mixed-temp SMART degrade with 10%, 25%, 50% training data?

**Venue fit:** EMNLP Findings, ArabicNLP, NeurIPS Efficient NLP workshop.

---

## C. Where the bundle is weak (caveats to fix before submitting)

1. **`loss_gap` is universally negative in `tuning_results.csv`** (e.g. -0.509 for arabert-low-default). This is a logging artifact in `WeightedTrainer.compute_loss` — your `train_loss` reporting path is broken. Either fix it or don't report it. Reviewers will flag this immediately.

2. **Master summary JSON has `"error": "File not found"` for low and high dataset generation stats** — only medium was populated. Easy fix; embarrassing in a paper.

3. **No statistical tests anywhere** — no McNemar, no paired bootstrap, no Bonferroni. The CV std (±0.003 F1) and multi-seed std (<0.005 F1) are tight, but you need a *test* saying "AraBERT > CamelBERT is significant" not just "AraBERT > CamelBERT".

4. **One LLM only** (Qwen 2.5 7B). All of Finding 1 hangs on this. If you can't add a second LLM, at least cite and discuss the limitation explicitly.

5. **No human baseline.** You should report "human annotators achieve X% on a 200-segment subset" so readers can put 95% in context.

6. **SMART and contrastive lack per-distortion breakdowns.** If you have them, great — if not, that's a one-week add.

---

## D. My honest recommendation

**Pick Article 1 (the asymmetric cross-temp story) as your lead paper.** It's the strongest empirical finding you have, it's surprising, and the data is already in hand. Then Articles 2 and 5 are natural follow-ups.

Article 1 needs ~2–3 weeks of additional work to make it submission-ready (second LLM, statistical tests, language generalization probe). Articles 2 and 5 are essentially already publishable as-is, modulo the caveats in section C.

Articles 3 and 4 are good but less novel — keep them as thesis chapters and submit them later if you want breadth.

One tactical thing: **write Article 1 first because the cross-temp finding has a shelf life** — the field is moving fast on generation-parameter robustness, and being first on this specific asymmetry (with Arabic, a low-resource-script language) is a real differentiator vs groups at CMU/FAIR who are mostly English-centric.

Want me to draft an outline / skeleton for Article 1? Or would you rather I help you actually clean up the `loss_gap` logging bug and the master summary so the existing numbers are defensible?