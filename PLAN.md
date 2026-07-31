# Execution Plan — PFE 2026 Research v2

## Phase 1 — Setup (~30 min)
- [ ] Create environment: `pip install -r requirements.txt`
- [ ] Copy source segments from original project
- [ ] Run validation: `python src/validate_environment.py`
- [ ] Fix any issues before proceeding

## Phase 2 — Dataset Generation (Night 1, ~20h)
- [ ] `python src/generate_datasets.py`
  - [ ] temp_low (T=0.1, top-p=0.5)
  - [ ] temp_high (T=1.5, top-p=1.0)
- [ ] temp_medium (T=0.7) copied from original
- [ ] Verify all 3 datasets: segment counts, label balance

## Phase 3 — Tuning (Nights 2-3, ~36h)
- [ ] `python src/experiment_tuning.py`
  - [ ] AraBERT × low/medium/high × 4 configs (12 runs)
  - [ ] CamelBERT-MSA × low/medium/high × 4 configs (12 runs)
- [ ] Check `results/tuning_results.csv` after each batch
- [ ] Identify best config (lowest loss_gap)

## Phase 4 — XAI Core (Day 4, ~13h)
- [ ] `python src/xai_temperature_comparison.py` (~4h)
- [ ] `python src/experiment_cross_temp.py` (~3h)
- [ ] `python src/xai_stability.py` (~2h)
- [ ] `python src/experiment_errors_by_temp.py` (~1h)

## Phase 5 — Cross-Model + Metrics (Day 5, ~14h)
- [ ] `python src/experiment_cv.py` (~8h) — runs overnight
- [ ] `python src/xai_cross_model.py` (~4h)
- [ ] `python src/xai_aopc.py` (~2h)

## Phase 6 — Statistics (Day 6, ~5.5h)
- [ ] `python src/experiment_multi_seed.py` (~4.5h)
- [ ] `python src/report_results.py` (~1min)

## Phase 7 — Write-Up (Day 7)
- [ ] Copy tables from `report_results.py` into thesis Chapter 4
- [ ] Write up temperature → XAI findings
- [ ] Write up cross-temperature generalization findings
- [ ] Update thesis with statistical results (CI, CV, multi-seed)

---

## Key Research Questions & Which Experiment Answers It

| Question | Experiment | Expected Result |
|----------|-----------|-----------------|
| Does temperature affect detectability? | tuning_results | Minimal change in F1 across temps |
| Does regularization reduce overfitting? | tuning_results | loss_gap: 0.221 → ~0.04 |
| Are explanations stable across temps? | xai_temperature_comparison | Top-3 words same, faithfulness ~2-3% |
| Does the model generalize beyond Qwen T=0.7? | cross_temp | F1(AI) > 90% across temp pairs |
| Is the result reproducible? | multi_seed | Std < 0.5% across 3 seeds |
| How faithful are explanations? | xai_aopc | AOPC > 5% = faithful |
| Is XAI stable? | xai_stability | Jaccard > 60% across runs |
