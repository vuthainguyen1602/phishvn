# PhishVN — Vietnamese URL Phishing Dataset & Baselines

Code and documentation for **PhishVN**, an open, time-stamped Vietnamese URL phishing dataset
(53,116 URLs: an 18,997-record verified core of 2,587 phishing / 16,410 legitimate, plus a
34,119-record community/feed bronze expansion) with a 21-feature lexical URL
schema, impersonation-scenario labels, gold/silver/bronze confidence tiers, and a group-aware
temporal split.

> **Dataset (with DOI):** Mendeley Data [`10.17632/b97hxbxtpd.5`](https://doi.org/10.17632/b97hxbxtpd.5) — CC BY 4.0.
> This repository holds the **code** (MIT); the **data** is archived separately at the DOI above.
>
> **Article:** *Data in Brief* 68 (2026) 113195, <https://doi.org/10.1016/j.dib.2026.113195>.
> The code **as that article describes it** is the release
> [`dib-113195`](https://github.com/vuthainguyen1602/phishvn/releases/tag/dib-113195). This branch
> has moved on since: it also carries the code of later studies, and some scripts the article
> relies on have changed. Reproduce the article from the release; follow the project here.

## What's here
- `scripts/` — URL data collection, normalisation, lexical URL features, baselines, audit, release tools.
- `docs/` — datasheet, column schema, data-source notes.
- `docs/verify/` — the completed human label audit: time-stamped pre-specified codebook (with its amendment
  log), both annotators' independent sheets, the machine pass, the arbitration record (CSV and the
  frozen workbook), and `key.csv` (blinded id -> source label and tier).
- `tests/`, `configs/`, `Makefile` — reproducibility.

## Label audit (completed 2026-08-15)
Two annotators independently re-checked a blinded, stratified 200-row sample against a four-way
codebook (credential *phishing* / other *scam* / *legitimate* / *unsure*) that forbids consulting
any blocklist and treats plausibility as non-evidence. Independent-round agreement: 0.710
(Cohen's κ 0.609) four-way; 0.820 (κ 0.725) collapsed to the abuse-vs-legitimate distinction the
released binary label makes. After documented arbitration of the 58 disagreements, 149/200 rows
resolve; against the source labels the positive arm shows **12.1% label noise** (95% CI
7.1–20.0%, concentrated in the explicitly-tagged bronze stratum) and the benign arm 4.0%.
Every number is recomputable from `docs/verify/`: `make_verification_sample.py score` gives the
independent-round agreement, and the post-arbitration figures (149/200 resolved, 12/99 and 2/50)
follow from overlaying `adjudicated.csv` on the agreed rows and joining `key.csv`. The full record
is in `docs/datasheet.md`.

## Quickstart
```bash
pip install -r requirements.txt
# download the dataset from the Mendeley DOI into data/processed/ , then:
make url          # train the URL baseline (LogReg/RF, multi-seed + bootstrap CI)
make test         # unit tests
```

## Key scripts
- `normalize_merge.py` — merge raw sources -> common schema, scheme-independent URL features,
  scenario inference, group-aware temporal split.
- `compphish_features.py` / `align_compphish.py` — the 21-feature lexical schema, computable from any corpus's raw URLs (cross-dataset; file names are historical).
- `train_url_baseline.py` — URL baseline; `--seeds` (mean±std) and `--bootstrap` (95% CI).
- `fetch_tranco.py` — hard benign negatives from the Tranco top-list.
- `make_verification_sample.py` — two-annotator label audit + Cohen's kappa.
- `machine_pass_composition.py` — rule-based pass over the archived page behind each sampled
  domain. It reports a negative result and `docs/verify/MACHINE_PASS.csv` is that result: the
  sample's known-legitimate stratum acts as a control, the credential rule fires on it as often as
  on listed domains (13.9% vs 12.5%, Fisher p = 1.00), and only 17% of listed rows resolve at all.
  Read it as evidence that this corpus cannot be adjudicated from web archives — not as a
  composition estimate, and never as a substitute for the human audit.
- `make_release.py` — build the citable open / gated release bundles.

## Multi-protocol URL benchmark
Seven tabular families plus a character-CNN, evaluated under a full-corpus random split, a
phishing-temporal split on dated detections, and a four-corpus transfer matrix. `make benchmark`
runs the three drivers; the remaining arms take their own flags.
- `run_p2_benchmark.py` / `run_p2_temporal_strict.py` — the random and phishing-temporal
  protocols; the temporal one carries the registrable-domain guard and the rolling origins.
- `run_cross_dataset.py` — the four-corpus transfer matrix; `--drop` prunes the SHAP-named
  artefact features and `--adapt coral` aligns second-order statistics to the unlabelled target.
- `run_combined_training.py` — pooling three corpora against the held-out fourth.
- `run_p2_stacking_baseline.py`, `run_p2_hpo.py`, `run_p2_charcnn.py`, `run_p2_fcts.py`,
  `run_p2_residual_lambda.py`, `run_p2_drift_forecastability.py` — the ensemble, tuning,
  string-reading, meta-learning and forecastability arms.
- `audit_label_noise.py`, `audit_xdata_leakage.py`, `p2_dup_leakage.py`,
  `p2_xdata_bootstrap.py`, `run_p2_source_probe.py` — the audits: confident-learning label
  noise, the domain-disjoint guard on the transfer diagonal, how much of the random split is
  memorisable, bootstrap CIs, and the benign-source swap.
- `run_ml_label_sensitivity.py` — recall by provenance tier, the sensitivity analysis that
  answers the corpus audit's 12.1% positive-label error rate. One script serves several
  studies; run `--papers p2` for this one.
- `run_p2_scores.py`, `analyse_p2_scores.py`, `analyse_p2_noise_ordering.py`, `audit_p2_harmonisation.py`,
  `run_p2_corpus_probe.py`, `run_p2_coral_cells.py`, `run_p2_phreshphish_temporal.py`,
  `run_p2_group_value.py`, `run_p2_row_influence.py`, `run_p2_attribution_stability.py`, `run_p2_cost.py`,
  `run_p2_ngram.py`, `run_p2_ngram_xdata.py`, `run_p2_label_screen_settings.py` — the analyses
  added in the first revision: operating points and calibration, domain-resampled intervals and
  label-error scenarios, the transfer corpora's host reduction, the within-class corpus probe,
  every CORAL cell, the two-class temporal split on PhreshPhish, the value of the undated rows,
  attribution stability, cost, and the character n-gram model on the dated rows and in the
  transfer matrix.
- `run_p2_prior_control.py`, `run_p2_val_threshold.py`, `run_p2_temporal_twosided.py`,
  `run_p2_disjoint_windows.py`, `run_p2_dedup_audit.py`, `run_p2_nowww_xdata.py`,
  `run_p2_charcnn_xdata.py`, `run_p2_xdata_vn_grouped.py`, `run_p2_threshold_transfer.py`,
  `run_p2_shap_weighting.py` — the composition step at a fixed class prior, the decomposition at a
  threshold chosen on validation data, both classes cut by the calendar, the protocol contrast on
  test periods that do not overlap, one row per URL or per host, every host in canonical form in
  the transfer matrix, the character-CNN in the transfer matrix, PhishVN's diagonal drawn by
  registrable domain, a threshold carried across corpora, and the TreeSHAP attribution.
- Some logs under `notebooks/url_benchmark/expected/additional/` come from the drivers above run
  with a flag: `run_p2_temporal_strict.py --cut 0.5|0.6|0.8` (`windows_cut*.csv`),
  `run_p2_temporal_strict.py --phish-source chongluadao|tinnhiemmang` (`source_control/`, one
  phishing feed), `run_p2_hpo.py --families ...` (`hpo_extended.csv`, all seven families) and
  `run_p2_charcnn.py --emb/--filters/--dropout` (`charcnn_small/large/reg.csv`).
- `make_p2_bench_assets.py`, `make_p2_revision_assets.py`, `make_p2_shiftmatrix_figure.py`,
  `p2_supp.py` — the table and figure generators.
  They write LaTeX into a manuscript tree that is not part of this repository; they ship so the
  path from a stored result to a printed number is inspectable.

## Content study: what wrote each text artefact
The page-fusion study reads crawled pages only. The repository also archives the simulated
message corpus of an earlier evasion study, which is no longer part of that paper; this is who
or what wrote each of its texts:
- **LLM-written** (Anthropic Claude, `claude-fable-5`): the simulated SMS and e-mail phishing
  lures, the benign message controls (written under a service-notification instruction, not by
  people), and both paraphrase sets in `p3_band_rewrites.tsv` and the pilot/extension rewrites.
- **Script-written**: `p3_gemini_rewrites.tsv`, despite its file name, is the output of the
  local template script `p3_template_rewriter_withdrawn.py`, which calls no language model. It is
  not Gemini output and no analysis uses it.
- **Written by people**: none of the message texts. People assigned labels and, for 50 pairs,
  rated rewrites; they wrote no text.
The generation prompts are withheld; the scripts that called the model and checked every row
against the guardrails are released.

## Citation
See `CITATION.cff`. Please cite the dataset DOI and credit the upstream sources
(NCSC "Tin Nhiem Mang" and the Tranco list).

## Licence
Code: MIT (`LICENSE-CODE`). Dataset: CC BY 4.0 (`LICENSE`).
