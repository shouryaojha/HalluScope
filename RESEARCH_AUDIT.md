# Research audit

The supplied files support fresh prefix-probe training. They include labeled answers, the extraction and fitting code, and experimental results. The available weights and pooled vectors cover only part of the required layer and prefix grid.

## Source preservation

All **166 original files** matched the corresponding entries in `Research Project-20261203T160040Z-1-001.zip` by relative path, length, CRC-32, and full byte comparison. The comparison excluded the new HalluScope directory. Every member of the four embedded result ZIPs passed its ZIP integrity check. The six-page `R_Paper_Version1.pdf` was supplied separately. Its SHA-256 begins `533e6e1f1cfe8693`.

The [machine-readable inventory](research_inventory.json) records every original path, SHA-256, byte count, and archive CRC-32. For notebooks it includes cell and output counts, saved errors, named functions, and research topics found in the source. It includes row counts, field names, and category levels for result CSVs, worksheet names and populated rows for spreadsheets, headings and page counts for PDFs, and the contents of nested archives. Notebook inspection was static. Historical outputs below come from the supplied files.

| Original material | What was checked |
|---|---|
| 30 named notebooks and one extensionless notebook | Model selection, dataset compilation, labeling, extraction, baseline generation, fitting, sweeps, transfer, thresholding, ERDP, and evaluation. The extensionless `Shourya Garg/Untitled` has one empty code cell. |
| Four Python scripts | Week 4 extraction, seed protocol, significance tests, and the Week 9 matched baseline benchmark. The standalone Week 4 extractor has preliminary prompt/tokenization comments. The later clean extraction notebook provides the actual combined-tokenization protocol. |
| 65 loose CSVs and one JSONL | Three labeled-corpus copies, activation manifests and pilot metadata, seed-level and aggregate results, transfer matrices, controls, thresholds, timing, comparison tables, and 1,353 HaluEval sampled-answer records. |
| Four nested result ZIPs | 43 members across the archives, including 24 CSVs, 18 PNGs, and one spreadsheet. The compressed Week 7 per-seed table has 1,440 rows across both models. Its loose counterpart has 720 Qwen-only rows. |
| Saved models and vectors | One fitted scikit-learn pipeline and one PyTorch vector archive. Each appears in the Week 3 pilot directory. |
| Other supporting material | Three JSON files, two XLSX workbooks, 14 loose figures, 22 project PDFs, three DOCX files, 13 Markdown files and two text files. The paper was inspected in addition to these original project files. |

## Checkpoint and data lineage

The code loads the **base** checkpoint `Qwen/Qwen2.5-1.5B` with `AutoTokenizer` and `AutoModelForCausalLM`. Its 28 transformer blocks have hidden width 1,536. Hugging Face returns 29 hidden-state entries when the embedding output is included. The original extraction code supplies the Hub repository name without an immutable revision. HalluScope pins revision `8faed761d45a263340a0528343f099c05c9a4323` for its own runs. Original experiment materials establish the model family and variant but cannot establish the exact historical file digest. [Clean extraction notebook](<../Shourya Garg/Week 6/full_extraction_clean.ipynb>)

The labeling notebook maps HaluEval's original `hallucination` field from `yes` to 0 and `no` to 1. These are labels on a **complete supplied answer**. Prefix models learn how the observed prefix ranks the eventual answer label. They receive no token-level location of a factual error. [Week 2 labeling notebook](<../Shourya Ojha/Week 2/week2_labeling (2).ipynb>)

The two raw CSV copies each contain 13,763 rows and have the same SHA-256. The cleaned Week 3 version contains 13,762 rows. The difference is one TruthfulQA row, `tqa_0330_c02`, whose answer field contains the literal string `None`. All shared records match across the three versions. The 4,507 HaluEval rows are identical across them. The original HaluEval questions are unique after folding case and normalizing whitespace. [Raw CSV](<../Tanu Singh/WEEK_4/labeled_dataset_v1.csv>) · [Cleaned CSV](<../Shourya Garg/Week 3/labeled_dataset_v1.csv>)

| HaluEval split | Hallucinated (0) | True (1) | Total |
|---|---:|---:|---:|
| Train | 570 | 2,584 | 3,154 |
| Validation | 122 | 554 | 676 |
| Test | 123 | 554 | 677 |

The cleaned corpus also includes 4,934 TruthfulQA and 4,321 SimpleQA rows. SimpleQA uses weaker automatic labels. The paper describes dropping borderline rows, while all 30 IDs in the distributed review CSV remain in the cleaned dataset and their manual judgments are empty. HalluScope uses HaluEval throughout. [Borderline review](<../Shourya Ojha/Week 2/simpleqa_borderline_review.csv>)

## Matching the feature and score

1. Build the literal prompt `Question: {question}\nAnswer:`. Tokenize it separately to determine the answer start. Tokenize the complete text with a single separator space before the answer, special tokens enabled, and truncation at 512 tokens. By default the old extractor fell back to the last prompt position if truncation removed all answer tokens. The Qwen HaluEval manifest flags zero such rows. HalluScope raises an error when a prompt leaves no answer tokens. [Clean extraction](<../Shourya Garg/Week 6/full_extraction_clean.ipynb>) · [Qwen manifest](<../Tanu Singh/WEEK_6/manifest_qwen2.5-1.5b.csv>)
2. At each trained length `k ∈ {1, 2, 4, 8, 16, 32, 64, 128}`, average the first `min(k, available answer tokens)` hidden states within each layer. Exclude the question and prompt. The sweep stores the resulting vectors at FP16 precision. Its 128-token horizon was called “whole answer” in some early reports. The Qwen prefix sweep recorded identical results for the capped reference and k=128. [Week 6 sweep](<../Shourya Garg/Week 6/week6_sweep.ipynb>) · [Week 8 addendum](<../Shourya Garg/Week 8/Week8_Results_Addendum.md>)
3. Fit a train-only `StandardScaler` followed by L2 logistic regression with balanced class weights separately for each layer and prefix. The archive's Week 6 code reads the first Week 5 HaluEval CV-selected regularization value for each available layer. For blocks 4 and 24 that value is 0.0001. For blocks 8, 12, 16, 20, and 28 it is 0.001. The original fallback is 0.01, which HalluScope uses for the 21 newly probed layers. The historical numeric choices come from `Week5_Probe_Results/week5_per_seed.csv` inside the [Week 5 results ZIP](<../Shourya Garg/Week 5/Week5_Probe_Results-20261018T074415Z-1-001.zip>).
4. Original classifier margins increase toward class 1 (true). HalluScope reports `sigmoid(-truth_margin)` to orient all scores toward the hallucinated class. This is an **uncalibrated risk estimate**. The probe bundle records all coefficients, selected layers, feature protocol, labeled example IDs, class counts, and measured metrics. [Training](training.py) · [Probe scoring](probes.py)

## Why the probes required retraining

The Qwen manifests list the embedding and blocks 4, 8, 12, 16, 20, 24, and 28. The token shard paths they reference are absent from the original upload. The supplied `halueval_matched_pilot_pooled.pt` has 160 separate 1,536-component float32 vectors covering 20 examples and eight research layers, already pooled over answer tokens. Those vectors cannot recover per-prefix means or the other transformer blocks. The single `best_layer_8_probe.joblib` contains a scaler and logistic classifier trained for pooled layer 8. The original selection report records validation AUROC 0.691 and test AUROC 0.634. Neither artifact supplies a live 28-layer prefix bank. [Pilot summary](<../Tanu Singh/week3_person3_final_outputs-20261011T185425Z-1-001/week3_person3_final_outputs/probe_summary.json>) · [Artifact inventory](research_inventory.json)

## Interpreting the end-semester demo

| Historical experiment | HalluScope demonstration |
|---|---|
| Embedding plus every fourth block in two model families | All 28 transformer blocks of base Qwen, with layer 0 excluded |
| Five train resamples at seeds 42–46, 80% of train for each seed, paper headline comparisons with 2,000 paired bootstrap draws | One deterministic fit per layer and prefix. Compact mode balances the two labels within each original split. Validation AUROC selects a layer at each prefix. Held-out AUROC intervals use 1,000 stratified resamples of fixed-model test predictions. |
| HaluEval questions and previously written answers run through the model by teacher forcing | Probe training and validation use those same labeled texts. The live model writes new answers, and the UI reads causally available activations as each trained prefix arrives. Accuracy on these live generations requires independent labels. |

The archived Qwen HaluEval curve gives 0.710 test AUROC at k=1, 0.720 at k=4, and about 0.720 at k=128. A fixed-C probe trained on long answers and then applied at k=1 fell to 0.606 in a separate experiment. That comparison also changes regularization and supports prefix matching without isolating its entire effect. These values describe the archived fits. The dashboard's evaluation reads its own saved model bundle. [Prefix curve](<../Shourya Garg/Week 8/week8_detection_curve_table.csv>) · [Prefix mismatch analysis](<../Shourya Garg/Week 8/Week8_Results_Addendum.md>)

Apparent early signal can come from question wording or answer style. The matched Week 9 held-out Qwen comparison reports 0.707 AUROC for the tuned layer-28 probe and 0.688 for a text-only answer classifier. The paired interval for their difference includes zero. The cross-dataset Qwen LR results for HaluEval → TruthfulQA and TruthfulQA → HaluEval are 0.402 and 0.391 respectively. A high score on a live answer provides a reason to check the answer against a source. [Week 9 analysis](<../Shourya Garg/Week 9/Week9_Person1_Analysis.md>) · [Week 7 transfer results](<../Tanu Singh/WEEK_7/week7_final_outputs.zip>)
