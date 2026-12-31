---
name: ml-playbook
description: "What usually works in ML competitions and shared tasks, by task type: text classification, token classification / NER / span extraction, text regression and ordinal scoring, retrieval and reranking, text generation (MT, summarization, QA), LLM-based tasks, tabular, time series, and image classification. Use when proposing ideas or planning experiments for a modelling task."
---

# ML Playbook

A checklist of directions that win competitions, by task type. Read **section 1 for every task**, then the section for your task type. These are directions to consider, not fixed recipes: tie every idea to this competition's data, metric and rules, and check the idea log before proposing it. The tags show the cheapest tier that can test an idea: `cpu`, `proxy` or `full`.

## 1. For every task

1. **Validation first.** Build a cross-validation scheme that mirrors how the test set was made: stratified for classification, grouped when examples share an author, document or patient, and time-based for anything temporal. Fix the folds once and reuse them for every idea. Trust your CV over the public leaderboard, and check that the two move together. If they disagree, fix the validation before trusting either.
2. **Look at the data** (`cpu`): target distribution, sizes, duplicates and near-duplicates, train/test overlap, sub-groups with different behaviour, label noise, and leaks such as ids or ordering that predict the target. Report leaks to the main agent; do not exploit ones the rules forbid.
3. **Baselines ladder.** A trivial baseline (majority class or mean), then a fast classical model, then pretrained deep models. Keep every rung as a baseline and an ensemble member.
4. **Metric-aware tuning** (`cpu`): optimise what is scored. Tune decision thresholds or cut-points on out-of-fold predictions (F1, QWK), and use a loss that matches the metric where possible.
5. **Diversity, then ensembling** (`cpu` once out-of-fold predictions exist): average or stack models that differ in architecture, input view or seed. Choose weights on out-of-fold predictions, never on the leaderboard.
6. **Use unlabelled data the rules allow:** pseudo-labelling of test or eval inputs (confident predictions only, 1 to 3 teacher/student rounds), and domain-adaptive pretraining.
7. **Final retrain.** Once the recipe is fixed, retrain on all labelled data, including dev labels if the organisers release them, with the epoch count chosen in CV.
8. **Rules.** Never label test data by hand, never use the original source of the competition data (it leaks labels), and respect the limits on model types, sizes and external data.

## 2. Text classification (binary, multi-class, multi-label)

- **Ladder:** TF-IDF with word and char n-grams plus LogReg, LinearSVC or NB-SVM (`cpu`). Then fine-tune encoders on the same folds (`proxy` → `full`):
  - multilingual: XLM-R, mDeBERTa-v3, MuRIL for Indic languages;
  - language-specific, e.g. NepBERTa for Nepali (search the Hub for the competition's language);
  - domain models (COVID-Twitter-BERT for health or misinformation tweets, toxicity models, biomedical models), only if they cover the language or the data is translated into theirs.
- **Domain- or task-adaptive pretraining** (`full`): continue masked-LM pretraining on unlabelled in-domain text (train, plus eval and test text if allowed).
- **Fine-tuning:**
  - epochs: 3 is often too short on a few thousand examples; try about 5 to 10 with early stopping, and pick the count by CV;
  - max length: cover about 95 to 99 % of token lengths, up to 512; use head+tail truncation for longer texts;
  - training: warmup, AdamW with bias correction, layer-wise learning-rate decay; re-initialising the top 1 to 4 layers can help on small data.
- **Imbalance:** tune the threshold on out-of-fold predictions; consider class weights and per-group thresholds.
- **Augmentation**, only when the data analysis shows a need: back-translation, translation test-time augmentation, and light normalisation applied the same way at train and test time.
- **Pseudo-labelling:** a consistent gain in Kaggle NLP winning solutions.
- **LLMs:** a QLoRA classifier (7 to 14B) is one more ensemble member once the encoders plateau, if the rules allow it (section 6).

## 3. Token classification, NER, span extraction

- **Backbone:** DeBERTa-v3 (large) is the strongest default encoder for span tasks. Ensembles of several DeBERTa models beat single larger or long-context models. DeBERTa-xlarge can fail to converge; use warmup.
- **Long documents:** train at a longer max_len where memory allows (up to about 2048 has helped; longer has hurt). At inference, use sliding windows with stride and keep the middle of each window to avoid edge effects (`return_overflowing_tokens`, stride about 128 to 384).
- **Labels:** BIO or BIOES tags aligned to sub-word tokens; map predictions back to words or characters with offsets, and check the round trip on train data first (`cpu`).
- **Post-processing is worth real points** (`cpu`): span merging and splitting rules, minimum span length, per-class thresholds, and regex rules for structured entities (emails, phone numbers, ids).
- **Imbalance:** the "O" class dominates. Tune per-class thresholds or down-weight "O" for recall-weighted metrics, such as F5.

## 4. Text regression and ordinal scoring (essay scoring, readability)

- **Ladder:** handcrafted features (length, vocabulary, error counts) plus GBDT (`cpu`), then a regression head on DeBERTa-v3 (`num_labels=1`), then an ensemble of both. Combining the two usually scores best.
- **Ordinal metrics (QWK):** predict a continuous score, then tune the cut-points on out-of-fold predictions (`cpu`).
- **CV:** stratify on the score; group by prompt or author when they repeat. Check that CV tracks the leaderboard, since distribution shift between train and test prompts is common.
- **Teacher/student pseudo-labelling** with external unlabelled text in the same domain (about 3 rounds).

## 5. Retrieval and reranking (matching, RAG, recommendation of items)

- **Two stages:** a fast retriever for recall (BM25, plus a dense bi-encoder such as BGE, E5 or GTE), then a cross-encoder or LLM reranker for precision on the top-k. Measure the retriever's recall@k first: the reranker cannot recover what was never retrieved.
- **Fine-tune the retriever** with contrastive loss and **hard negatives** mined from the retriever itself (ranks of about 10 to 100 that are not relevant), not random ones.
- **Distil** cross-encoder or LLM scores into the bi-encoder; generate synthetic queries for items without training pairs.
- **Combine** BM25 and dense scores (reciprocal-rank fusion) as a cheap `cpu` gain.

## 6. LLM-based tasks (preference, judging, reasoning, LLM classifiers)

- **Base models:** Gemma-2 9B, Qwen2.5 7 to 14B, Llama, Mistral and DeepSeek variants, with LoRA or QLoRA on Kaggle GPUs.
- **Distillation:** train large teachers (70B class) and distil their logits into the smaller model you can run. Results vary between competitions: test it, do not assume it.
- **Inference within limits:** average LoRA adapters across folds, merge LoRA then quantise (8-bit GPTQ), or keep a 4-bit base plus adapter. Check the competition's runtime and GPU limits first.
- **Reasoning tasks:** fine-tune on many synthetic solutions from larger reasoning models, then sample several answers and vote.

## 7. Text generation (machine translation, summarization, generative QA)

- **Start from the strongest allowed pretrained model** for the language pair or domain (NLLB, mT5 or mBART for MT and multilingual tasks; an instruction LLM with LoRA when allowed). Prompt it zero- or few-shot first as a baseline (`cpu`/`proxy`).
- **Fine-tune** with LoRA or full fine-tuning on the task data; for low-resource languages add continued pretraining or back-translated synthetic parallel data.
- **Decoding matters** (`proxy`): beam size, length penalty, sampling vs beam. **MBR decoding**, which picks the candidate most similar to the others under the competition metric (or COMET), beats plain beam search. Selecting across systems (NMT plus LLM candidates) can beat single-system MBR.
- **Evaluate with the official metric** (BLEU, chrF, COMET, ROUGE) on a held-out split. Read a sample of outputs every round: metric gains can hide degenerate text.

## 8. Tabular data

- **Gradient-boosted trees dominate:** LightGBM, XGBoost and CatBoost. Start with a linear model, then GBDT with default parameters as the second baseline. Compare all three.
- **Feature engineering is the main lever** (`cpu`): ratios and differences (price / area), group aggregates (mean, std or count by category), target encoding inside folds only, date parts, and interactions. Use feature importance to guide the next round.
- **Ensemble and stack:** blend GBDTs with a neural model (MLP, TabM, or a TabPFN-style model for small data). Stacking many diverse models wins often, including models that predict ratios or residuals instead of the raw target.
- **Validation:** use GroupKFold when rows share an entity. Leakage through target encoding or aggregates computed on all data is the most common failure.
- Most of this runs on CPU: keep GPU quota for neural members.

## 9. Time series forecasting

- **Global GBDT models** trained across many series beat per-series statistical models.
- **Features:** lags and rolling statistics shifted past the forecast horizon, calendar, prices, promotions and events. Choose recursive or direct multi-horizon prediction, and train per store or group when groups differ.
- **Validation:** rolling-origin backtests over several recent windows with the competition's horizon. Never shuffle.
- **Ensemble** several GBDTs, and optionally adjust with a neural forecaster.

## 10. Image classification

- **Pretrained backbones** from timm: the EfficientNet family is a strong default, with ConvNeXt, EVA or ViT models adding diversity in ensembles. Fine-tune at the highest resolution the GPU allows (often 512 px or more).
- **Augmentation:** flips, rotations, crops and colour changes; CutMix or MixUp for regularisation. **Test-time augmentation** (flips, crops) is common in top solutions; measure its gain in CV.
- **Ensemble** diverse backbones and resolutions; stack their predictions with a second-level model.
