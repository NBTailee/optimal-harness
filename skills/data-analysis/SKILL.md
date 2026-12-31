---
name: data-analysis
description: "Analyse a competition or ML dataset and a model's errors in the sandbox: data profile (size, target, splits, duplicates, leakage, sub-groups, text/tabular/time-series/image/span specifics) and error analysis of out-of-fold or dev predictions. Writes /deliverables/analysis/data_profile.md and /deliverables/analysis/round_<r>.md. Use before the first model, and at the start of every research-loop round."
---

# Data Analysis Skill

Goal: findings that change what gets tried next, each with a number. Not a tour of the data.

Two outputs:

| When | File | Content |
|---|---|---|
| Once, before the first model | `/deliverables/analysis/data_profile.md` | what the data is and what could go wrong (section 2) |
| Every research-loop round | `/deliverables/analysis/round_<r>.md` | where the current best is wrong, and why (section 3) |

## 1. Rules of the sandbox

- **Resources:** 1 CPU and 2 GB RAM, with no network. Available: `pandas`, `numpy`, `scikit-learn`, `scipy`. Do not assume `matplotlib`, `seaborn` or Hugging Face tokenizers; report with tables and numbers instead of plots.
- **Large files:** read only the columns you need (`usecols`), sample (`nrows`, or `df.sample(n, random_state=0)`) and state the sample size in the report. Use `dtype` downcasting for wide tabular data.
- **Timeouts:** every `execute_python` call needs a `timeout`. Keep each step small and print compact summaries, not whole frames: `head(3)`, `value_counts().head(10)`, `describe()`.
- **Scripts:** save any script you will rerun to `/deliverables/analysis/*.py`, so later rounds reuse it instead of rewriting it.
- **Rules:** data and labels are for analysis only. Never hand-label eval or test rows, never search for their labels outside the competition data, and never paste rows of competition data into web searches.

## 2. Data profile (once)

### 2.1 Every dataset

1. **Shapes and schema:** rows and columns per file, dtypes, the id column, the target column, and the submission format (from the sample submission: columns, row count, id order).
2. **Target:** class balance (counts and %), or the distribution for regression (mean, std, quantiles, skew), plus multi-label cardinality. Compare with what the metric rewards: macro-F1 cares about rare classes; RMSE cares about outliers.
3. **Missing and odd values:** missing % per column, constant columns, out-of-range values, and inconsistent categories ("covid" vs "COVID").
4. **Duplicates:** exact duplicates within train, the same input with different labels (label noise), and train/test overlap of inputs and of ids. Report counts.
5. **Leakage checks:** does the id, row order, file name, or a near-copy of the target predict the label? A quick check is a shallow tree on id, position and length alone. Very high accuracy means a leak: report it, do not build on it.
6. **Sub-groups:** columns such as source, topic, site, user or date that split the data. Report the label rate per group and the group mix in train vs test. Different rates suggest per-group thresholds or features; a different mix means CV must reflect it.
7. **Train vs test shift:** compare feature, length and group distributions. Adversarial validation is a classifier telling train from test; an AUC well above 0.5 means shift, and its top features show where.
8. **Validation plan:** given 4, 6 and 7, say which split mirrors the test set (stratified K-fold, GroupKFold by the shared entity, or time-based). Write the folds to a file (`folds.csv`: id, fold, with a fixed seed) and say that every experiment must reuse it.

### 2.2 Text

- **Lengths:** characters and whitespace words (quantiles 50/90/95/99/max), by label. The sandbox has no tokenizer: estimate tokens from words (multilingual sub-word tokenizers often give about 1.3 to 2 tokens per word, more for non-Latin scripts). Ask the scientist to log exact token-length percentiles in the first Kaggle run, to set `max_len` from them.
- **Language and script:** share of each script (Latin, Devanagari, ...), code-mixing, transliteration. These decide which pretrained models fit.
- **Surface artefacts:** URLs, @handles, hashtags, emojis, HTML, repeated characters, and translation artefacts. Check whether any correlates with the label: a shortcut the model will learn, which may or may not hold on test.
- **Most discriminative n-grams:** word and char n-grams with the highest log-odds per class (from a quick TF-IDF + linear model). They show what the task really keys on, and expose shortcuts.
- **Near-duplicates:** TF-IDF cosine above about 0.9 between train rows and between train and test. Templated posts inflate CV if they cross folds; group them.

### 2.3 Tabular

- **Feature vs target:** for numeric features, quantiles by class or correlation with the target; for categoricals, cardinality, rare levels and the target rate per level (computed on train only).
- **Correlated features:** pairs with |r| > 0.95.
- **Cheap importance:** a default LightGBM or RandomForest, if installed, or sklearn's `HistGradientBoosting*`, with permutation importance on a held-out fold.
- **Entities:** ids that repeat across rows (customer, patient, store) mean GroupKFold.

### 2.4 Time series

- **Coverage:** span, frequency, gaps, number of series and their lengths, and the forecast horizon versus the history available.
- **Patterns:** trend, weekly and yearly seasonality (aggregate by weekday and month), zeros and intermittency, and outliers and their causes (holidays, promotions).
- **Validation:** rolling-origin folds that end where the test begins, with the competition's horizon. Never shuffle.

### 2.5 Images

- Size and aspect-ratio distribution, channels, file formats, corrupt files, class balance, near-duplicate images (by file hash; perceptual hashing if available), and train/test differences in size or source.

### 2.6 Token labels (NER, spans)

- Entity counts per type, span-length distribution, the "O" share, overlapping or nested spans, and whether labels align to whitespace words or characters. Check that a tokenise → label → detokenise round trip reproduces the gold spans.

### 2.7 Write `data_profile.md`

```markdown
# Data profile: <competition>
## Data          rows, columns, target, submission format
## Target        balance or distribution; what the metric rewards
## Quality       missing, duplicates, conflicting labels, leakage checks (with numbers)
## Groups        label rate per group; train vs test mix
## Shift         train vs test differences (adversarial AUC if run)
## Type-specific lengths, scripts, n-grams / features / seasonality / sizes
## Validation    chosen split and why; path to folds.csv
## Implications  3 to 6 bullets: what to try or avoid first, each tied to a number above
```

## 3. Error analysis (every round)

Input: out-of-fold predictions of the current best on train (preferred), or its dev predictions, aligned by id with the labels. File paths come from the idea log or `experiment_history`. Never use Codabench test scores for this: they are aggregate only.

1. **Overall:** the metric, its per-fold spread (the noise floor), and the confusion matrix or residual distribution.
2. **Per class and per group:** the metric for each class and each sub-group from 2.1.6. Name the worst slices with their size.
3. **Calibration and threshold:** a reliability table (mean predicted vs observed rate by probability bin), the metric at the default vs the best threshold on out-of-fold predictions, and the gain from per-group thresholds. These are `cpu` ideas.
4. **Error slices:** the metric by length bucket, by surface feature (URL present, script, emoji) and by confidence bucket. A slice much worse than average with enough rows is a hypothesis.
5. **Look at examples:** the 10 to 20 most confident errors of each type. Sort them into causes: label noise, missing context, truncation, sarcasm or negation, out-of-domain, translation artefact. Paraphrase in the report; do not paste many raw rows.
6. **Model disagreement:** if several models have out-of-fold predictions, report their correlation and where they disagree. Low correlation with similar scores means ensembling will help.
7. **Compare with last round:** what improved, what did not, and whether the gain is above the fold spread.

Write `round_<r>.md`:

```markdown
# Round <r> error analysis: <current best system, its CV score ± fold spread>
## Where it fails      worst classes / groups / slices, with size and metric
## Why (examples)      error causes with counts from the examined examples
## Calibration         default vs tuned threshold; per-group thresholds gain
## Model diversity     out-of-fold correlations, if several models
## Change since last round
## Hypotheses          3 to 5, each: finding -> proposed change -> tier (cpu/proxy/full) -> expected gain
```

Each hypothesis should be one testable change, tied to a number in the analysis, so the researcher can log it with `idea_log`.
