# Team Information
**Team Number:** Team 4

**Team Members:**
- Timothy Chan
- John Brisebois
- Shivam Shelar


# Setup
Tested with Python 3.14.8.

```bash
git clone https://github.com/TimothyChan2912/CS271-Team4-ClassifyingSentiment.git
cd CS271-Team4-ClassifyingSentiment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

# Data Access
Download the dataset from
[AmaanP314/youtube-comment-sentiment on Hugging Face](https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment).
The active input is `data/raw/youtube-comments-sentiment.csv`.

On **Linux and macOS**, run the same commands from the repository root to download
the CSV directly to the expected path before running the pipeline:

```bash
mkdir -p data/raw
curl -fL "https://huggingface.co/datasets/AmaanP314/youtube-comment-sentiment/resolve/main/youtube-comments-sentiment.csv" \
  -o data/raw/youtube-comments-sentiment.csv
```

Required columns are
`CommentID`, `CommentText`, `Sentiment`, `PublishedAt`, `VideoID`, and
`AuthorChannelID`. Stable channel IDs identify authors; display names are not used.
Publication timestamps
are converted to UTC (timestamps without a timezone are treated as UTC) and used
only for splitting. Video, author, date, and engagement metadata are excluded
from model inputs. Missing/invalid dates or empty video/author IDs on usable
comments stop preparation because separation cannot be verified for those rows.

`--datasize` is a positive integer targeting **usable development + test comments
after cleaning and all leakage exclusions**. It defaults to `10000`. Preparation
reads a deterministic prefix of the CSV, then reads more records as needed until
the target is reached. Batch sizes adapt to the observed retention rate, so the
result can exceed the target. Multiline comments count as single CSV records.
If the source runs out first, preparation reports the available usable count and
shortfall; it never relaxes date, video, author, or fold constraints. If no valid
split is possible, preparation stops before experiments run.

The cleaner first excludes synthetic comments whose trimmed `CommentID` ends in
`_aug`. These rows never affect deduplication, label conflicts, date/video/author
checks, or any training, validation, or test partition. Preparation reads more
records as needed to meet `--datasize` using original comments only.
It then trims comment whitespace and standardizes the existing positive,
negative, and neutral labels. It removes empty comments (including URL/mention-only
comments), missing/unsupported labels, normalized duplicates, and all copies of
texts with conflicting labels. It also excludes all versions of a reused comment
ID when different texts survive deduplication under that ID. Duplicate comparison ignores case, URLs, mentions,
and repeated whitespace; the earliest dated copy is retained, with source ID as
a deterministic tie breaker. The retained model text preserves casing, punctuation,
URLs, mentions, and emojis. The old emotion map is not used.

Cleaned data is saved as Apache Parquet at `data/processed/clean.parquet` with
columns `id`, `text`, `sentiment`, `published_at`, `video_id`, and `author_id`.
IDs are `youtube_<CommentID>`.
The raw CSV is unchanged. `evidence/prepare_data_counts.json` records the
requested usable target, rows actually read, cleaning counts, class counts, the
usable count, exclusions, shortfall/source exhaustion, and full raw-file SHA-256.
`dropped_augmented_ids` counts synthetic rows removed from the records read;
`after_augmented_removed` counts the original rows before other cleaning steps.
`final` is the number remaining after cleaning; `usable_comments` is the number
actually assigned to development or test. The cleaned file also records the
requested target so the split report can reproduce the audit.

# Baseline Run Routes
Run everything from the repository root.

```bash
python run_all.py                       # target 10,000 usable comments
python run_all.py --datasize 20000      # target 20,000 usable comments
python run_all.py --datasize 100000     # target 100,000 usable comments
python run_all.py --datasize 1000 --skip-b2  # smaller CPU-only baseline run
python run_all.py --skip-b2 --train         # force fresh B1 development training
```

Every run cleans the selected input, regenerates and verifies a deterministic
chronological dev/test split, then runs the baselines and their emoji ablations.
The newest UTC calendar dates form the test set: **every test comment must be
dated strictly after every training/validation comment**. Whole dates stay
together, and the date boundary closest to 20% of cleaned comments is selected without
using sentiment labels; equally close boundaries favor the larger test set.

**Videos and authors must also be disjoint across every evaluation boundary.**
Older comments sharing either `video_id` or `author_id` with any test comment
are assigned `partition=excluded`, `fold=-1`. They remain in the saved split
for auditing and are omitted from training, validation, and testing. The test
cohort keeps its chronological cutoff. This can exclude substantial data, so
the test share of retained comments can be much larger than 20%.

Development uses five stratified group folds (seed 42), all within the older
dates. Comments linked by either a shared video or a shared author, including
transitive links, stay in one fold. At least two dates, all three test classes,
and five independent development groups per class are required; every generated
fold must contain all three classes. Preparation reads more rows when the current
sample cannot support the split; it fails if the source cannot supply a valid
split. Groups and dates are never mixed to balance labels. `--remake-split` is still accepted
for compatibility, but split regeneration is now automatic.

B1 reuses saved development predictions by default. Missing results or results
that do not match the current configuration/split are regenerated automatically.
Add `--train` to force fresh B1 cross-validation, including both emoji ablations.

| Step | Command | Output |
|---|---|---|
| Clean data | `python src/data_cleaning.py --datasize 10000` | `data/processed/clean.parquet`, `evidence/prepare_data_counts.json` |
| Make split (after every cleaning run) | `python src/make_split.py` | `splits/split.csv`, `evidence/split_summary.json` |
| Check split | `python src/check_split.py > evidence/split_check_output.txt` | `All split checks passed.` |
| B1: logistic regression | `python src/baseline_logreg.py` | `evidence/b1_*` |
| B2: TweetEval RoBERTa, zero-shot | `python src/baseline_tweeteval.py` | `evidence/b2_tweeteval_metrics.json`, `evidence/b2_tweeteval_predictions.csv` |
| B1 emoji ablations | `python src/run_b1_emoji_ablation.py` | `evidence/ablations/b1/*` |
| B2 emoji ablations | `python src/run_b2_emoji_ablation.py` | `evidence/ablations/b2/*` |
| Consolidated report | Automatic at the end of `run_all.py` | `evidence/run_summary.csv`, `evidence/run_summary.json` |

All baselines score the dev partition only, load data through `src/data_io.py`,
and compute metrics through `src/metrics.py`. The loaders validate IDs and the
strict date boundary, video/author separation, and fold separation even when
experiment scripts are run directly. `evidence/split_summary.json` records UTC
date ranges, group counts, excluded counts/reasons, the first test date,
`test_fraction_of_cleaned`, and `actual_test_size` (test / (dev + test), excluding
discarded comments).
It also records `usable_comments`, the requested usable target, and any shortfall.
Regenerate both cleaned data and the split when upgrading from an earlier
split policy, then rerun experiments for new scores.

The committed results, `configs/PROTOCOL.md`, and `evidence/EVIDENCE_RECORD.md`
describe the earlier Social Media Sentiments dataset. They are historical results,
not expected YouTube scores. A new run replaces the evidence files for the steps
it executes; rerun any additional experiments before comparing their results on
the new dataset.

## Consolidated results

For development and held-out evaluation results across all models and emoji
conditions, run:

```bash
python run_all.py --datasize 10000 --proposed --final
```

Proposed-model training is **opt-in**. Without `--train`, this command reuses saved
development predictions and loads the final weights from
`checkpoints/proposed_<emoji_mode>_seed<seed>/`. Each checkpoint includes the model,
tokenizer, and `training_record.json`. Missing or incomplete required checkpoints
stop the run before data preparation, with instructions to provide the weights or
use `--train`. Development predictions must match the current data split. Saved
weights must also have a matching `dev_fingerprint` in `training_record.json`,
identifying the training/validation IDs, texts, labels, and folds. Old checkpoints
without this record, or trained on a different split, require retraining with
`--train`; this also applies to `eval-checkpoint`.

To force fresh proposed-model cross-validation, emoji ablations, and final training:

```bash
python run_all.py --datasize 10000 --proposed --final --train
```

Training saves **every final seed and emoji variant** (nine checkpoints with the
default configuration). Earlier runs saved only `proposed_raw_seed42`; that single
checkpoint is sufficient for `eval-checkpoint`, but the full study needs all nine.
Checkpoints are local files excluded from Git.

To evaluate just the existing seed-42 checkpoint in PowerShell:

```powershell
$env:FINAL_EVAL = "1"
python src/proposed_finetune.py eval-checkpoint --path checkpoints/proposed_raw_seed42
```

The standalone `src/proposed_finetune.py final` command also loads saved weights by
default; add `--train` to force retraining. Its `cv` and `ablation` commands require
`--train` because they fit models for each development fold. `run_all.py --proposed`
without `--train` instead validates and reuses their saved out-of-fold predictions.
The flag also forces B1 retraining. B1 automatically trains when its saved models
or development results are missing or stale; the proposed model still requires
explicit `--train` when its weights are missing. B2 uses its pretrained zero-shot
weights. With `--final --train` and no `--proposed`, the proposed models use the
previously selected learning rate while B1 reruns its development and final fits.
Learning-rate selection must carry a matching development fingerprint in
`cv_grid.json`; rerun `cv --train` (or `--proposed --train` through the runner)
after changing the split so tuning cannot reuse future test comments.

`evidence/run_summary.csv` contains nine rows: B1, B2, and proposed, each
with `raw` (emojis kept), `removed`, and `described` (English emoji names).
The companion JSON includes the same rows, grouped class counts, the selected
learning rate/seeds, input provenance, the split audit (including excluded
comments), and metric definitions.

Each row includes:

- `dev_positive`, `dev_negative`, `dev_neutral`, `dev_total`, and `dev_emoji_posts`.
- The corresponding `test_*` counts for the held-out evaluation partition.
- `dev_macro_f1` and `test_macro_f1`.
- `dev_accuracy` and `test_accuracy` across all posts, including neutral posts.
- `dev_emoji_accuracy` and `test_emoji_accuracy` restricted to posts that contained
  emojis in the **original cleaned text**, even for removed/described conditions.
- `dev_status`, `test_status`, and run counts so missing results are explicit.

All scores range from 0 to 1. Development scores pool the out-of-fold predictions.
Proposed-model scores average the per-seed metrics at the selected learning rate;
class and emoji counts count each post once. An emoji subset with zero posts has
blank CSV/null JSON accuracy. Saved predictions must match the current partition's
IDs, labels, and folds; incomplete seed sets are rejected.

Without `--final`, test metrics remain blank while evaluation class counts are
still included. Without `--proposed`, proposed results remain blank unless the
final-evaluation route is requested. `--skip-b2` leaves B2 results blank and skips
its ablations. Final evaluation now evaluates both baseline ablations as well.
Rebuild the report from existing predictions with `python src/run_summary.py`,
adding the same `--proposed` / `--skip-b2` flags; to include test results, add
`--final` and set `FINAL_EVAL=1`.

Final aggregation uses only the seeds in `configs/proposed_finetune.json`;
`src/final_eval.py --seeds 44` can override that selection. Prediction files from
unselected seeds may remain on disk and are ignored. Every selected file must
exist and match the current test IDs, labels, and folds. Development figures
likewise use only the seeds recorded for the selected learning rate in `cv_grid.json`.

To finish reporting after model evaluation has already completed, without
repeating training or inference, run in PowerShell:

```powershell
$env:FINAL_EVAL = "1"
python src/final_eval.py --aggregate-only
python src/run_summary.py --proposed --final
python src/make_figures.py
```


## B1 implementation and reproduction

The B1 entry point listed above, `src/baseline_logreg.py`, runs the scikit-learn
TF-IDF/logistic-regression baseline. It uses the existing `load_dev` and
`cv_report` functions. `python run_all.py --skip-b2` runs data preparation,
split generation and checks, and B1. B1 was also verified with Python 3.13.7 on Windows.

Run the focused checks with `python -m unittest discover -s tests -v`.
The fixed settings are in `configs/baseline_logreg.json`.
When development results are missing/stale or `--train` is supplied, a fresh
pipeline is fitted on four dev folds and scored on the fifth for each of the five
saved folds. Otherwise the saved predictions and metrics are reused. IDs, labels,
folds, emoji mode, configuration, and probabilities are checked before reuse;
newly generated results also record a fingerprint of development text and labels.
A convergence warning stops a new fit.

Final evaluation saves the complete TF-IDF vocabulary/IDF values and logistic
regression classifier as `checkpoints/b1/raw.joblib`, `removed.joblib`, and
`described.joblib`. It loads matching saved pipelines by default and automatically
trains/saves any missing or stale pipeline on all development posts. A change to
the development data, folds, or configuration invalidates the cached pipeline.
These checkpoints are excluded from Git. Fold models are not saved; development
evaluation reuses the out-of-fold predictions instead.

`--train` is supported by `run_all.py`, `src/baseline_logreg.py`,
`src/run_b1_emoji_ablation.py`, and `src/final_eval.py`. It forces fresh fits for the
B1 stages that each command runs. `src/final_eval.py --aggregate-only` only rebuilds
the result tables from predictions and performs no model training or loading.
It still requires `FINAL_EVAL=1` to validate predictions against the current test partition.

B1 writes directly to `evidence/`, producing `b1_logreg_predictions.csv`
(one held-out prediction per dev comment, with `p_negative`, `p_neutral`, and `p_positive`)
and `b1_logreg_metrics.json` (shared
pooled/per-fold metrics, evaluation count, configuration, data/split identifiers,
runtime, CPU information, and output paths). A fresh development run replaces
these two files. Reports use B2's `pooled` and `per_fold_macro_f1*` fields.

The additional `binary_pos_neg_vs_B0` diagnostic uses the same shared scorer as
B2. It excludes true-neutral posts, compares the positive and negative
probabilities (ties predict negative), and reports accuracy over the positive
and negative development comments. The three-class predictions and primary macro-F1 remain unchanged.
The Stanford 83% result is historical context on different data, not a directly
comparable benchmark. `python src/baseline_logreg.py --train` regenerates the predictions,
probabilities, and metrics from the five saved development folds.

Loader clarification: `load_dev` reads the cleaned Parquet file internally,
then returns the dev rows. Only those returned rows enter B1 training and scoring.
