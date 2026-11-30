# splits/
 
This folder holds the saved record of which post belongs to which partition. It is the source of truth for every experiment. Do not edit files here by hand.
 
## Files
 
| File | Contents |
|---|---|
| `split.csv` | One row per post, with columns `id`, `partition`, `fold` |
 
### Columns
 
| Column | Values | Meaning |
|---|---|---|
| `id` | `youtube_<CommentID>` | Source comment ID from `data/processed/clean.parquet` |
| `partition` | `dev`, `test`, or `excluded` | Development, protected final evaluation, or older comments excluded because their video/author occurs in test |
| `fold` | `0` to `4` for dev posts, `-1` otherwise | Cross-validation fold in which the post's entire video/author group is held out |
 
The file contains IDs and assignments only, with no post text and no labels. Join it to `data/processed/clean.parquet` on `id` to get text and labels.
 
## How it was made
 
```bash
python src/data_cleaning.py --datasize 10000  # target 10,000 usable dev + test comments
python src/make_split.py        # writes splits/split.csv and evidence/split_summary.json
python src/check_split.py > evidence/split_check_output.txt
```
 
| Setting | Value |
|---|---|
| Seed | 42 for development fold assignment only |
| Test partition | Newest UTC calendar dates, with the whole-day boundary closest to 20% of cleaned comments |
| Development partition | Older comments whose videos AND authors are absent from test; stratified 5-fold group cross-validation |
| Excluded partition | Older comments sharing a video OR author with any test comment; never used in experiments |
| Ordering | Split by `published_at` in UTC; sort by `id` for deterministic fold assignment/output |

Every test date must be strictly later than every training/validation date.
Comments from the same UTC date never cross the dev/test boundary, even when
their times differ. The cutoff uses dates and row counts only, with ties favoring
the larger test partition. After selecting this test cohort, older overlapping
comments are excluded. The resulting test share of retained data can be much
larger than 20%, and exclusions are reported explicitly.

No `video_id` or `author_id` may appear in both development and test. Within
development, connected components formed by either shared ID stay in one fold;
for example, an author commenting on two videos links their development comments
into one component. Thus both videos and authors are disjoint between the
training rows and held-out fold in every CV run. Samples lacking two dates,
all three test classes, or five independent development groups per class fail
unless more raw records can supply enough independent groups. Preparation keeps
reading until the usable target is met or the source ends. Generated folds must
each have all three classes; these checks are never relaxed to meet a size target.
 
`run_all.py` always regenerates and verifies this split after cleaning.
The earlier social-media experiment protocol is preserved in `configs/PROTOCOL.md`.
 
## Data version this split depends on
 
The active input is `data/raw/youtube-comments-sentiment.csv`. IDs derive from
the source `CommentID`. The cleaner excludes IDs ending in `_aug` before splitting,
so no augmented comments enter development, test, or the excluded partition.
IDs stay stable for retained comments when the input
target changes. Partition and fold assignments depend on the complete selected
dataset, so changing `--datasize`, the CSV, or cleaning rules requires a new split.

`evidence/prepare_data_counts.json` records the input hash, requested usable count,
raw rows read, cleaned and usable counts, source exhaustion, and any shortfall.
The cleaned Parquet file preserves the requested target as metadata.
`evidence/split_summary.json` records the actual partition
and class counts, UTC timestamp ranges, first test date, video/author counts,
development component count, and exclusions (shared video, shared author, both).
`actual_test_size` is test / (dev + test); `test_fraction_of_cleaned` includes
excluded rows in its denominator. All cleaned IDs remain accounted for in the CSV.
`usable_comments` is dev + test; it is compared with `requested_usable_comments`
to report `shortfall`. Reading more raw records can therefore produce a cleaned
file and split CSV larger than `--datasize`, while the usable count targets that value.
The loaders reject mismatched IDs, absent/invalid metadata, date overlap, shared
videos/authors across dev/test, or shared videos/authors across development folds.
Date/video/author metadata and excluded rows are not returned to models.
Existing predictions and checkpoints must match the new development
partition before reuse.
 
## Verifying a rerun
 
1. Regenerate the split with `python src/make_split.py`.
2. Run `python src/check_split.py` to check ID coverage, duplicate leakage,
   strict chronological separation, video/author separation across every boundary,
   class coverage, excluded-row accounting, and deterministic reconstruction.
3. Identical input files and `--datasize` values should produce identical split files.

## Test partition rule
 
Experiment scripts must not load rows with `partition == test` until the final evaluation. Scripts for baselines should filter to `partition == dev` only.
