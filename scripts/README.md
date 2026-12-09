# Scripts

This folder contains the analysis and plotting programs for the replication
package. Run commands from the repository root so relative paths resolve as
shown below. The scripts are designed to regenerate the CSVs in
[`../Results/`](../Results/) and the figures in [`../figures/`](../figures/).

## Environment

Use Python 3.10+ and install the packages required by the analyses:

```bash
python -m pip install pandas pyarrow scikit-learn langdetect matplotlib
```

`duckdb` is optional for querying the Parquet corpus but is not required by
the scripts in this folder. For a formal replication, record the Python
version and exact package versions in the Figshare package or supplementary
materials.

## Script overview

### `tfidf_content_parquet.py`

Runs the cleaned TF-IDF analysis on a Parquet file that contains a text column,
normally `content`. It supports random or stratified reservoir sampling,
English-language filtering, domain-specific stopwords, and top-term output.

Required input columns depend on the dataset, but the script can use:
`content`, `id`, `repo_name`, `file_path`, `kind`, `spec_tool`, `spec_role`,
`n_tasks`, `n_tasks_done`, and `n_code_refs` when present.

Example:

```bash
python scripts/tfidf_content_parquet.py \
  --input english_proposals-2.parquet \
  --sample-size 600 \
  --sample-mode random \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/tfidf_english_proposals_2.csv
```

For stratified OpenSpec sampling, add
`--sample-mode stratified --group-column kind`. The output contains one row per
retained document-term pair and includes `source_row_number`, `term`, and
`tfidf_score` plus available metadata.

### `tfidf_spec_files.py`

Computes TF-IDF terms for the broad `spec_files` table by joining metadata from
`data/spec_files.parquet` with Markdown text in `specs.jsonl.gz`. It supports
row ranges, random samples, stratified samples by `spec_tool`, English
filtering, and top-term output.

Example:

```bash
python scripts/tfidf_spec_files.py \
  --spec-files data/spec_files.parquet \
  --spec-text specs.jsonl.gz \
  --stratified-sample 600 \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/tfidf_spec_files_stratified_600.csv
```

The helper functions and domain stopword list in this module are also imported
by `tfidf_content_parquet.py`; keep both files together.

### `compare_tfidf_runs.py`

Aggregates saved TF-IDF output files by term and reports document frequency,
mean TF-IDF, maximum TF-IDF, and document-frequency ratio. It accepts outputs
from either TF-IDF script as long as each file contains a supported document
identifier (`file_url_sha16`, `id`, or `source_row_number`), `term`, and
`tfidf_score`.

Example:

```bash
python scripts/compare_tfidf_runs.py \
  Results/tfidf_experiment_results/tfidf_spec_files_random_1000_seed7.csv \
  Results/tfidf_experiment_results/tfidf_spec_files_stratified_1200_seed21.csv \
  --top-n 25 \
  --output Results/tfidf_experiment_results/tfidf_range_comparison.csv
```

### `teammate_boilerplate_experiment.py`

Samples proposal documents from a content-bearing Parquet file and measures
repeated lines, common headings, cross-repository boilerplate, boilerplate
percentages, and TF-IDF before and after filtering detected boilerplate terms.

Example:

```bash
python scripts/teammate_boilerplate_experiment.py \
  --input english_proposals.parquet \
  --sample-size 2000 \
  --random-state 0 \
  --minimum-repositories 10 \
  --top-n 50 \
  --output-dir Results/teammate_boilerplate_results
```

### `grouped_boilerplate_experiment.py`

Runs the same style of boilerplate analysis separately by OpenSpec artifact
kind and broad-census tool. It reads `openspec_artifact_files.parquet`,
`data/spec_files.parquet`, and `specs.jsonl.gz`.

Example:

```bash
python scripts/grouped_boilerplate_experiment.py \
  --output-dir Results/grouped_boilerplate_results \
  --open-spec-sample-per-kind 1000 \
  --broad-sample-per-tool 300 \
  --random-state 42 \
  --minimum-repositories 2 \
  --top-n 30
```

The output directory contains one subdirectory per artifact kind/tool plus
aggregate files such as `group_summary.csv` and
`group_tfidf_before_after.csv`.

### `tfidf_visuals.py`

Creates the TF-IDF PNG/PDF figures in [`../figures/`](../figures/). It is a
figure-generation script rather than a statistical analysis script. It reads
saved comparison tables and selected boilerplate outputs, so those CSVs must
already exist before it is run.

The script currently contains fixed path assumptions inherited from the
experiment. In a fresh Figshare download, update its input paths to the
`Results/` subfolders and its output directory to `figures/` before execution;
see [`../figures/README.md`](../figures/README.md) for the required input list.

## Replication conventions

- Run from the repository root.
- Preserve input Parquet row order.
- Record every random seed, sample size, grouping column, language threshold,
  and output path.
- Do not treat generated CSVs as source data; they are validation outputs.
- Compare both output schema and numerical summaries when checking a rerun.
- Keep `tfidf_spec_files.py` beside `tfidf_content_parquet.py` because the
  latter imports its stopwords and filtering functions.
