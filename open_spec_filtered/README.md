# Filtered OpenSpec inputs

This folder contains English-filtered, content-bearing OpenSpec Parquet files
prepared for document-level analysis. They are derived inputs for replication
experiments; they are not the complete SpecMine OpenSpec release.

## Files

| File | Intended contents | Approximate size |
|---|---|---:|
| `english_proposals.parquet` | English-filtered OpenSpec proposal artifacts. | 108 MB |
| `english_designs.parquet` | English-filtered OpenSpec design artifacts. | 203 MB |
| `english_tasks.parquet` | English-filtered OpenSpec task-list artifacts. | 136 MB |

Each file is a Parquet table and should be read with pandas, Polars, or
DuckDB. The files are suitable for scripts that expect a text `content` column
and associated artifact metadata. Use the repository-level
[`DATA_DICTIONARY.md`](../DATA_DICTIONARY.md) to interpret shared SpecMine
fields, and inspect the actual Parquet schema before writing a new analysis.

## Relationship to the full dataset

The complete OpenSpec artifact table is
[`../data/openspec_artifact_files.parquet`](../data/openspec_artifact_files.parquet).
It contains proposals, designs, and task lists together with their content and
metadata. The files in this folder are smaller, filtered derivatives intended
to make English-language experiments easier to reproduce and download.

Use the full table when an analysis requires all OpenSpec artifacts or needs to
reconstruct the filtering step. Use these files when reproducing an experiment
whose input is explicitly one of the three filtered subsets.

## Reproducing TF-IDF analyses

From the repository root, install the analysis dependencies:

```bash
python -m pip install pandas pyarrow scikit-learn langdetect
```

The content-based TF-IDF driver is
[`../scripts/tfidf_content_parquet.py`](../scripts/tfidf_content_parquet.py).
For a reproducible random sample of proposals:

```bash
python scripts/tfidf_content_parquet.py \
  --input open_spec_filtered/english_proposals.parquet \
  --sample-size 600 \
  --sample-mode random \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/filtered_english_proposals.csv
```

For a proportional sample within an artifact-type column, use stratified
sampling only when the downloaded table contains the selected grouping column:

```bash
python scripts/tfidf_content_parquet.py \
  --input open_spec_filtered/english_tasks.parquet \
  --sample-size 600 \
  --sample-mode stratified \
  --group-column kind \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/filtered_english_tasks.csv
```

The script samples before applying its optional language filter. Consequently,
the final number of retained documents may be lower than `--sample-size`.
Record the input filename, sample mode, sample size, grouping column, random
seed, language thresholds, and output filename with every rerun.

## Reproducing boilerplate analyses

The proposal-level boilerplate script can consume the filtered proposal table
directly. Explicitly pass the input and output paths rather than relying on its
defaults:

```bash
python scripts/teammate_boilerplate_experiment.py \
  --input open_spec_filtered/english_proposals.parquet \
  --output-dir Results/teammate_boilerplate_results \
  --sample-size 2000 \
  --random-state 0 \
  --minimum-repositories 10 \
  --top-n 50
```

This produces heading frequencies, repeated-line tables, detected boilerplate
terms, document-level boilerplate percentages, before/after TF-IDF summaries,
and a run summary. The script expects fields including `content`, `repo_name`,
`id`, and `content_sha`; check the schema if using a derivative file created by
another pipeline.

The grouped experiment in
[`../scripts/grouped_boilerplate_experiment.py`](../scripts/grouped_boilerplate_experiment.py)
currently reads the full root-level OpenSpec and broad-census inputs by
default. It is therefore not reproduced from this folder unless its input
paths and loading logic are intentionally changed and documented.

## Reproducibility requirements

- Preserve the Parquet files without sorting, rewriting, or concatenating them;
  sampling is sensitive to row order.
- Record Python and package versions, especially `pandas`, `pyarrow`,
  `scikit-learn`, and `langdetect`.
- Keep generated outputs in `Results/` and identify them as derived results,
  not replacement inputs.
- Do not infer that the files contain every OpenSpec artifact from their names;
  they are filtered subsets and should be used only for the analyses that cite
  them as inputs.

## Quick inspection

```python
import pandas as pd

for path in [
    "open_spec_filtered/english_proposals.parquet",
    "open_spec_filtered/english_designs.parquet",
    "open_spec_filtered/english_tasks.parquet",
]:
    table = pd.read_parquet(path)
    print(path, table.shape)
    print(table.columns.tolist())
```
