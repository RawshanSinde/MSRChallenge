
# Results

This folder contains the tabular outputs used to inspect SpecMine artifacts,
measure boilerplate, and compare TF-IDF runs. The CSV files are derived
artifacts, not the raw corpus. To regenerate them, download the corresponding
input Parquet/JSONL files, the scripts in [`../scripts/`](../scripts/), and
follow the commands in [`../README.md`](../README.md).

## How to use this folder in a replication package

1. Download the complete Figshare package while preserving this directory
   structure.
2. Keep the input data files at the paths expected by the scripts, or pass
   explicit paths on the command line.
3. Re-run the analysis with the recorded random seed and sample parameters.
4. Compare the regenerated CSVs with the files in this folder. Small changes
   in dependency versions can affect floating-point TF-IDF scores or language
   detection, so compare row counts, columns, sampled identifiers, and summary
   values as well as exact bytes.

The scripts use row order in Parquet files when selecting samples. Do not
rewrite, sort, or concatenate the input files before replication unless you
intend to create a new experiment.

## File groups

### Descriptive summaries

These files summarize artifact composition and boilerplate by role, kind, or
repository owner:

- `role_percentages.csv`: percentage of records by `spec_role`. The current
  columns are `spec_role` and `percentage`; percentages are already expressed
  on a 0–100 scale and should sum to approximately 100.
- `kind_percentages.csv`: percentage of records by artifact type.
- `owner_percentages.csv`: percentage of records by repository owner type.
- `role_avg.csv`, `kind_avg.csv`, and `owner_avg_boilerplate.csv`: average
  boilerplate measures grouped by role, kind, or owner type.
- `highest_boilerplate_and_role.csv`,
  `highest_boilerplate_and_kind.csv`, and
  `highest_boilerplate_and_bytes.csv`: row-level records ranked by
  boilerplate percentage, with the grouping variable needed for inspection.

For example, `role_percentages.csv` is an interpretation aid rather than a
document-level dataset: it tells you how the analyzed records are distributed
across roles, but it does not identify the individual proposals included in
each category.

### Boilerplate-analysis outputs

The `grouped_boilerplate_results/` and `teammate_boilerplate_results/`
subfolders contain intermediate and final outputs from repeated-line,
repeated-heading, boilerplate-percentage, and before/after TF-IDF analyses.
Their recurring columns have these meanings:

- `heading_frequencies.csv`: heading occurrence counts.
- `repeated_lines.csv`: normalized lines repeated within the analyzed sample.
- `cross_repository_repeated_lines.csv`: repeated lines occurring across the
  minimum number of repositories.
- `common_template_headings.csv`: headings present in at least half of the
  analyzed sample.
- `detected_boilerplate_terms.csv`: terms collected from repeated lines and
  common headings.
- `boilerplate_percentages.csv`: document-level structural and textual
  boilerplate counts and percentages.
- `tfidf_before_after.csv`: top terms before and after boilerplate terms are
  added to the stopword list.
- `summary.csv`, `group_summary.csv`: sample sizes and aggregate diagnostics
  needed to check that a run used the intended data and parameters.

The `teammate_boilerplate_results_r2/` folder is a second run/configuration;
do not combine it with `teammate_boilerplate_results/` without recording which
configuration produced each table.

### TF-IDF experiment outputs

The `tfidf_experiment_results/` subfolder contains document-level TF-IDF
outputs and cross-run summaries. A document-level output generally includes
an identifier, the selected term, and its `tfidf_score`; comparison files add
document frequency, mean score, maximum score, and document-frequency ratio.

The primary input/output pair for content-bearing Parquet files is:

```bash
python scripts/tfidf_content_parquet.py \
  --input english_proposals-2.parquet \
  --sample-size 600 \
  --sample-mode random \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/tfidf_english_proposals_2.csv

python scripts/tfidf_content_parquet.py \
  --input openspec_artifact_files.parquet \
  --sample-size 600 \
  --sample-mode stratified \
  --group-column kind \
  --random-state 42 \
  --language en \
  --output Results/tfidf_experiment_results/tfidf_openspec_artifacts.csv
```

The language-filtered runs use `langdetect`, a minimum language probability,
and a minimum Latin-letter ratio. The selected sample is filtered after
sampling; the input Parquet files are not modified.

## Provenance and limitations

Every result should be interpreted together with its input dataset, command
line, random seed, and dependency versions. A CSV in this folder alone is not
sufficient to reconstruct the sample. The root repository README describes the
SpecMine schema and licensing context; [`DATA_DICTIONARY.md`](../DATA_DICTIONARY.md)
defines source columns used by the analyses.
