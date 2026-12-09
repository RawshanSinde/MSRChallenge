
# Figures

This folder contains the figures supplied with the replication package. Each
figure is a presentation artifact generated from CSV results; the underlying
tables in [`../Results/`](../Results/) should be used for numerical checking.

## Download and viewing guidance

- PNG files are convenient for previews and web-based Figshare viewing.
- PDF files are vector versions intended for papers, inspection, and
  publication-quality reuse.
- The PNG and PDF files with the same basename represent the same figure.
- A figure should not be treated as the raw data: use the corresponding CSV in
  `Results/` to reproduce values or perform new statistical summaries.

## Figure inventory

### Artifact-composition and boilerplate figures

These PNG figures summarize the broader artifact and boilerplate analyses:

- `Proposals_by_role.png`: proposal distribution by specification role.
- `proposals_by_owner_type.png`: proposal distribution by repository owner
  type.
- `all_bp_by_tool.png`: boilerplate comparison across tools.
- `st_bp_by_tool.png`: structural/textual boilerplate comparison across tools.
- `boilerplate_by_role.png`: boilerplate comparison by specification role.
- `boilerplate_by_owner_type.png`: boilerplate comparison by repository owner
  type.

The source tables for these figures are in `Results/`, especially the
role/kind/owner percentage and average tables and the boilerplate result
subfolders. Check the figure caption or accompanying paper for the exact
filtering and aggregation used for each overview figure.

### TF-IDF figures

The following figures are generated from the TF-IDF comparison and
boilerplate-analysis CSVs:

- `tfidf_experiment_comparison.png` / `.pdf`: leading terms in random and
  stratified specification-file samples.
- `tfidf_content_comparison.png` / `.pdf`: leading terms in English proposals
  and OpenSpec artifacts.
- `tfidf_before_after.png` / `.pdf`: proposal vocabulary before and after
  boilerplate-term filtering.
- `tfidf_by_file_type.png` / `.pdf`: remaining vocabulary for OpenSpec
  proposals, designs, and tasks.
- `tfidf_spec_files_rows_150_300.png` / `.pdf`: term and tool-coverage view
  for English specification-file rows 150–300.

## Reproducing the TF-IDF figures

Install the analysis and plotting dependencies:

```bash
python -m pip install pandas pyarrow scikit-learn langdetect matplotlib
```

The plotting code is [`../scripts/tfidf_visuals.py`](../scripts/tfidf_visuals.py).
It consumes the TF-IDF comparison CSVs and boilerplate result tables. The
current script preserves the original experiment's path assumptions: it
expects those input CSVs relative to the script's `BASE` directory and writes
figures to a `figures` directory beside the script. In a fresh Figshare
download, update the `BASE`/input paths to point to `../Results/` and set the
output directory to this folder before running it, or run the script from a
copy arranged with those paths.

The expected input tables include:

- `Results/tfidf_experiment_results/tfidf_spec_files_experiment_comparison.csv`
- `Results/tfidf_experiment_results/tfidf_content_experiment_comparison.csv`
- `Results/teammate_boilerplate_results/tfidf_before_after.csv`
- `Results/grouped_boilerplate_results/group_tfidf_before_after.csv`
- `Results/tfidf_experiment_results/tfidf_spec_files_english_rows_150_300.csv`

If only the supplied figures are needed, the plotting dependencies and script
are optional; the image and PDF files can be viewed without executing Python.

## Reproducibility note

Figures may depend on the exact saved result tables, sample sizes, random
seeds, stopword lists, and library versions. Preserve the CSV inputs and the
commands used to produce them when creating a new Figshare version.
