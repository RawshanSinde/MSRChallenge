The analysis code files are to be run in the following order.

1. language_filter : filters OpenSpec proposal, design, and task files for English only content. To run, down the 
openspec_artifact_files.parquet file from the SpecMine dataset first. Then, run the filter script for each file type by changing the line file_type = "design.md"
for each spec type (e.g., "tasks.md" for task files and "proposal.md" for proposal files).

2. open_spec_code : runs the structural and textual boilerplate analysis and calculates boilerplate percentages for each specification type. 
To run, use the English filtered files produced by language_filter. Update the line file_type = "design.md" for each spec type
(e.g., "tasks.md" for task files and "proposal.md" for proposal files).

3. visuals: creates the graphs for the boilerplate distribution, boilerplate comparison, and threshold analysis figures.
