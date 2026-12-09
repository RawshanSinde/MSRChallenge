Comparative analysis code files are to be run after running the initial analysis code, in the following order. 

1. spec_files_filtering : filters spec_files for English only content. To run, use the training data from the spec_files dataset. 

2. main_spec_files : merges cleaned spec_files with spec_links and English content files. To run this file, you need English filtered spec_files produced by spec_files_filtering, as well as english design files, english task files, and english proposal files, which can be accessed from the open_specs_filtered file. 

3. spec_repo_code : runs analysis on merged content for files characteristics, takes the merged content from main_spec_files

4. spec_files_comparison_by_tool : takes files from grouped_boilerplate_results, and in particular, the boilerplate_percentages files produced by the TFIDF analysis of each tool
