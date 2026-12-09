import pandas as pd
import nltk
import re
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from pathlib import Path

# Analysis Settings, change as needed
file_type = "design.md"
sample_size = None
minimum_repos = 5
exclude_code_blocks = True
minimum_heading_percentage = 0.20

file_names = {
    "proposal.md": "proposals",
    "tasks.md": "tasks",
    "design.md": "designs"
}

file_name = file_names[file_type]
file_df = pd.read_parquet(f"english_{file_name}.parquet")

print("File type:", file_type)
print("Number of English files:", len(file_df))
print("Minimum repositories:", minimum_repos)
print("Minimum heading percentage:", minimum_heading_percentage * 100)
print("Exclude code blocks:", exclude_code_blocks)

nltk.download("stopwords")
stop_words = stopwords.words("english")
tokenizer = RegexpTokenizer(r'\w+')

def process_text(text):
    tokenizer = RegexpTokenizer(r'\w+')
    words = tokenizer.tokenize(text.lower())

    words = [
        word for word in words
        if word not in stop_words
    ]

    # Remove single-character tokens and numbers
    words = [
        word for word in words
        if len(word) > 1 and not word.isdigit()
    ]

    return words

# Normalize lines to compare text with minor formatting differences
def normalize_line(line):
    tokenizer = RegexpTokenizer(r'\w+')
    words = tokenizer.tokenize(line.lower())

    return " ".join(words)

# Normalize headings by removing Markdown symbols and section numbers
def normalize_heading(line):
    heading = line.lstrip("#").strip().lower()

    # Remove leading section numbers
    heading = re.sub(r"^\d+(\.\d+)*[.)]?\s+", "", heading)

    return heading

# Remove fenced code blocks from text used for boilerplate detection
def remove_code_blocks(text):
    return re.sub(r"```.*?```", "\n", text, flags=re.DOTALL)

# Create results folder
if sample_size is None:
    results_folder = f"results/{file_name}"
else:
    results_folder = f"results/{file_name}_sample_{sample_size}"

Path(results_folder).mkdir(parents=True, exist_ok=True)

# Select the full dataset or a random sample of files
if sample_size is None:
    sample = file_df.copy()
else:
    sample = file_df.sample(n=sample_size, random_state=42)

# Count unique file contents
unique_count = sample["content_sha"].nunique()

# Identify files with identical content
duplicate_files = sample[sample["content_sha"].duplicated(keep=False)]

# Identify identical files appearing in different repositories
cross_repo_duplicates = []

for content_sha in duplicate_files["content_sha"].unique():
    matching_files = duplicate_files[
        duplicate_files["content_sha"] == content_sha
        ]

    repo_count = matching_files["repo_name"].nunique()

    if repo_count >= 2:
        cross_repo_duplicates.append([
            content_sha,
            len(matching_files),
            repo_count
        ])

# Store cross-repository duplicate results
cross_repo_duplicates_df = pd.DataFrame(
    cross_repo_duplicates,
    columns=[
        "content_sha",
        "number_of_files",
        "number_of_repositories"
    ]
)

# Save cross-repository duplicate results
cross_repo_duplicates_df.to_csv(f"{results_folder}/cross_repo_duplicates.csv", index=False)

# Get details of files duplicated across repositories
cross_repo_duplicate_details = duplicate_files[
    duplicate_files["content_sha"].isin(
        cross_repo_duplicates_df["content_sha"]
    )
]

cross_repo_duplicate_details = cross_repo_duplicate_details.sort_values(by="content_sha")

# Save duplicate file details
cross_repo_duplicate_details[["id", "repo_name", "file_path", "content_sha", "content"]
].to_csv(f"{results_folder}/duplicate_details.csv", index=False)

# Remove duplicate files
original_sample_size = len(sample)
sample = sample.drop_duplicates(subset=["content_sha"], keep="first").copy()

# Prepare content for boilerplate detection
if exclude_code_blocks:
    sample["analysis_content"] = sample["content"].apply(remove_code_blocks)
else:
    sample["analysis_content"] = sample["content"]

print("\nFiles selected:", original_sample_size)
print("Duplicates removed:", original_sample_size - len(sample))
print("Files after deduplication:", len(sample))
print("Repositories:", sample["repo_name"].nunique())

# Bag of words:
print("\nAnalyzing word frequencies...")  # progress markers

# Preprocess each file and convert tokens back into text
processed_text = []

for text in sample["content"]:
    words = process_text(text)
    processed_text.append(" ".join(words))

vectorizer = CountVectorizer(max_features=1000)
X = vectorizer.fit_transform(processed_text)

# Count the total number of times each word appears
word_counts = X.sum(axis=0)
words = vectorizer.get_feature_names_out()
counts = []

for i in range(len(words)):
    counts.append([words[i], word_counts[0, i]])

# Store and sort total word frequencies
count_df = pd.DataFrame(counts, columns=["word", "count"])
count_df = count_df.sort_values(by="count", ascending=False)

# Count how many files contain each word
document_counts = (X > 0).sum(axis=0)
doc_counts = []

for i in range(len(words)):
    doc_counts.append([words[i], document_counts[0, i]])

# Store and sort document frequencies
doc_count_df = pd.DataFrame(doc_counts, columns=["word", "number_of_files"])
doc_count_df = doc_count_df.sort_values(by="number_of_files", ascending=False)

# Markdown heading analysis part:
print("Analyzing headings...")

heading_counts = {}

for text in sample["analysis_content"]:
    headings = []

    for line in text.split("\n"):
        line = line.strip()

        if line.startswith("#"):
            heading = normalize_heading(line)

            # Keep headings containing only ASCII characters
            if heading.isascii():
                headings.append(heading)

    # Count each heading once per file
    for heading in set(headings):
        if heading in heading_counts:
            heading_counts[heading] += 1
        else:
            heading_counts[heading] = 1

heading_df = pd.DataFrame(heading_counts.items(), columns=["heading", "number_of_files"])
heading_df = heading_df.sort_values(by="number_of_files", ascending=False)

# Calculate the percentage of words in Markdown headings
heading_percentages = []

for index, row in sample.iterrows():
    text = row["content"]
    analysis_text = row["analysis_content"]

    total_words = len(tokenizer.tokenize(text))
    heading_words = 0

    for line in analysis_text.split("\n"):
        line = line.strip()

        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            heading_words += len(tokenizer.tokenize(heading))

    if total_words > 0:
        percentage = (heading_words / total_words) * 100
        heading_percentages.append(percentage)

# Calculate the average percentage across files
average_percentage = sum(heading_percentages) / len(heading_percentages)

# Repeated lines of text analysis part:
print("Analyzing repeated lines...")
line_counts = {}

for text in sample["analysis_content"]:
    lines = []

    for line in text.split("\n"):
        line = line.strip().lower()

        # Ignore headings and lines with fewer than 4 words
        if len(normalize_line(line).split()) >= 4 and not line.startswith("#"):
            lines.append(line)

    # Count each line once per file
    for line in set(lines):
        if line in line_counts:
            line_counts[line] += 1
        else:
            line_counts[line] = 1

# Keep lines appearing in at least 2 files
repeated_counts = []

for line in line_counts:
    if line_counts[line] >= 2:
        repeated_counts.append([
            line,
            line_counts[line]
        ])

# Store and sort repeated lines
repeated_df = pd.DataFrame(repeated_counts, columns=["line", "number_of_files"])
repeated_df = repeated_df.sort_values(by="number_of_files", ascending=False)

# Free up memory used by the original line counts
del line_counts

# Get lines appearing in at least two files
repeated_lines = set(repeated_df["line"])

# Count how many different repositories contain each repeated line
line_repos = {}

for index, row in sample.iterrows():
    repo = row["repo_name"]
    text = row["analysis_content"]

    for line in text.split("\n"):
        line = line.strip().lower()

        # Only track lines that appear in at least two files
        if line in repeated_lines:

            if line not in line_repos:
                line_repos[line] = set()

            line_repos[line].add(repo)

# Store the number of repositories containing each line
line_repo_counts = []

for line in line_repos:
    line_repo_counts.append([
        line,
        len(line_repos[line])
    ])

repo_df = pd.DataFrame(line_repo_counts, columns=["line", "number_of_repositories"])

# Keep lines appearing in at least 2 repositories
repo_df = repo_df[repo_df["number_of_repositories"] >= 2]
repo_df = repo_df.sort_values(by="number_of_repositories", ascending=False)

# Compare repeated lines within and across repositories
within_repo_lines = 0
across_repo_lines = 0

for line in repeated_df["line"]:
    if len(line_repos[line]) >= 2:
        across_repo_lines += 1
    else:
        within_repo_lines += 1

# Normalized repeated line analysis:
print("Analyzing normalized lines...")
normalized_line_counts = {}

# Count how many files contain each normalized line
for text in sample["analysis_content"]:
    lines = []

    for line in text.split("\n"):
        line = line.strip()

        # Ignore Markdown headings
        if line.startswith("#"):
            continue

        normalized_line = normalize_line(line)

        # Ignore lines with fewer than 4 words
        if len(normalized_line.split()) >= 4:
            lines.append(normalized_line)

    # Count each normalized line once per file
    for line in set(lines):
        if line in normalized_line_counts:
            normalized_line_counts[line] += 1
        else:
            normalized_line_counts[line] = 1

# Keep normalized lines appearing in at least two files
repeated_normalized_lines = set()

for line in normalized_line_counts:
    if normalized_line_counts[line] >= 2:
        repeated_normalized_lines.add(line)

# Remove counts for lines that do not repeat
normalized_line_counts = {
    line: normalized_line_counts[line]
    for line in repeated_normalized_lines
}

# Count repositories containing each repeated normalized line
normalized_line_repos = {}

for index, row in sample.iterrows():
    repo = row["repo_name"]
    text = row["analysis_content"]

    for line in text.split("\n"):
        line = line.strip()

        if line.startswith("#"):
            continue

        normalized_line = normalize_line(line)

        if normalized_line in repeated_normalized_lines:

            if normalized_line not in normalized_line_repos:
                normalized_line_repos[normalized_line] = set()

            normalized_line_repos[normalized_line].add(repo)

# Store normalized lines appearing across repositories
normalized_counts = []

for line in normalized_line_repos:
    repo_count = len(normalized_line_repos[line])

    if repo_count >= 2:
        normalized_counts.append([
            line,
            normalized_line_counts[line],
            repo_count
        ])

normalized_df = pd.DataFrame(
    normalized_counts,
    columns=[
        "line",
        "number_of_files",
        "number_of_repositories"
    ]
)

normalized_df = normalized_df.sort_values(by="number_of_repositories", ascending=False)

# Compare different repository thresholds
threshold_results = []

for threshold in [2, 3, 5, 10, 20, 50]:
    count = len(normalized_df[normalized_df["number_of_repositories"] >= threshold])
    threshold_results.append([threshold, count])

threshold_df = pd.DataFrame(threshold_results, columns=["minimum_repositories", "number_of_lines"])
threshold_df.to_csv(f"{results_folder}/line_thresholds.csv", index=False)

# Identify textual boilerplate candidates
potential_boilerplate_df = normalized_df[normalized_df["number_of_repositories"] >= minimum_repos].copy()
normalized_boilerplate_lines = set(potential_boilerplate_df["line"])
potential_boilerplate_df.to_csv(f"{results_folder}/boilerplate_lines.csv", index=False)

# Identify structural boilerplate candidates
common_headings = []

for index, row in heading_df.iterrows():
    if row["number_of_files"] >= len(sample) * minimum_heading_percentage:
        common_headings.append(row["heading"])

# Save analysis results to CSV files:
# Word frequencies
count_df.to_csv(f"{results_folder}/word_frequencies.csv", index=False)
doc_count_df.to_csv(f"{results_folder}/document_frequencies.csv", index=False)

# Heading frequencies
heading_df.to_csv(f"{results_folder}/heading_frequencies.csv", index=False)

# Repeated line results
repeated_df.to_csv(f"{results_folder}/repeated_lines.csv", index=False)
repo_df.to_csv(f"{results_folder}/cross_repo_lines.csv", index=False)

# Dataset and repeated-line stats
summary_df = pd.DataFrame([
    ["File type", file_type],
    ["Minimum repository threshold", minimum_repos],
    ["Minimum heading percentage", minimum_heading_percentage * 100],
    ["Exclude code blocks", exclude_code_blocks],
    ["Total English files", len(file_df)],
    ["Original sample size", original_sample_size],
    ["Deduplicated sample size", len(sample)],
    ["Repositories after deduplication", sample["repo_name"].nunique()],
    ["Duplicate files removed", original_sample_size - len(sample)],
    ["Unique file contents", unique_count],
    ["Cross-repository duplicate groups", len(cross_repo_duplicates_df)],
    ["Repeated lines", len(repeated_df)],
    ["Repeated lines within repositories only", within_repo_lines],
    ["Repeated lines across repositories", across_repo_lines],
    ["Normalized repeated lines across repositories", len(normalized_df)],
    ["Average heading percentage", round(average_percentage, 2)]
], columns=["metric", "value"])

summary_df.to_csv(f"{results_folder}/summary.csv", index=False)

# Save potential structural boilerplate headings
common_headings_df = heading_df[heading_df["heading"].isin(common_headings)]
common_headings_df.to_csv(f"{results_folder}/boilerplate_headings.csv", index=False)

# Save analyzed file details
sample[["id", "repo_name", "file_path", "content_sha"]].to_csv(f"{results_folder}/analyzed_files.csv", index=False)

# Compare normalized results with original exact-matching results
original_normalized_lines = set()

for line in repo_df["line"]:
    original_normalized_lines.add(normalize_line(line))

new_normalized_df = normalized_df[~normalized_df["line"].isin(original_normalized_lines)].copy()

# Save normalized repeated line results
normalized_df.to_csv(f"{results_folder}/normalized_lines.csv", index=False)
new_normalized_df.to_csv(f"{results_folder}/new_normalized_lines.csv", index=False)

# Calculate boilerplate percentages
print("Calculating boilerplate percentages...")
final_results = []

for index, row in sample.iterrows():
    file_id = row["id"]
    repo = row["repo_name"]
    text = row["content"]
    analysis_text = row["analysis_content"]

    total_words = len(tokenizer.tokenize(text))
    structural_words = 0
    textual_words = 0

    for line in analysis_text.split("\n"):
        line = line.strip()

        if line.startswith("#"):
            heading = normalize_heading(line)

            if heading in common_headings:
                structural_words += len(tokenizer.tokenize(heading))

        elif normalize_line(line) in normalized_boilerplate_lines:
            textual_words += len(tokenizer.tokenize(line))

    boilerplate_words = structural_words + textual_words

    if total_words > 0:
        structural_percentage = (structural_words / total_words) * 100
        textual_percentage = (textual_words / total_words) * 100
        boilerplate_percentage = (boilerplate_words / total_words) * 100
        unclassified_percentage = 100 - boilerplate_percentage

        final_results.append([
            file_id,
            repo,
            structural_percentage,
            textual_percentage,
            boilerplate_percentage,
            unclassified_percentage
        ])

final_df = pd.DataFrame(
    final_results,
    columns=[
        "file_id",
        "repo_name",
        "structural_percentage",
        "textual_percentage",
        "boilerplate_percentage",
        "unclassified_percentage"
    ]
)

# Calculate average percentages across all files
final_structural = final_df["structural_percentage"].mean()
final_textual = final_df["textual_percentage"].mean()
final_boilerplate = final_df["boilerplate_percentage"].mean()
final_unclassified = final_df["unclassified_percentage"].mean()

print("\nBoilerplate results:")
print("Structural boilerplate:", round(final_structural, 4), "%")
print("Textual boilerplate:", round(final_textual, 4), "%")
print("Total boilerplate:", round(final_boilerplate, 4), "%")
print("Unclassified content:", round(final_unclassified, 4), "%")

# Save individual file results
final_df.to_csv(f"{results_folder}/boilerplate_percentages.csv", index=False)

# Save overall summary
final_summary_df = pd.DataFrame([
    ["Average structural boilerplate", final_structural],
    ["Average textual boilerplate", final_textual],
    ["Average total boilerplate", final_boilerplate],
    ["Average unclassified content", final_unclassified]
], columns=["metric", "percentage"])

final_summary_df.to_csv(f"{results_folder}/boilerplate_summary.csv", index=False)

# Analyze the distribution of boilerplate percentages
median_boilerplate = final_df["boilerplate_percentage"].median()
minimum_boilerplate = final_df["boilerplate_percentage"].min()
maximum_boilerplate = final_df["boilerplate_percentage"].max()

# Count files with no detected boilerplate
no_boilerplate = final_df[final_df["boilerplate_percentage"] == 0]

# Count files in different boilerplate percentage ranges
range_0_to_5 = 0
range_5_to_10 = 0
range_10_to_20 = 0
range_over_20 = 0

for percentage in final_df["boilerplate_percentage"]:
    if percentage <= 5:
        range_0_to_5 += 1
    elif percentage <= 10:
        range_5_to_10 += 1
    elif percentage <= 20:
        range_10_to_20 += 1
    else:
        range_over_20 += 1

# Save distribution stats
distribution_df = pd.DataFrame([
    ["Mean boilerplate percentage", final_boilerplate],
    ["Median boilerplate percentage", median_boilerplate],
    ["Minimum boilerplate percentage", minimum_boilerplate],
    ["Maximum boilerplate percentage", maximum_boilerplate],
    ["Files with no detected boilerplate", len(no_boilerplate)],
    ["Files with 0–5% boilerplate", range_0_to_5],
    ["Files with >5–10% boilerplate", range_5_to_10],
    ["Files with >10–20% boilerplate", range_10_to_20],
    ["Files with >20% boilerplate", range_over_20]
], columns=["metric", "value"])

distribution_df.to_csv(f"{results_folder}/boilerplate_distribution.csv", index=False)

# Compare boilerplate percentages across repository thresholds
print("Comparing repository thresholds...")
boilerplate_threshold_results = []

for threshold in [2, 3, 5, 10, 20, 50]:

    # Identify normalized lines that meet the repository threshold
    threshold_lines = set(normalized_df[normalized_df["number_of_repositories"] >= threshold]["line"])

    structural_percentages = []
    textual_percentages = []
    boilerplate_percentages = []
    unclassified_percentages = []

    # Calculate boilerplate percentages for each file
    for index, row in sample.iterrows():
        text = row["content"]
        analysis_text = row["analysis_content"]

        total_words = len(tokenizer.tokenize(text))
        structural_words = 0
        textual_words = 0

        for line in analysis_text.split("\n"):
            line = line.strip()

            # Identify structural boilerplate
            if line.startswith("#"):
                heading = normalize_heading(line)

                if heading in common_headings:
                    structural_words += len(tokenizer.tokenize(heading))

            # Identify textual boilerplate
            elif normalize_line(line) in threshold_lines:
                textual_words += len(tokenizer.tokenize(line))

        if total_words > 0:
            structural_percentage = (structural_words / total_words) * 100
            textual_percentage = (textual_words / total_words) * 100
            boilerplate_percentage = structural_percentage + textual_percentage
            unclassified_percentage = 100 - boilerplate_percentage

            structural_percentages.append(structural_percentage)
            textual_percentages.append(textual_percentage)
            boilerplate_percentages.append(boilerplate_percentage)
            unclassified_percentages.append(unclassified_percentage)

    # Calculate average percentages for the current threshold
    average_structural = sum(structural_percentages) / len(structural_percentages)
    average_textual = sum(textual_percentages) / len(textual_percentages)
    average_boilerplate = sum(boilerplate_percentages) / len(boilerplate_percentages)
    average_unclassified = sum(unclassified_percentages) / len(unclassified_percentages)

    # Store results for the current threshold
    boilerplate_threshold_results.append([
        threshold,
        len(threshold_lines),
        round(average_structural, 4),
        round(average_textual, 4),
        round(average_boilerplate, 4),
        round(average_unclassified, 4)
    ])

# Store threshold comparison results
boilerplate_threshold_df = pd.DataFrame(
    boilerplate_threshold_results,
    columns=[
        "minimum_repositories",
        "number_of_lines",
        "structural_percentage",
        "textual_percentage",
        "boilerplate_percentage",
        "unclassified_percentage"
    ]
)

boilerplate_threshold_df.to_csv(f"{results_folder}/repo_thresholds.csv", index=False)

# Compare boilerplate percentages across structural heading thresholds
print("Comparing heading thresholds...")
structural_threshold_results = []

for threshold in [0.05, 0.10, 0.20, 0.30, 0.50]:

    # Identify headings that meet the structural threshold
    threshold_headings = set()

    for index, row in heading_df.iterrows():
        if row["number_of_files"] >= len(sample) * threshold:
            threshold_headings.add(row["heading"])

    structural_percentages = []
    textual_percentages = []
    boilerplate_percentages = []
    unclassified_percentages = []

    # Calculate boilerplate percentages for each file
    for index, row in sample.iterrows():
        text = row["content"]
        analysis_text = row["analysis_content"]

        total_words = len(tokenizer.tokenize(text))
        structural_words = 0
        textual_words = 0

        for line in analysis_text.split("\n"):
            line = line.strip()

            # Identify structural boilerplate
            if line.startswith("#"):
                heading = normalize_heading(line)

                if heading in threshold_headings:
                    structural_words += len(tokenizer.tokenize(heading))

            # Identify textual boilerplate
            elif normalize_line(line) in normalized_boilerplate_lines:
                textual_words += len(tokenizer.tokenize(line))

        if total_words > 0:
            structural_percentage = (structural_words / total_words) * 100
            textual_percentage = (textual_words / total_words) * 100
            boilerplate_percentage = structural_percentage + textual_percentage
            unclassified_percentage = 100 - boilerplate_percentage

            structural_percentages.append(structural_percentage)
            textual_percentages.append(textual_percentage)
            boilerplate_percentages.append(boilerplate_percentage)
            unclassified_percentages.append(unclassified_percentage)

    # Calculate average percentages for the current threshold
    average_structural = sum(structural_percentages) / len(structural_percentages)
    average_textual = sum(textual_percentages) / len(textual_percentages)
    average_boilerplate = sum(boilerplate_percentages) / len(boilerplate_percentages)
    average_unclassified = sum(unclassified_percentages) / len(unclassified_percentages)

    # Store results for the current threshold
    structural_threshold_results.append([
        threshold * 100,
        len(threshold_headings),
        round(average_structural, 4),
        round(average_textual, 4),
        round(average_boilerplate, 4),
        round(average_unclassified, 4)
    ])

# Store structural threshold comparison results
structural_threshold_df = pd.DataFrame(
    structural_threshold_results,
    columns=[
        "minimum_heading_percentage",
        "number_of_headings",
        "structural_percentage",
        "textual_percentage",
        "boilerplate_percentage",
        "unclassified_percentage"
    ]
)

structural_threshold_df.to_csv(f"{results_folder}/heading_thresholds.csv", index=False)
print("\nResults saved to", results_folder)