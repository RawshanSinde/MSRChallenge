#!/usr/bin/env python3
"""Run the cleaned TF-IDF process on Parquet files containing text content."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

try:
    from .tfidf_spec_files import (
        DOMAIN_STOPWORDS,
        allocate_stratified_counts,
        filter_english_documents,
    )
except ImportError:
    from tfidf_spec_files import (
        DOMAIN_STOPWORDS,
        allocate_stratified_counts,
        filter_english_documents,
    )


OUTPUT_METADATA_COLUMNS = [
    "id",
    "repo_name",
    "file_path",
    "kind",
    "spec_tool",
    "spec_role",
    "n_tasks",
    "n_tasks_done",
    "n_code_refs",
]


def parquet_columns(path: Path) -> list[str]:
    import pyarrow.parquet as parquet

    return parquet.ParquetFile(path).schema_arrow.names


def iter_records(path: Path, content_column: str):
    import pyarrow.parquet as parquet

    available_columns = parquet_columns(path)
    if content_column not in available_columns:
        raise ValueError(
            f"{path} does not contain the content column {content_column!r}"
        )

    columns = [
        column
        for column in [content_column, *OUTPUT_METADATA_COLUMNS]
        if column in available_columns
    ]
    parquet_file = parquet.ParquetFile(path)
    source_row_number = 0

    for batch in parquet_file.iter_batches(batch_size=10_000, columns=columns):
        frame = batch.to_pandas()
        for values in frame.itertuples(index=False, name=None):
            source_row_number += 1
            yield source_row_number, dict(zip(columns, values))


def load_sample(
    path: Path,
    content_column: str,
    sample_size: int,
    sample_mode: str,
    group_column: str | None,
    random_state: int,
) -> tuple[pd.DataFrame, list[str]]:
    if sample_mode == "stratified" and not group_column:
        raise ValueError("--group-column is required for stratified sampling")

    if group_column and group_column not in parquet_columns(path):
        raise ValueError(f"{path} does not contain the group column {group_column!r}")

    generator = random.Random(random_state)

    if sample_mode == "stratified":
        strata_counts: Counter[str] = Counter()
        for _, record in iter_records(path, content_column):
            strata = str(record.get(group_column) or "unknown")
            strata_counts[strata] += 1

        target_counts = allocate_stratified_counts(strata_counts, sample_size)
        reservoirs: dict[str, list[tuple[int, dict[str, object]]]] = {
            strata: [] for strata in target_counts
        }
        seen_counts: Counter[str] = Counter()

        for source_row_number, record in iter_records(path, content_column):
            strata = str(record.get(group_column) or "unknown")
            seen_counts[strata] += 1
            reservoir = reservoirs[strata]
            target_count = target_counts[strata]

            if len(reservoir) < target_count:
                reservoir.append((source_row_number, record))
                continue

            replacement_index = generator.randrange(seen_counts[strata])
            if replacement_index < target_count:
                reservoir[replacement_index] = (source_row_number, record)

        selected = [
            item
            for reservoir in reservoirs.values()
            for item in reservoir
        ]
    else:
        selected = []
        seen_count = 0
        for source_row_number, record in iter_records(path, content_column):
            seen_count += 1
            if len(selected) < sample_size:
                selected.append((source_row_number, record))
                continue

            replacement_index = generator.randrange(seen_count)
            if replacement_index < sample_size:
                selected[replacement_index] = (source_row_number, record)

    if len(selected) < sample_size:
        raise ValueError(
            f"Requested {sample_size} rows, but only {len(selected)} were available"
        )

    selected.sort(key=lambda item: item[0])
    metadata = pd.DataFrame([record for _, record in selected])
    metadata.insert(
        0,
        "source_row_number",
        [source_row_number for source_row_number, _ in selected],
    )
    texts = [str(record.get(content_column) or "") for _, record in selected]
    return metadata, texts


def build_output(metadata: pd.DataFrame, texts: list[str], top_n: int) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words=sorted(set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_]+\b",
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    output_rows: list[dict[str, object]] = []
    metadata_columns = [
        column
        for column in OUTPUT_METADATA_COLUMNS
        if column in metadata.columns
    ]

    for document_index in range(matrix.shape[0]):
        document_scores = matrix.getrow(document_index)
        order = document_scores.data.argsort()[::-1][:top_n]
        document_metadata = metadata.iloc[document_index]

        for score_index in order:
            output_row = {
                "source_row_number": document_metadata["source_row_number"],
                "term": terms[document_scores.indices[score_index]],
                "tfidf_score": float(document_scores.data[score_index]),
            }
            for column in metadata_columns:
                output_row[column] = document_metadata[column]
            if "detected_language" in metadata:
                output_row["detected_language"] = document_metadata[
                    "detected_language"
                ]
                output_row["language_probability"] = document_metadata[
                    "language_probability"
                ]
                output_row["latin_letter_ratio"] = document_metadata[
                    "latin_letter_ratio"
                ]
            output_rows.append(output_row)

    return pd.DataFrame(output_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TF-IDF on a Parquet file with a content column."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--content-column", default="content")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=600,
        help="number of documents to sample",
    )
    parser.add_argument(
        "--sample-mode",
        choices=["random", "stratified"],
        default="random",
    )
    parser.add_argument(
        "--group-column",
        default=None,
        help="column used for stratified sampling, such as kind",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--language", default=None)
    parser.add_argument("--min-language-probability", type=float, default=0.80)
    parser.add_argument("--min-language-chars", type=int, default=100)
    parser.add_argument("--min-latin-ratio", type=float, default=0.85)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    if not arguments.input.exists():
        parser.error(f"Input file does not exist: {arguments.input}")
    if arguments.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    if arguments.top_n < 1:
        parser.error("--top-n must be at least 1")
    if not 0 <= arguments.min_language_probability <= 1:
        parser.error("--min-language-probability must be between 0 and 1")
    if arguments.min_language_chars < 1:
        parser.error("--min-language-chars must be at least 1")
    if not 0 <= arguments.min_latin_ratio <= 1:
        parser.error("--min-latin-ratio must be between 0 and 1")
    if arguments.language is not None:
        arguments.language = arguments.language.lower()

    return arguments


def main() -> None:
    arguments = parse_args()
    group_column = arguments.group_column
    if arguments.sample_mode == "stratified" and group_column is None:
        available_columns = parquet_columns(arguments.input)
        group_column = next(
            (
                column
                for column in ["kind", "spec_tool"]
                if column in available_columns
            ),
            None,
        )
        if group_column is None:
            raise ValueError(
                "No default stratification column found; pass --group-column"
            )

    metadata, texts = load_sample(
        arguments.input,
        arguments.content_column,
        arguments.sample_size,
        arguments.sample_mode,
        group_column,
        arguments.random_state,
    )

    if arguments.language is not None:
        keep_rows, detections, latin_ratios = filter_english_documents(
            texts,
            arguments.language,
            arguments.min_language_chars,
            arguments.min_language_probability,
            arguments.min_latin_ratio,
        )
        metadata = metadata.copy()
        metadata["detected_language"] = [
            language for language, _ in detections
        ]
        metadata["language_probability"] = [
            probability for _, probability in detections
        ]
        metadata["latin_letter_ratio"] = latin_ratios
        metadata = metadata.loc[keep_rows].reset_index(drop=True)
        texts = [text for text, keep in zip(texts, keep_rows) if keep]

        print(
            f"Language filter: kept {len(metadata)} of {len(keep_rows)} rows "
            f"as {arguments.language}"
        )
        if metadata.empty:
            raise ValueError("No documents matched the requested language filter")

    output = build_output(metadata, texts, arguments.top_n)
    output.to_csv(arguments.output, index=False)
    print(f"Analyzed {len(metadata)} rows from {arguments.input}")
    print(f"Wrote {len(output)} term rows to {arguments.output}")


if __name__ == "__main__":
    main()
