import pandas as pd
import re
from langdetect import detect_langs, DetectorFactory, LangDetectException

DetectorFactory.seed = 0
file_type = "design.md"

file_names = {
    "proposal.md": "proposals",
    "tasks.md": "tasks",
    "design.md": "designs"
}

file_name = file_names[file_type]

df = pd.read_parquet("openspec_artifact_files.parquet")

files = df[
    (df["kind"] == file_type) &
    (df["content"].notna())
].copy()

def is_english(text):
    # Remove Markdown headings
    lines = []

    for line in text.split("\n"):
        if not line.strip().startswith("#"):
            lines.append(line)

    text = "\n".join(lines)

    # Remove code blocks, inline code, and URLs
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)

    alphabetic_count = 0
    chinese_count = 0

    for char in text:
        if char.isalpha():
            alphabetic_count += 1

        if '\u4e00' <= char <= '\u9fff':
            chinese_count += 1

    if alphabetic_count < 50:
        return False

    if chinese_count / alphabetic_count > 0.10:
        return False

    try:
        languages = detect_langs(text)

        return languages[0].lang == "en" and languages[0].prob >= 0.90

    except LangDetectException:
        return False

english_files = files[
    files["content"].apply(is_english)
].copy()

print("File type:", file_type)
print("Total files:", len(files))
print("English files:", len(english_files))
print("Excluded files:", len(files) - len(english_files))

if len(files) > 0:
    print("Percentage retained:",
          round((len(english_files) / len(files)) * 100, 2), "%")

output_filename = f"english_{file_name}.parquet"

english_files.to_parquet(
    output_filename,
    index=False
)

print("\nSaved", output_filename)