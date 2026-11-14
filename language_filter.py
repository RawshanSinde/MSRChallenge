import pandas as pd
import re
from langdetect import detect_langs, DetectorFactory, LangDetectException

DetectorFactory.seed = 0
df = pd.read_parquet("openspec_artifact_files.parquet")
proposals = df[
    (df["kind"] == "proposal.md") &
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

english_proposals = proposals[
    proposals["content"].apply(is_english)
].copy()

print("Total proposals:", len(proposals))
print("English proposals:", len(english_proposals))
print("Excluded proposals:", len(proposals) - len(english_proposals))

english_proposals.to_parquet(
    "english_proposals.parquet",
    index=False
)
print("\nSaved english_proposals.parquet")
