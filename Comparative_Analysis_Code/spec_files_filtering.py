from datasets import load_dataset, load_from_disk
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

table = "repo_trees"
path = "ShyAgarwal/specmine"
#prs = load_dataset(path, table)
#prs.save_to_disk("specmine/{table}".format(table=table))


import pandas as pd
prs = load_from_disk('specmine/spec_files/train', 'train')
print(prs)
#Load pandas df to disk
p = pd.DataFrame(prs)
print(p.head())

#Load the data
pr5 = load_from_disk('specmine/spec_files/train', 'train')
p5 = pd.DataFrame(pr5)
spec_files = p5[['file_url_sha16', 'file_url', 'file_path', 'file_name', 'file_sha', 'git_url', 'repo_id','repo_name','repo_url','owner_id','owner_type','owner_site_admin','file_first_commit_message','file_first_commit_author_id','spec_tool','spec_role','file_content_bytes']]
spec_files.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_chopped.csv', index=False)
print(spec_files.head())
spec_files = pd.read_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_chopped.csv')

#Convert to english
DetectorFactory.seed = 0  # makes results deterministic
#print(spec_files['spec_tool'].value_counts().head(30))
def is_english(text) -> bool:
    # Handle NaN / non-string values
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        return detect(text) == 'en'
    except LangDetectException:
        return False

mask = spec_files['file_first_commit_message'].apply(is_english)
spec_files = spec_files[mask].reset_index(drop=True)

spec_files.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_english.csv', index=False)


