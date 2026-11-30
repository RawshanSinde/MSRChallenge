from datasets import load_dataset, load_from_disk
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

table = "repo_trees"
path = "ShyAgarwal/specmine"
#prs = load_dataset(path, table)
#prs.save_to_disk("specmine/{table}".format(table=table))


import pandas as pd
#prs = load_from_disk('specmine/spec_files/train', 'train')
#print(prs)
#Load pandas df to disk
#p = pd.DataFrame(prs)
#print(p.head())


#Load the data
#pr5 = load_from_disk('specmine/spec_files/train', 'train')
#p5 = pd.DataFrame(pr5)
#spec_files = p5[['file_url_sha16', 'file_url', 'file_path', 'file_name', 'file_sha', 'git_url', 'repo_id','repo_name','repo_url','owner_id','owner_type','owner_site_admin','file_first_commit_message','file_first_commit_author_id','spec_tool','spec_role','file_content_bytes']]
#spec_files.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_chopped.csv', index=False)
#print(spec_files.head())
#spec_files = pd.read_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_chopped.csv')

#Get data information
'''
mask = spec_links['id'].isin(spec_content['id'])
spec_links = spec_links.loc[mask].reset_index(drop=True)

print(spec_links.head(30))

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

#Load the data
pr6 = load_from_disk('specmine/spec_links/train', 'train')
p6 = pd.DataFrame(pr6)
spec_links = p6[['id', 'spec_url_sha16']]

spec_content = pd.DataFrame(pd.read_parquet("english_proposals.parquet"))


'''
#spec_links.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_links_chopped.csv', index=False)


#Read the english files
spec_files = pd.read_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_english.csv')
#spec_files = pd.read_csv('spec_files_english.csv')
spec_files = spec_files.dropna(subset=['repo_name', 'file_name'])
spec_files = spec_files[spec_files['spec_tool'] == 'openspec']
#print(spec_files['file_path'].head(20))

#Print all columns
print(spec_files.columns.tolist())

#Most common owners
print(spec_files[['owner_id']].value_counts().head(20))

#Most common owners and admins
print(spec_files[['owner_id', 'owner_site_admin']].value_counts().head(20))

#Most common tools
print(spec_files[['spec_tool']].value_counts().head(20))

#Most common roles
print(spec_files[['spec_role']].value_counts().head(20))

#Most common tools and roles
print(spec_files[['spec_tool', 'spec_role']].value_counts().head(20))

#Group initial commit messages by role and
messages = spec_files.groupby('spec_tool')[['file_first_commit_message']].value_counts().reset_index()[['spec_tool', 'count','file_first_commit_message']]
messages = messages[messages['count'] > 100].dropna()
print(messages)

english_designs = pd.read_parquet('english_designs.parquet')
print(english_designs.columns.tolist())
print(english_designs['kind'].head(30))
english_proposals = pd.read_parquet('english_proposals.parquet')
print(english_proposals.columns.tolist())
print(english_proposals['kind'].head(30))
english_tasks = pd.read_parquet('english_tasks.parquet')
print(english_tasks.columns.tolist())
print(english_tasks['kind'].head(30))

spec_content = pd.concat([english_designs, english_proposals, english_tasks], ignore_index=True)

spec_links = pd.DataFrame(pd.read_csv("spec_links_chopped.csv"))
print(spec_links.head(20))
spec_links = spec_links.rename(columns={"spec_url_sha16": "file_url_sha16"})

merged_content = (
    spec_files
    .merge(spec_links, on='file_url_sha16', how='inner')
    .merge(spec_content, on='id', how='inner')
)

print(merged_content.columns.tolist())
print(merged_content[['spec_tool', 'id','file_url_sha16']].head(30))
print(merged_content['kind'].value_counts())
merged_content.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\merged_content.csv', index=False)

#print(merged_content.head(20))

#print(len(spec_files['file_sha']))
#print(len(spec_content['content_sha']))


#mask = spec_files['file_path'].isin(spec_content['file_path'])
#print(spec_files.loc[mask, 'file_path'].head())   # matching rows
#print(mask.sum())

