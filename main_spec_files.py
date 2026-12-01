from datasets import load_dataset, load_from_disk
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

table = "repo_trees"
path = "ShyAgarwal/specmine"
#prs = load_dataset(path, table)
#prs.save_to_disk("specmine/{table}".format(table=table))


import pandas as pd

#Read the english files
spec_files = pd.read_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\spec_files_english.csv')
spec_files = spec_files.dropna(subset=['repo_name', 'file_name'])
spec_files = spec_files[spec_files['spec_tool'] == 'openspec']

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

#Read the design files
english_designs = pd.read_parquet('english_designs.parquet')
print(english_designs.columns.tolist())
print(english_designs['kind'].head(30))

#Read the proposal files
english_proposals = pd.read_parquet('english_proposals.parquet')
print(english_proposals.columns.tolist())
print(english_proposals['kind'].head(30))

#Read the task files
english_tasks = pd.read_parquet('english_tasks.parquet')
print(english_tasks.columns.tolist())
print(english_tasks['kind'].head(30))

#Concatenate to total content files
spec_content = pd.concat([english_designs, english_proposals, english_tasks], ignore_index=True)

#import links
spec_links = pd.DataFrame(pd.read_csv("spec_links_chopped.csv"))
print(spec_links.head(20))
spec_links = spec_links.rename(columns={"spec_url_sha16": "file_url_sha16"})

#Merge content on spec_links
merged_content = (
    spec_files
    .merge(spec_links, on='file_url_sha16', how='inner')
    .merge(spec_content, on='id', how='inner')
)

#Save merged content as csv
print(merged_content.columns.tolist())
print(merged_content[['spec_tool', 'id','file_url_sha16']].head(30))
print(merged_content['kind'].value_counts())
merged_content.to_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\merged_content.csv', index=False)

