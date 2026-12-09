import pandas as pd
import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from pathlib import Path
import matplotlib.pyplot as plt
from pathlib import Path


#merged_content = pd.read_csv(r'C:\Users\chasepittman\PycharmProjects\PythonProject\merged_content.csv')
merged_content = pd.read_csv('merged_content')
print(merged_content.columns.tolist())
merged_content = merged_content.rename(columns={'id': 'proposal_id'})

final_percentages_design = pd.read_csv('boilerplate_percentages_design.csv').rename(columns={'file_id': 'proposal_id'})
final_percentages_design['type'] = 'design'
final_percentages_proposals = pd.read_csv('boilerplate_percentages_proposals.csv').rename(columns={'file_id': 'proposal_id'})
final_percentages_proposals['type'] = 'proposals'
final_percentages_tasks = pd.read_csv('boilerplate_percentages_tasks.csv').rename(columns={'file_id': 'proposal_id'})
final_percentages_tasks['type'] = 'tasks'

final_percentages = pd.concat([final_percentages_design,final_percentages_proposals,final_percentages_tasks])
print(final_percentages['type'].value_counts())
merged_with_highest = merged_content.merge(final_percentages, on='proposal_id', how='inner')

print(merged_with_highest.columns.tolist())
print(merged_with_highest[['proposal_id', 'type']])
#merged_with_highest = merged_content.merge(highest_boilerplate, on='proposal_id', how='inner')

print("\nProposals with highest detected boilerplate and role:")
highest_boilerplate_and_role = merged_with_highest[['proposal_id', 'boilerplate_percentage', 'spec_role']].sort_values(by="boilerplate_percentage", ascending=False)
print(highest_boilerplate_and_role)
#of the top 1000 proposals with highest boilerplate, what percentage are of each role?
highest_boilerplate_and_role.to_csv(
    "highest_boilerplate_and_role.csv",
    index=False
)

print("\nPercentage of content of each role:")
print(merged_with_highest['spec_role'].value_counts(normalize=True) * 100)
# Percentage of content of each role
role_percentages = (
    merged_with_highest['spec_role']
    .value_counts(normalize=True)
    .mul(100)
    .rename('percentage')
    .rename_axis('spec_role')
    .reset_index()
)
role_percentages.to_csv("role_percentages.csv", index=False)

# Average boilerplate percentage of each role
print("\nAverage Boilerplate percentage of each role:")
print(merged_with_highest.groupby('spec_role')['boilerplate_percentage'].mean())
role_avg = (
    merged_with_highest.groupby('spec_role')['boilerplate_percentage']
    .mean()
    .rename('avg_boilerplate_percentage')
    .reset_index()
)
role_avg.to_csv("role_avg.csv", index=False)

# Percentage of proposals of each kind
print("\nProposals with highest detected boilerplate and kind:")
print(final_percentages['type'].value_counts(normalize=True) * 100)
kind_percentages = (
    final_percentages['type']
    .value_counts(normalize=True)
    .mul(100)
    .rename('percentage')
    .rename_axis('type')
    .reset_index()
)
kind_percentages.to_csv("kind_percentages.csv", index=False)

# Average boilerplate percentage of each kind
print("\nProposals with highest detected boilerplate and kind:")
print(final_percentages[['proposal_id', 'boilerplate_percentage', 'type']].sort_values(by="boilerplate_percentage", ascending=False))
kind_avg = (
    final_percentages.groupby('type')['boilerplate_percentage']
    .mean()
    .rename('avg_boilerplate_percentage')
    .reset_index()
)
kind_avg.to_csv("kind_avg.csv", index=False)

fig, ax = plt.subplots()

# Plot the base bars
#ax.bar(mean_by_tool['label'], mean_by_tool['avg_boilerplate_percentage'], label='Average Boilerplate Percentage')
# Stack the second bars on top using bottom=product_a
ax.bar(kind_percentages['type'], kind_percentages['percentage'],label='Kind Percentage')
# Stack the second bars on top using bottom=product_a
ax.bar(kind_avg['type'], kind_avg['avg_boilerplate_percentage'], kind_percentages['percentage'], label='Average Boilerplate Percentage', color='orange')

ax.set_xlabel('Tool')
ax.set_ylabel('Boilerplate Percentage')
ax.set_title('Average Boilerplate Percentage by Tool')
ax.legend()

plt.show()

# Percentage of content of each owner type
print("\nPercentage of content of each owner type:")
print(merged_with_highest['owner_type'].value_counts(normalize=True) * 100)
owner_percentages = (
    merged_with_highest['owner_type']
    .value_counts(normalize=True)
    .mul(100)
    .rename('percentage')
    .rename_axis('owner_type')
    .reset_index()
)
owner_percentages.to_csv("owner_percentages.csv", index=False)

# Average boilerplate percentage of each owner type
print("\nAverage Boilerplate percentage of each owner type:")
print(merged_with_highest.groupby('owner_type')['boilerplate_percentage'].mean())
owner_avg = (
    merged_with_highest.groupby('owner_type')['boilerplate_percentage']
    .mean()
    .rename('avg_boilerplate_percentage')
    .reset_index()
)
owner_avg.to_csv("owner_avg_boilerplate.csv", index=False)

fig, ax = plt.subplots()

# Plot the base bars
#ax.bar(mean_by_tool['label'], mean_by_tool['avg_boilerplate_percentage'], label='Average Boilerplate Percentage')
# Stack the second bars on top using bottom=product_a
ax.bar(owner_percentages['owner_type'], owner_percentages['percentage'],label='Owner Percentage')
# Stack the second bars on top using bottom=product_a
ax.bar(owner_avg['owner_type'], owner_avg['avg_boilerplate_percentage'], bottom=owner_percentages['percentage'], label='Average Boilerplate Percentage', color='orange')

ax.set_xlabel('Owner')
ax.set_ylabel('Boilerplate Percentage')
ax.set_title('Average Spec Percentage vs Boilerplate Percentage by Owner')
ax.legend()

plt.show()

print("\nProposals with highest detected boilerplate and bytes:")
highest_bp_and_bytes = merged_with_highest[['proposal_id', 'boilerplate_percentage','file_content_bytes', 'n_bytes']].sort_values(by="boilerplate_percentage", ascending=False)
print(merged_with_highest[['proposal_id', 'boilerplate_percentage','file_content_bytes', 'n_bytes']].sort_values(by="boilerplate_percentage", ascending=False))
highest_bp_and_bytes.to_csv(
    "highest_boilerplate_and_bytes.csv",
    index=False
)

#correlation between bytes and percentage?
print("\nProposals with highest detected boilerplate and owner type:")
print(merged_with_highest[['proposal_id', 'boilerplate_percentage','owner_type']].sort_values(by="boilerplate_percentage", ascending=False))
#correlation between bytes and percentage?

#Define a bar plot function for plotting
out_dir = Path("plots")
out_dir.mkdir(exist_ok=True)

def bar_plot(df, label_col, value_col, title, ylabel, filename,
             horizontal=False, fmt="{:.1f}"):
    df = df.sort_values(value_col, ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))

    if horizontal:
        bars = ax.barh(df[label_col].astype(str), df[value_col], color="steelblue")
        ax.invert_yaxis()
        ax.set_xlabel(ylabel)
        ax.set_ylabel(label_col)
        ax.bar_label(bars, labels=[fmt.format(v) for v in df[value_col]], padding=3)
    else:
        bars = ax.bar(df[label_col].astype(str), df[value_col], color="steelblue")
        ax.set_ylabel(ylabel)
        ax.set_xlabel(label_col)
        ax.bar_label(bars, labels=[fmt.format(v) for v in df[value_col]], padding=3)
        plt.xticks(rotation=45, ha="right")

    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_dir / filename, dpi=200)
    plt.show()


#Role percentages
bar_plot(
    role_percentages, 'spec_role', 'percentage',
    title="Share of Proposals by Role",
    ylabel="Percentage of proposals (%)",
    filename="role_percentages.png",
    horizontal=True,
)

#Average boilerplate by role
bar_plot(
    role_avg, 'spec_role', 'avg_boilerplate_percentage',
    title="Average Boilerplate Percentage by Role",
    ylabel="Average boilerplate (%)",
    filename="role_avg.png",
    horizontal=True,
)

#Kind percentages
bar_plot(
    kind_percentages, 'type', 'percentage',
    title="Share of Proposals by Kind",
    ylabel="Percentage of proposals (%)",
    filename="kind_percentages.png",
)

bar_plot(
    kind_avg, 'type', 'avg_boilerplate_percentage',
    title="Percent Boilerplate by Kind",
    ylabel="Percentage of boilerplate (%)",
    filename="kind_percentages.png",
)

#Owner type percentages
bar_plot(
    owner_percentages, 'owner_type', 'percentage',
    title="Share of Proposals by Owner Type",
    ylabel="Percentage of proposals (%)",
    filename="owner_percentages.png",
)



# Average boilerplate by owner type
bar_plot(
    owner_avg, 'owner_type', 'avg_boilerplate_percentage',
    title="Average Boilerplate Percentage by Owner Type",
    ylabel="Average boilerplate (%)",
    filename="owner_avg_boilerplate.png",
)
# Overall distribution
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(merged_with_highest['boilerplate_percentage'], bins=50, color="steelblue", edgecolor="white")
ax.set_title("Distribution of Boilerplate Percentage")
ax.set_xlabel("Boilerplate (%)")
ax.set_ylabel("Number of proposals")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(out_dir / "boilerplate_hist.png", dpi=200)
plt.show()

# Distribution by kind
fig, ax = plt.subplots(figsize=(10, 6))
for kind, group in final_percentages.groupby('type'):
    ax.hist(group['boilerplate_percentage'], bins=40, alpha=0.5, label=kind)
ax.set_title("Boilerplate Percentage Distribution by Kind")
ax.set_xlabel("Boilerplate (%)")
ax.set_ylabel("Number of proposals")
ax.legend()
plt.tight_layout()
fig.savefig(out_dir / "boilerplate_hist_by_kind.png", dpi=200)
plt.show()
