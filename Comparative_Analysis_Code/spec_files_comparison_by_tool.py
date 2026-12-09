import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

#Import all result files by tool
BASE_DIR = Path(__file__).resolve().parent
csv_path_1 = BASE_DIR / "grouped_boilerplate_results" / "openspec__data-model.md" / "boilerplate_percentages.csv"
openspec_data_model = pd.read_csv(csv_path_1)
openspec_data_model['label'] = 'openspec_data_model'

csv_path_2 = BASE_DIR / "grouped_boilerplate_results" / "openspec__design.md" / "boilerplate_percentages.csv"
openspec_design = pd.read_csv(csv_path_2)
openspec_design['label'] = 'openspec_design'

csv_path_3 = BASE_DIR / "grouped_boilerplate_results" / "openspec__plan.md" / "boilerplate_percentages.csv"
openspec_plan = pd.read_csv(csv_path_3)
openspec_plan['label'] = 'openspec_plan'

csv_path_4 = BASE_DIR / "grouped_boilerplate_results" / "openspec__quickstart.md" / "boilerplate_percentages.csv"
openspec_proposal = pd.read_csv(csv_path_4)
openspec_proposal['label'] = 'openspec_proposal'

csv_path_5 = BASE_DIR / "grouped_boilerplate_results" / "openspec__research.md" / "boilerplate_percentages.csv"
openspec_research = pd.read_csv(csv_path_5)
openspec_research['label'] = 'openspec_research'

csv_path_6 = BASE_DIR / "grouped_boilerplate_results" / "openspec__tasks.md" / "boilerplate_percentages.csv"
openspec_tasks = pd.read_csv(csv_path_6)
openspec_tasks['label'] = 'openspec_tasks'

csv_path_7 = BASE_DIR / "grouped_boilerplate_results" / "tool__adhoc_other" / "boilerplate_percentages.csv"
tool_adhoc_other = pd.read_csv(csv_path_7)
tool_adhoc_other['label'] = 'tool_adhoc_other'

csv_path_8 = BASE_DIR / "grouped_boilerplate_results" / "tool__agent_os" / "boilerplate_percentages.csv"
tool_adhoc_os = pd.read_csv(csv_path_8)
tool_adhoc_os['label'] = 'tool_adhoc_os'

csv_path_9 = BASE_DIR / "grouped_boilerplate_results" / "tool__caffeine" / "boilerplate_percentages.csv"
tool_caffeine = pd.read_csv(csv_path_9)
tool_caffeine['label'] = 'tool_caffeine'

csv_path_10 = BASE_DIR / "grouped_boilerplate_results" / "tool__claude_code" / "boilerplate_percentages.csv"
tool_claude = pd.read_csv(csv_path_10)
tool_claude['label'] = 'tool_claude'

csv_path_11 = BASE_DIR / "grouped_boilerplate_results" / "tool__codex" / "boilerplate_percentages.csv"
tool_codex = pd.read_csv(csv_path_11)
tool_codex['label'] = 'tool_codex'

csv_path_12 = BASE_DIR / "grouped_boilerplate_results" / "tool__conductor" / "boilerplate_percentages.csv"
tool_conductor = pd.read_csv(csv_path_12)
tool_conductor['label'] = 'tool_conductor'

csv_path_13 = BASE_DIR / "grouped_boilerplate_results" / "tool__cursor" / "boilerplate_percentages.csv"
tool_cursor = pd.read_csv(csv_path_13)
tool_cursor['label'] = 'tool_cursor'

csv_path_14 = BASE_DIR / "grouped_boilerplate_results" / "tool__docs_embedded" / "boilerplate_percentages.csv"
tool_docs_embedded = pd.read_csv(csv_path_14)
tool_docs_embedded['label'] = 'tool_docs_embedded'

csv_path_15 = BASE_DIR / "grouped_boilerplate_results" / "tool__dot_specs" / "boilerplate_percentages.csv"
tool_dot_specs = pd.read_csv(csv_path_15)
tool_dot_specs['label'] = 'tool_dot_specs'

csv_path_16 = BASE_DIR / "grouped_boilerplate_results" / "tool__gsd" / "boilerplate_percentages.csv"
tool_gsd = pd.read_csv(csv_path_16)
tool_gsd['label'] = 'tool_gsd'

csv_path_17 = BASE_DIR / "grouped_boilerplate_results" / "tool__kilocode" / "boilerplate_percentages.csv"
tool_kilocode = pd.read_csv(csv_path_17)
tool_kilocode['label'] = 'tool_kilocode'

csv_path_18 = BASE_DIR / "grouped_boilerplate_results" / "tool__opencode" / "boilerplate_percentages.csv"
tool_opencode = pd.read_csv(csv_path_18)
tool_opencode['label'] = 'tool_opencode'

csv_path_19 = BASE_DIR / "grouped_boilerplate_results" / "tool__speckit" / "boilerplate_percentages.csv"
tool_speckit = pd.read_csv(csv_path_19)
tool_speckit['label'] = 'tool_speckit'

csv_path_20 = BASE_DIR / "grouped_boilerplate_results" / "tool__specs_generic" / "boilerplate_percentages.csv"
tool_specs_generic = pd.read_csv(csv_path_20)
tool_specs_generic['label'] = 'tool_specs_generic'

csv_path_21 = BASE_DIR / "grouped_boilerplate_results" / "tool__specweave" / "boilerplate_percentages.csv"
tool_specweave = pd.read_csv(csv_path_21)
tool_specweave['label'] = 'tool_specweave'

csv_path_22 = BASE_DIR / "grouped_boilerplate_results" / "tool__trae" / "boilerplate_percentages.csv"
tool_trae = pd.read_csv(csv_path_22)
tool_trae['label'] = 'tool_trae'

csv_path_23 = BASE_DIR / "grouped_boilerplate_results" / "tool__zenflow" / "boilerplate_percentages.csv"
tool_zenflow = pd.read_csv(csv_path_23)
tool_zenflow['label'] = 'tool_zenflow'

#Concatenate data
all_tools_data = pd.concat([openspec_data_model,openspec_design,openspec_plan,openspec_proposal,openspec_tasks,tool_adhoc_other,tool_adhoc_os,tool_caffeine,tool_claude,tool_codex,tool_conductor,tool_cursor,tool_docs_embedded,tool_dot_specs,tool_gsd,tool_kilocode,tool_opencode,tool_kilocode,tool_speckit,tool_specs_generic,tool_specweave,tool_trae,tool_zenflow])
print(all_tools_data['label'].value_counts())

#Find structural and textual percentages
all_tools_data['textual_boilerplate_percentage'] = all_tools_data['textual_boilerplate_words'] / all_tools_data['total_words']
all_tools_data['structural_boilerplate_percentage'] = all_tools_data['structural_boilerplate_words'] / all_tools_data['total_words']

#Create a table for boilerplate percentage by label
print(all_tools_data.groupby('label')['boilerplate_percentage'].mean())
mean_by_tool = (
    all_tools_data.groupby('label')['boilerplate_percentage'].mean()
    .sort_values(ascending=False)
    .rename('avg_boilerplate_percentage')
    .reset_index()
    .iloc[:10]
)

#Create a table for structural boilerplate percentage
structural_mean_by_tool = (
    all_tools_data.groupby('label')['structural_boilerplate_percentage'].mean()
    .sort_values(ascending=False)
    .rename('avg_structural_boilerplate_percentage')
    .reset_index()
    .iloc[:10]
)

#Create a table for textual boilerplate percentage
textual_mean_by_tool = (
    all_tools_data.groupby('label')['textual_boilerplate_percentage'].mean()
    .sort_values(ascending=False)
    .rename('avg_textual_boilerplate_percentage')
    .reset_index()
    .iloc[:10]
)

print(mean_by_tool.head())

#Plot average boilerplate percentage
plt.bar(mean_by_tool['label'], mean_by_tool['avg_boilerplate_percentage'])

# Add labels and title
plt.xlabel('Tool')
plt.ylabel('Average Boilerplate Percentage')
plt.title('Average Boilerplate Percentage by Tool')
plt.xticks(rotation=45, ha='right')
plt.rc('xtick', labelsize=7)    # X tick labels
# Display the chart
plt.show()


#Plot average boilerplate with structural and textual
fig, ax = plt.subplots()

# Plot the base bars
ax.bar(mean_by_tool['label'], mean_by_tool['avg_boilerplate_percentage'], label='Average Boilerplate Percentage')

# Stack the second bars on top using bottom=product_a
ax.bar(mean_by_tool['label'], structural_mean_by_tool['avg_structural_boilerplate_percentage'], bottom=mean_by_tool['avg_boilerplate_percentage'], label='Average Structural Boilerplate Percentage')
# Stack the second bars on top using bottom=product_a
ax.bar(mean_by_tool['label'], textual_mean_by_tool['avg_textual_boilerplate_percentage'], bottom=structural_mean_by_tool['avg_structural_boilerplate_percentage'], label='Average Textual Boilerplate Percentage')

ax.set_xlabel('Tool')
ax.set_ylabel('Boilerplate Percentage')
ax.set_title('Average Boilerplate Percentage by Tool')
ax.legend()

plt.show()

#Plot average structural and textual boilerplate
fig, ax = plt.subplots()

# Plot the base bars
#ax.bar(mean_by_tool['label'], mean_by_tool['avg_boilerplate_percentage'], label='Average Boilerplate Percentage')

# Stack the second bars on top using bottom=product_a
ax.bar(mean_by_tool['label'], structural_mean_by_tool['avg_structural_boilerplate_percentage'],label='Average Structural Boilerplate Percentage', color='orange')
# Stack the second bars on top using bottom=product_a
ax.bar(mean_by_tool['label'], textual_mean_by_tool['avg_textual_boilerplate_percentage'], bottom=structural_mean_by_tool['avg_structural_boilerplate_percentage'], label='Average Textual Boilerplate Percentage', color='green')

ax.set_xlabel('Tool')
ax.set_ylabel('Boilerplate Percentage')
ax.set_title('Average Boilerplate Percentage by Tool')
ax.legend()

plt.show()

