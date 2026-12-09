import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

Path("figures").mkdir(exist_ok=True)
file_types = ["proposals", "tasks", "designs"]
labels = ["Proposals", "Tasks", "Designs"]

# Get average boilerplate percentages for each file
structural_percentages = []
textual_percentages = []

for file_type in file_types:
    summary = pd.read_csv(f"results/{file_type}/boilerplate_summary.csv")

    structural = summary.loc[summary["metric"] == "Average structural boilerplate", "percentage"].iloc[0]
    textual = summary.loc[summary["metric"] == "Average textual boilerplate", "percentage"].iloc[0]

    structural_percentages.append(structural)
    textual_percentages.append(textual)

# Fig 1: Avg boilerplate percentage by file type
x = np.arange(len(file_types))

plt.figure(figsize=(6, 4))
plt.bar(x, structural_percentages, width=0.5, label="Structural boilerplate", color="blue")
plt.bar(x, textual_percentages, width=0.5, bottom=structural_percentages, label="Textual boilerplate",
        color="orange")

# Display total boilerplate percentage above each bar
for i in range(len(file_types)):
    total = structural_percentages[i] + textual_percentages[i]

    plt.text(x[i], total + 0.05, f"{total:.2f}%", ha="center")

plt.xticks(x, labels)
plt.ylabel("Average boilerplate (%)")
plt.ylim(0, 3.5)
plt.legend()
plt.tight_layout()
plt.savefig("figures/boilerplate_comparison.pdf", bbox_inches="tight")
plt.show()

# Get boilerplate distribution for each file type
no_boilerplate = []
low_boilerplate = []
higher_boilerplate = []

for file_type in file_types:
    distribution = pd.read_csv(f"results/{file_type}/boilerplate_distribution.csv")

    zero = distribution.loc[distribution["metric"] == "Files with no detected boilerplate", "value"].iloc[0]
    zero_to_five = distribution.loc[distribution["metric"] == "Files with 0–5% boilerplate", "value"].iloc[0]
    five_to_ten = distribution.loc[distribution["metric"] == "Files with >5–10% boilerplate", "value"].iloc[0]
    ten_to_twenty = distribution.loc[distribution["metric"] == "Files with >10–20% boilerplate", "value"].iloc[0]
    above_twenty = distribution.loc[distribution["metric"] == "Files with >20% boilerplate", "value"].iloc[0]
    total = zero_to_five + five_to_ten + ten_to_twenty + above_twenty

    no_boilerplate.append((zero / total) * 100)
    low_boilerplate.append(((zero_to_five - zero) / total) * 100)
    higher_boilerplate.append(((five_to_ten + ten_to_twenty + above_twenty) / total) * 100)

# Fig 2: Distribution of detected boilerplate
plt.figure(figsize=(6, 3.5))
plt.barh(labels, no_boilerplate, height=0.5, label="0%", color="lightgray")
plt.barh(labels, low_boilerplate, height=0.5, left=no_boilerplate, label=">0–5%", color="blue")
plt.barh(labels, higher_boilerplate, height=0.5, left=np.array(no_boilerplate) + np.array(low_boilerplate), label=">5%",
         color="orange")
plt.xlabel("Percentage of files (%)")
plt.xlim(0, 100)
plt.gca().invert_yaxis()
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
plt.tight_layout()
plt.savefig("figures/boilerplate_distribution.pdf", bbox_inches="tight")
plt.show()

# Fig 3: Threshold sensitivity
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
colors = ["blue", "orange", "green"]
markers = ["o", "s", "^"]

for i in range(len(file_types)):
    file_type = file_types[i]

    repo_thresholds = pd.read_csv(f"results/{file_type}/repo_thresholds.csv")
    heading_thresholds = pd.read_csv(f"results/{file_type}/heading_thresholds.csv")

    # Repo threshold sensitivity
    axes[0].plot(
        repo_thresholds["minimum_repositories"],
        repo_thresholds["boilerplate_percentage"],
        color=colors[i],
        marker=markers[i],
        label=labels[i]
    )

    # Heading threshold sensitivity
    axes[1].plot(
        heading_thresholds["minimum_heading_percentage"],
        heading_thresholds["boilerplate_percentage"],
        color=colors[i],
        marker=markers[i],
        label=labels[i]
    )

# Repo threshold plot
axes[0].set_title("(a) Repository threshold")
axes[0].set_xlabel("Minimum distinct repositories")
axes[0].set_ylabel("Average boilerplate (%)")
axes[0].set_xticks([2, 3, 5, 10, 20, 50])
axes[0].set_ylim(0, 3.5)
axes[0].axvline(x=5, color="gray", linestyle="--")

# Heading threshold plot
axes[1].set_title("(b) Heading threshold")
axes[1].set_xlabel("Minimum heading frequency (%)")
axes[1].set_xticks([5, 10, 20, 30, 50])
axes[1].set_ylim(0, 3.5)
axes[1].axvline(x=20, color="gray", linestyle="--")

# Add shared legend
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", ncol=3)
fig.tight_layout(rect=[0, 0.1, 1, 1])
fig.savefig("figures/threshold_sensitivity.pdf", bbox_inches="tight")
plt.show()
