
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. Load QQP Dataset
# ==========================================

train_path = "data/train-00000-of-00001.parquet"
validation_path = "data/validation-00000-of-00001.parquet"

train_df = pd.read_parquet(train_path)
validation_df = pd.read_parquet(validation_path)

# Combine train and validation for label distribution
all_df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

# ==========================================
# Figure 4.1: QQP Label Distribution
# ==========================================

label_counts = all_df["label"].value_counts().sort_index()

labels = ["Non-duplicate", "Duplicate"]
values = [
    label_counts.get(0, 0),
    label_counts.get(1, 0)
]

plt.figure(figsize=(8, 5))

bars = plt.bar(labels, values)

plt.title("QQP Label Distribution", fontsize=14)
plt.xlabel("Question Pair Category")
plt.ylabel("Number of Question Pairs")

plt.bar_label(
    bars,
    labels=[f"{v:,}" for v in values],
    padding=3
)

plt.tight_layout()
plt.savefig(
    "Figure_4.1_QQP_Label_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ==========================================
# Figure 4.2: Question Length Distribution
# ==========================================

# Use question1 and question2 from training data
questions = pd.concat(
    [train_df["question1"], train_df["question2"]],
    ignore_index=True
).dropna()

word_counts = questions.astype(str).str.split().str.len()

plt.figure(figsize=(8, 5))

plt.hist(
    word_counts,
    bins=40,
    edgecolor="black"
)

plt.title("Question Length Distribution", fontsize=14)
plt.xlabel("Number of Words per Question")
plt.ylabel("Number of Questions")

plt.tight_layout()
plt.savefig(
    "Figure_4.2_Question_Length_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ==========================================
# Print Statistics for Verification
# ==========================================

print("Label Distribution:")
print(label_counts)

print("\nQuestion Length Statistics:")
print(word_counts.describe(percentiles=[0.5, 0.95]))

print("\nBoth figures have been generated successfully!")
