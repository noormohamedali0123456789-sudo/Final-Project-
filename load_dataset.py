from datasets import load_dataset
import pandas as pd
dataset = load_dataset("SalKhan12/prompt-safety-dataset")
train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()
print(train_df.head())
print(train_df.shape)
print(train_df["label"].value_counts())
old_df = pd.read_parquet("Files/train-00000-of-00001.parquet")
new_df = train_df[["text", "label"]]
merged_df = pd.concat([old_df, new_df], ignore_index=True)
print("Old dataset:", old_df.shape)
print("New_dataset:", new_df.shape)
print("Merged datset:", merged_df.shape)
print(dataset)
merged_df.to_parquet("Files/merged_dataset.parquet", index=False)