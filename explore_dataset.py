import pandas as pd
from pathlib import Path

dataset_path = Path("datasets/ESC-50")

df = pd.read_csv(dataset_path / "meta/esc50.csv")

print("First five rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nCategory counts:")
print(df["category"].value_counts())

print("\nNumber of categories:")
print(df["category"].nunique())

print("\nNumber of audio files:")
print(len(list((dataset_path / "audio").glob("*.wav"))))
