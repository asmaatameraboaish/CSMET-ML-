import pandas as pd

from src.config import DATA_PATH


def load_data():
    """Read the CSV file and return it as a DataFrame."""
    df = pd.read_csv(DATA_PATH)
    return df


def explore_data(df):
    """Print basic information about the dataset."""
    print("=== First 5 rows ===")
    print(df.head())

    print("\n=== Shape (rows, columns) ===")
    print(df.shape)

    print("\n=== Column names ===")
    print(df.columns.tolist())

    print("\n=== Column types and non-null counts ===")
    df.info()

    print("\n=== Statistics for numeric columns ===")
    print(df.describe())

    print("\n=== Gender distribution ===")
    print(df["Gender"].value_counts())