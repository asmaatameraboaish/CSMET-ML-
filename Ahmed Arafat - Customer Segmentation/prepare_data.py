"""Data loading and preparation helpers for Mall Customer Segmentation."""

from pathlib import Path
import pandas as pd

# Default dataset path and the two features used for clustering
DATA_PATH = Path(__file__).resolve().parent / "data" / "Mall_Customers.csv"
FEATURE_COLUMNS = ["Annual Income (k$)", "Spending Score (1-100)"]


def load_and_prepare_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Mall_Customers.csv, run basic checks, and return (full_df, features_df)."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please place Mall_Customers.csv inside the data/ directory."
        )

    df = pd.read_csv(path)

    # Basic data quality checks
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Missing values per column:\n{df.isnull().sum().to_string()}")

    duplicate_count = int(df.duplicated().sum())
    print(f"Duplicate rows found: {duplicate_count}")
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Dropped {duplicate_count} duplicate row(s).")

    # Verify required feature columns exist
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Drop any rows with missing values in the clustering features
    feature_nulls = int(df[FEATURE_COLUMNS].isnull().any(axis=1).sum())
    if feature_nulls > 0:
        df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
        print(f"Dropped {feature_nulls} row(s) with missing feature values.")

    X = df[FEATURE_COLUMNS].copy()
    print(f"Prepared feature matrix shape: {X.shape}")
    return df, X


if __name__ == "__main__":
    full_df, features_df = load_and_prepare_data()
    print("\nFirst 5 rows of selected features:")
    print(features_df.head())
    print("\nSummary statistics:")
    print(features_df.describe().round(2))
