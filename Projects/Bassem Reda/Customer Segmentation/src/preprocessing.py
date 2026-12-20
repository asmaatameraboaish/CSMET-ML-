import pandas as pd
import pandas as pd
from sklearn.preprocessing import StandardScaler

def check_missing_values(df):
    """Print the number of missing values in each column."""
    print("=== Missing values per column ===")
    print(df.isnull().sum())


def check_duplicates(df):
    """Print the number of fully duplicated rows."""
    print("\n=== Duplicated rows ===")
    print(df.duplicated().sum())


def check_outliers_iqr(df, columns):
    """Count outliers in each column using the IQR rule."""
    print("\n=== Outliers (IQR rule) ===")
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        print(f"{col}: {len(outliers)} outliers (valid range: {lower:.1f} to {upper:.1f})")


def rename_columns(df):
    """Give the columns shorter and easier names."""
    df = df.rename(
        columns={
            "Annual Income (k$)": "Income",
            "Spending Score (1-100)": "SpendingScore",
        }
    )
    return df


def clean_data(df):
    """Run all checks, then return the cleaned DataFrame."""
    check_missing_values(df)
    check_duplicates(df)

    df = rename_columns(df)
    check_outliers_iqr(df, ["Age", "Income", "SpendingScore"])

    # Remove duplicates and missing values (none expected, but this keeps the pipeline safe)
    df = df.drop_duplicates()
    df = df.dropna()

    print("\n=== Shape after cleaning ===")
    print(df.shape)
    return df


def select_features(df, features):
    """Return only the columns used for clustering."""
    X = df[features].copy()
    print("\n=== Selected features ===")
    print(X.head())
    print(f"Shape: {X.shape}")
    return X


def scale_features(X):
    """Standardize features to mean 0 and std 1."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    print("\n=== Scaled features (first 5 rows) ===")
    print(X_scaled_df.head())
    print("\n=== Mean after scaling ===")
    print(X_scaled_df.mean().round(2))
    print("\n=== Std after scaling ===")
    print(X_scaled_df.std(ddof=0).round(2))
    return X_scaled, scaler