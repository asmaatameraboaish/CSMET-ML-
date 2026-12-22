def add_clusters(df, labels):
    """Return a copy of the data with a Cluster column."""
    result = df.copy()
    result["Cluster"] = labels
    return result


def summarize_clusters(df_clustered):
    """Average age, income, spending and size for each cluster."""
    summary = df_clustered.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        AvgAge=("Age", "mean"),
        AvgIncome=("Income", "mean"),
        AvgSpending=("SpendingScore", "mean"),
        FemalePct=("Gender", lambda s: (s == "Female").mean() * 100),
    )
    return summary.round(1)


def _level(value, mean, std):
    """Return High / Medium / Low compared to the overall average."""
    if value > mean + 0.5 * std:
        return "High"
    if value < mean - 0.5 * std:
        return "Low"
    return "Medium"


def name_segments(summary, df_clustered):
    """Give each cluster a readable name based on income and spending."""
    inc_mean = df_clustered["Income"].mean()
    inc_std = df_clustered["Income"].std()
    sp_mean = df_clustered["SpendingScore"].mean()
    sp_std = df_clustered["SpendingScore"].std()

    names = []
    for _, row in summary.iterrows():
        income_level = _level(row["AvgIncome"], inc_mean, inc_std)
        spending_level = _level(row["AvgSpending"], sp_mean, sp_std)
        names.append(f"{income_level} Income / {spending_level} Spending")

    summary["Segment"] = names
    return summary