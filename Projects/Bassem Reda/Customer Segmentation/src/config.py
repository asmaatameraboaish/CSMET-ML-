from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
CLEAN_DATA_PATH = BASE_DIR / "data" / "Mall_Customers_clean.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


RANDOM_STATE = 42
FEATURES = ["Income", "SpendingScore"]
N_CLUSTERS = 5
K_RANGE = range(1, 11)
SILHOUETTE_K_RANGE = range(2, 11)
CLUSTERED_PATH = OUTPUTS_DIR / "clustered_customers.csv"