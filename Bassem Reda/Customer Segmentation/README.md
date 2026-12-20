# Customer Segmentation Using K-Means Clustering

A machine learning project that groups 200 mall customers into segments
based on their annual income and spending score.

## Dataset
Mall Customers Dataset (Kaggle: vjchoudhary7/customer-segmentation-tutorial-in-python).
200 customers, 5 columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100).
The file is expected at `data/Mall_Customers.csv`.

## Project Structure
```
customer-segmentation/
├── data/                  # original and cleaned data
├── outputs/
│   ├── figures/           # all saved plots
│   └── clustered_customers.csv
├── src/
│   ├── config.py          # paths and settings
│   ├── data_loader.py     # load and explore data
│   ├── preprocessing.py   # cleaning, feature selection, scaling
│   ├── visualization.py   # all plots
│   ├── clustering.py      # K-Means, Elbow, Silhouette
│   └── analysis.py        # cluster summary and naming
├── main.py                # runs the full pipeline
├── requirements.txt
├── README.md
└── RESULTS.md             # findings and recommendations
```

## How to Run
1. Create and activate a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Put `Mall_Customers.csv` inside the `data/` folder.
4. Run:
   ```
   python main.py
   ```

## Method
1. Data exploration and cleaning (no missing values or duplicates).
2. Visualization of distributions and relationships.
3. Features: Income and SpendingScore.
4. Scaling with StandardScaler.
5. Choosing K with the Elbow Method and Silhouette Score (K = 5).
6. Training K-Means and analyzing each cluster.

## Results
K = 5 gave the best Silhouette Score (0.555). The segments are:

| Segment | Customers |
|---|---|
| Medium Income / Medium Spending | 81 |
| High Income / High Spending | 39 |
| Low Income / High Spending | 22 |
| High Income / Low Spending | 35 |
| Low Income / Low Spending | 23 |

![Customer Segments](outputs/figures/07_clusters.png)

See `RESULTS.md` for details, recommendations, and limitations.

## Libraries
pandas, numpy, matplotlib, seaborn, scikit-learn