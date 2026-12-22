# Customer Segmentation using K-Means Clustering

A clean, beginner-to-intermediate friendly Machine Learning project that segments mall customers into actionable groups using **K-Means Clustering**, complete with evaluation charts and an interactive **Streamlit** web app.

## Project Goal

Understand customer spending behavior by grouping customers based on two key features:
- **Annual Income (k$)**
- **Spending Score (1-100)**

Using the **Elbow Method (WCSS)** and **Silhouette Score**, the model partitions customers into **5 distinct segments**, each paired with a plain-English description and marketing recommendation.

## Dataset

- **Name:** Mall Customer Segmentation Data (`Mall_Customers.csv`, 200 customers)
- **Source:** [Kaggle – Mall Customer Segmentation Tutorial in Python](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

## Project Structure

```text
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   └── Mall_Customers.csv      # Dataset
├── outputs/
│   ├── kmeans_model.pkl        # Trained K-Means model (k=5)
│   ├── scaler.pkl              # Fitted StandardScaler
│   ├── metrics.json            # Silhouette Score, cluster counts & labels
│   ├── elbow_method.png        # Elbow Method (WCSS) plot
│   └── clusters_2d.png         # 2D customer clusters scatter plot
├── prepare_data.py             # Data loading, quality checks & feature selection
├── train.py                    # Elbow Method, training, evaluation & chart export
├── predict.py                  # Inference helper with marketing recommendations
└── app.py                      # Interactive Streamlit web application
```

## Setup & Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ML_project
   ```

2. **(Optional) Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Train the Model & Generate Charts
Run the training script to perform the Elbow Method, train K-Means (`k=5`), compute the Silhouette Score, and save the model, scaler, and plots into `outputs/`:

```bash
python train.py
```

### 2. Launch the Streamlit Web App
Start the interactive dashboard:

```bash
streamlit run app.py
```

Use the sidebar to enter a customer's **Annual Income (k$)** and **Spending Score (1-100)**, then click **Predict Segment** to view their predicted group, description, and marketing recommendation.

## Customer Segments Overview

| Segment | Profile | Typical Strategy |
| :--- | :--- | :--- |
| **VIP / Target Customers** | High income, high spending | Exclusive loyalty perks & early access |
| **Careful / Frugal Spenders** | High income, low spending | Quality, durability & value messaging |
| **Impulsive / Trend-Seekers** | Low income, high spending | Flash sales, bundles & social campaigns |
| **Budget-Conscious** | Low income, low spending | Discounts, clearance & cashback |
| **Balanced / Standard** | Medium income, medium spending | Seasonal promos & rewards programs |
