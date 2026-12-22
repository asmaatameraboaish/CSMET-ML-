# Metrica - Customer Segmentation Dashboard

Metrica is an interactive customer segmentation dashboard built with Python and Streamlit. It uses machine learning to analyze mall customer data and identify customer groups based on age, annual income, and spending score.

## Features

- **Overview:** Explore key statistics and insights about the customer dataset.
- **Customer Segments:** Discover and visualize customer groups identified using K-Means clustering.
- **Customer Prediction:** Predict the segment of a customer based on their age, annual income, and spending score.
- **Data Explorer:** Explore and search through the original customer dataset.
- **Interactive Visualizations:** Understand customer behavior through charts and visual analysis.

## Machine Learning Workflow

1. **Data Preprocessing:** Load and validate the dataset and select relevant features.
2. **Feature Scaling:** Apply `StandardScaler` to standardize the input features.
3. **Clustering:** Use `KMeans` to group customers into 5 clusters.
4. **Dimensionality Reduction:** Apply `PCA` to visualize customer clusters in two dimensions.
5. **Model Evaluation:** Evaluate clustering performance using the Silhouette Score.

### Model Configuration

- Algorithm: K-Means
- Number of clusters: 5
- Input features:
  - Age
  - Annual Income (k$)
  - Spending Score (1-100)
- Silhouette Score: Approximately 0.417

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |

## Dataset

The project uses the **Mall Customer Segmentation** dataset from Kaggle, containing 200 customer records.

[View the dataset on Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

## Project Structure

```text
ml-customer-segmentation/
|-- mall_app.py
|-- ml_model.py
|-- pages.py
|-- Mall_Customers.csv
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- styles/
    |-- style.css
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Shahdasklany/ml-customer-segmentation.git
```

### 2. Navigate to the project directory

```bash
cd ml-customer-segmentation
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run mall_app.py
```

The dashboard will open in your browser.

## Author

Developed by Shahd Alasklany as a Machine Learning project.