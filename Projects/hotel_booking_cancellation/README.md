# Hotel Booking Cancellation Prediction

Predict whether a hotel reservation will be **canceled**, using what is known at booking time (lead time, price, guests, market segment, ...). Includes a full machine learning notebook and a Streamlit web app.

<p align="center">
  <img src="assets/ui_preview.png" alt="Streamlit app preview" width="900">
</p>

## Why this project

A canceled booking is an empty room. If a hotel can spot risky bookings early, it can ask for a deposit, send a reminder, or plan its overbooking more carefully.

## Dataset

[Hotel Booking Cancellation Prediction](https://www.kaggle.com/datasets/youssefaboelwafa/hotel-booking-cancellation-prediction) (Kaggle): 36,285 bookings, 17 columns. The target is `booking status` (`Canceled` / `Not_Canceled`), with about 33% of the bookings canceled.

The CSV is not included in this repository. Download it and place it at `data/booking.csv`.

## Approach

1. **Cleaning:** dropped `Booking_ID`, extracted year, month, and day of week from the reservation date, and fixed 37 impossible dates (`2018-2-29`).
2. **EDA:** target balance, lead time vs cancellation, cancellation rate by market segment, correlations.
3. **Encoding:** `Canceled = 1` as the positive class, and one `LabelEncoder` per text column.
4. **Split and scaling:** 80/20 stratified split, `StandardScaler` fitted on the training set only (no data leakage).
5. **PCA:** 2-component projection for visualization.
6. **Modeling:** 9 classifiers with default settings: Logistic Regression, KNN, Naive Bayes, Decision Tree, SVM, Random Forest, AdaBoost, Gradient Boosting, XGBoost.
7. **Evaluation:** accuracy, precision, recall, F1, confusion matrix, and feature importance.

## Results

Test set of 7,257 bookings, positive class = `Canceled`:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** | **0.903** | 0.886 | 0.807 | **0.844** |
| XGBoost | 0.894 | 0.869 | 0.795 | 0.831 |
| Decision Tree | 0.870 | 0.805 | 0.797 | 0.801 |
| KNN | 0.854 | 0.794 | 0.747 | 0.770 |
| Gradient Boosting | 0.859 | 0.838 | 0.707 | 0.767 |
| SVM | 0.849 | 0.827 | 0.683 | 0.748 |
| AdaBoost | 0.813 | 0.753 | 0.641 | 0.693 |
| Logistic Regression | 0.808 | 0.753 | 0.618 | 0.679 |
| Naive Bayes | 0.423 | 0.360 | 0.983 | 0.527 |

**Takeaways**
- Random Forest catches about 8 in 10 canceled bookings, and is right about 9 times out of 10 when it flags one.
- The most important features are lead time, average price, special requests, reservation month, and market segment.
- Naive Bayes has the highest recall but flags almost everything as canceled, so its high recall is not useful on its own.

## Project structure

```
.
├── .streamlit/
│   └── config.toml                        # violet theme
├── assets/
│   └── ui_preview.png
├── data/
│   └── booking.csv                        # download from Kaggle (not included)
├── model/                                 # created by the notebook
│   ├── best_booking_model.pkl
│   ├── encoders.pkl
│   ├── feature_columns.pkl
│   └── scaler.pkl
├── hotel_booking_cancellation.ipynb       # full analysis and model training
├── main.py                                # app entry point
├── model_utils.py                         # loading the model and predicting
├── ui.py                                  # page components (form, result panel)
├── style.css                              # custom styling
├── requirements.txt
└── README.md
```

## How to run

**1. Train the model (notebook)**

```bash
pip install numpy pandas seaborn matplotlib scikit-learn xgboost jupyter
jupyter notebook hotel_booking_cancellation.ipynb
```

Run all cells. The last code cell saves four `.pkl` files into the `model/` folder (create the folder first if it does not exist).

**2. Run the app**

```bash
pip install -r requirements.txt
streamlit run main.py
```

Then open `http://localhost:8501`.


## Deploy

The app can be deployed for free on [Streamlit Community Cloud](https://streamlit.io/cloud): push this repository to GitHub, connect it, and set the main file path to `main.py`. The model file is around 58 MB, so use [Git LFS](https://git-lfs.com/) if GitHub warns about its size.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, seaborn, matplotlib, Streamlit.

## Author

Built by Salma Kandil