# House Price Prediction

Machine Learning course project: predict a property's approximate price from its location, area, rooms, finishing, floor and age.

## Models
- Linear Regression
- Random Forest Regressor

## Results (test set)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 633,423 | 840,965 | 0.904 |
| Random Forest | 348,680 | 493,601 | 0.967 |

Area and location are the strongest drivers of price (see `feature_importance.png`).

## Files
- `house_price_prediction.py` – data generation, training, evaluation, feature importance
- `houses.csv` – dataset (5,000 synthetic properties)
- `app.py` – interactive Streamlit app
- `results.csv`, `*.png` – outputs

## Run
```
pip install -r requirements.txt
python house_price_prediction.py
streamlit run app.py
```

> Note: the dataset is synthetic. Next step: train on real-world data and add more features.
