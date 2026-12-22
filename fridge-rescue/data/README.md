# Data

`final_food_waste_dataset_v2.csv` — **1,615,904 rows × 20 columns** (about 211 MB, too large to track in git).

- Download / place it here as `data/final_food_waste_dataset_v2.csv` to run `src/train.py`.
- `sample_2100_rows.csv` is a class-balanced sample (700 rows per risk level) so you can explore the schema without the full file.

| Column | Meaning |
|---|---|
| `household_key`, `PRODUCT_ID`, `DAY` | Household, product and day of the transaction |
| `COMMODITY_DESC`, `final_category` | Product type and the 10 grouped categories |
| `QUANTITY`, `SALES_VALUE` | Units bought and amount spent |
| `estimated_shelf_life` | Estimated shelf life in days (set per category) |
| `quantity_level` | Low / Medium / High purchase quantity |
| `waste_risk` | **Target**: Low / Medium / High |
| `shopping_recommendation` | Safe to Purchase / Buy Moderate Quantity / Reduce Purchase Quantity |
| `purchase_frequency`, `category_purchase_frequency`, `unique_category_count` | Household buying behaviour |
| `purchase_interval`, `average_purchase_interval` | Days between purchases |
| `waste_score`, `category_risk_score`, `household_consumption_ratio`, `average_spending_per_item` | Engineered features |
