# Results and Conclusions

## 1. Goal
Group 200 mall customers into segments based on their annual income and spending score, using K-Means clustering.

## 2. Method
1. Cleaned the data (no missing values, no duplicates).
2. Kept 2 features: Income and SpendingScore.
3. Scaled them with StandardScaler.
4. Trained K-Means and chose K using the Elbow Method and Silhouette Score.

## 3. Choosing K
- Elbow Method: inertia dropped sharply until K = 5, then flattened.
- Silhouette Score: highest at K = 5 (0.555). K = 6 was close (0.540).
- The scatter plot also showed 5 natural groups.

Final choice: K = 5.

## 4. Customer Segments

| Cluster | Customers | Avg Age | Avg Income (k$) | Avg Spending | Segment |
|---|---|---|---|---|---|
| 0 | 81 | 42.7 | 55.3 | 49.5 | Medium Income / Medium Spending |
| 1 | 39 | 32.7 | 86.5 | 82.1 | High Income / High Spending |
| 2 | 22 | 25.3 | 25.7 | 79.4 | Low Income / High Spending |
| 3 | 35 | 41.1 | 88.2 | 17.1 | High Income / Low Spending |
| 4 | 23 | 45.2 | 26.3 | 20.9 | Low Income / Low Spending |

## 5. Marketing Recommendations
- Cluster 1 (best customers): keep them with loyalty rewards and early access to new products.
- Cluster 3 (rich but low spending): biggest growth chance. Try premium offers and personalized campaigns.
- Cluster 2 (young, low income, high spending): offer discounts, installment plans, and trendy products.
- Cluster 0 (average customers): the largest group, so use general offers to raise their spending slowly.
- Cluster 4 (careful spenders): low priority. Use low-cost campaigns such as discount coupons.

## 6. Limitations
- Small dataset (200 customers) from one mall.
- Spending Score is calculated by the mall, not a raw measurement.
- Only 2 features were used. Age and Gender were not part of the clustering.
- Age and gender differences between clusters are descriptive only, not proof of cause.
- K-Means assumes round, similar-sized groups and is sensitive to outliers.
- Results can change slightly with a different random_state.

## 7. Conclusion
K-Means found 5 clear and meaningful customer segments (Silhouette = 0.555). The segments are easy to explain and can be used to target marketing more effectively.

## 8. Future Improvements
- Add Age as a third feature and compare the results.
- Try other algorithms (Hierarchical Clustering, DBSCAN).
- Test on a larger real-world dataset.