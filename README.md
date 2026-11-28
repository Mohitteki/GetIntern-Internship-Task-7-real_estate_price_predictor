# Real Estate Property Price Predictor (Regression Modeling)

- **Author:** Teki Mohit Sai Tulasi
- **Program:** GetIntern.in 8-Week Practical Data Science & ML Internship
- **Phase 2 / Week 7 Milestone Project:** House Price Prediction (Regression Modeling)

## Project Summary
This project trains and compares two regression algorithms, a baseline **Linear Regression** and a **Random Forest Regressor**, to predict house prices on the **California Housing** dataset (20,640 neighborhoods, 8 features). It benchmarks both models on an unseen test set using MAE, RMSE and R², and uses the best model to estimate prices for custom properties.

## Repository Contents
| File | Description |
|------|-------------|
| `real_estate_price_predictor.ipynb` | Executed notebook: training, MAE/R² outputs and custom property predictions |
| `california_housing.csv` | The dataset (20,640 rows, 9 columns) |
| `model_comparison.csv` | Metric comparison of both models |
| `actual_vs_predicted.png` | Actual vs predicted price chart for both models |
| `custom_property_predictions.png` | Output of the custom property price demo |
| `README.md` | Project documentation |

## Dataset
Source: California Housing dataset, loaded with `sklearn.datasets.fetch_california_housing()` (1990 US census data).

- **Features (8):** `MedInc` (median income in $10,000s), `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target:** `MedHouseVal`, the median house value in $100,000s (average $207,000)
- No missing values and no duplicates. Prices are capped at $500,000 (992 neighborhoods sit at the cap).
- **Split:** 80/20 with `random_state=42`, giving 16,512 training and 4,128 test neighborhoods.

## Models
- **Linear Regression** (baseline): `LinearRegression()`
- **Random Forest:** `RandomForestRegressor(n_estimators=100, random_state=42)`

## Metric Comparison (test set)
| Model | MAE ($) | MSE | RMSE ($) | R² |
|:------|--------:|----:|---------:|---:|
| Linear Regression | 53,320 | 0.5559 | 74,558 | 0.5758 |
| **Random Forest** | **32,754** | **0.2554** | **50,534** | **0.8051** |

**Train vs test R²**

| Model | Train R² | Test R² |
|:------|---------:|--------:|
| Linear Regression | 0.6126 | 0.5758 |
| Random Forest | 0.9736 | 0.8051 |

(MAE and RMSE are in dollars. MSE is in units of ($100,000)². R² is the share of price variation explained, where 1.0 is perfect.)

### Actual vs Predicted
![Actual vs predicted](actual_vs_predicted.png)

## Key Takeaways
- **Random Forest is the best model.** Its average error (MAE) is $32,754, which is 38.6% lower than Linear Regression's $53,320.
- Its R² of 0.8051 means it explains about 81% of the variation in house prices, versus 58% for Linear Regression.
- Linear Regression underfits: its low scores on both train (0.6126) and test (0.5758) data show a straight line is too simple for housing prices.
- Random Forest fits the training data much more closely (0.9736) than the test data (0.8051), but still generalizes far better than the linear model.
- **Median income is the strongest predictor** of price (52.5% of the forest's feature importance), followed by average occupancy (13.8%) and location (latitude and longitude, 8.9% each).

## Model Selection Summary
**Random Forest generalized better on this dataset and is the model used for the custom property predictions.**

- Housing prices depend on income, location and interactions between them, which are not purely linear. A straight line (Linear Regression) cannot capture this, so it underfits (test R² of only 0.5758).
- The forest of 100 trees captures these non-linear patterns and lowers the average error from $53,320 to $32,754 (38.6% lower).
- It fits the training data more closely than the test data (R² 0.9736 vs 0.8051), but its test accuracy is still far higher than the linear model's.
- **Possible improvements:** tuning the forest (`max_depth`, `min_samples_leaf`), gradient boosting, or adding engineered features such as distance to the coast.

## Custom Property Inference Demo
The best model (Random Forest) estimates prices for three custom properties. The dataset has no square footage, so each property is described with the dataset's own features (income, house age, rooms, bedrooms, population, occupancy and location).

![Custom property predictions](custom_property_predictions.png)

| Property | Median income | House age | Location | Estimated price |
|:---------|--------------:|----------:|:---------|----------------:|
| A: San Francisco, high-income area | $85,000 | 25 yrs | (37.77, -122.42) | **$449,178** |
| B: Los Angeles, mid-income area | $45,000 | 30 yrs | (34.05, -118.24) | **$198,877** |
| C: Fresno, lower-income area | $25,000 | 20 yrs | (36.74, -119.79) | **$68,762** |

**Full input features used for each property**

| Property | MedInc | HouseAge | AveRooms | AveBedrms | Population | AveOccup | Latitude | Longitude |
|:---------|-------:|---------:|---------:|----------:|-----------:|---------:|---------:|----------:|
| A | 8.5 | 25 | 6.5 | 1.0 | 1,200 | 2.8 | 37.77 | -122.42 |
| B | 4.5 | 30 | 5.0 | 1.1 | 2,000 | 3.2 | 34.05 | -118.24 |
| C | 2.5 | 20 | 5.2 | 1.1 | 1,500 | 3.5 | 36.74 | -119.79 |

The estimates rise with income and a coastal location, as expected. Property A lands close to the $500,000 price cap used in the dataset.

## Limitations
- The data is from 1990, so the estimates are not current market prices.
- Prices are capped at $500,000, so very expensive areas are underestimated.
- Each row is a neighborhood average, not a single house, so the predictions describe typical homes in an area.

## How to Run
```bash
pip install pandas numpy matplotlib scikit-learn jupyter tabulate
jupyter notebook real_estate_price_predictor.ipynb
```
The dataset loads automatically from scikit-learn. Run all cells from top to bottom.

## Tech Stack
Python 3, Pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook
