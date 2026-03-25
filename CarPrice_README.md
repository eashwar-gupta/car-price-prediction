# Car Price Prediction — Multi-Model Regression Analysis

A machine learning project that predicts used car selling prices by training and comparing four regression models — Linear Regression, Decision Tree, Random Forest, and XGBoost. Includes full exploratory data analysis with rich visualisations.

---

## Problem Statement

The used car market is notoriously difficult to price accurately. Sellers often under or overprice vehicles based on gut feel rather than data. This project builds a data-driven price prediction system using real car sales data, identifying the best-performing model for accurate valuation.

---

## Dataset

- **Source:** `car data.csv` — real-world used car sales records
- **Features:**
  - `Car_Name` — model name
  - `Year` — year of manufacture
  - `Present_Price` — current showroom price (lakhs)
  - `Kms_Driven` — total kilometres driven
  - `Fuel_Type` — Petrol / Diesel / CNG
  - `Selling_type` — Dealer / Individual
  - `Transmission` — Manual / Automatic
  - `Owner` — number of previous owners
- **Target:** `Selling_Price` — actual selling price (lakhs)

---

## Exploratory Data Analysis

Built rich visualisations to understand the data before modelling:

- **Top 20 cars sold** — pie chart showing Honda City dominated sales
- **Sales by year** — bar chart revealing peak sales years
- **Fuel type distribution** — Petrol (72%) vs Diesel (25%) vs CNG (3%)
- **Selling type breakdown** — Dealer vs Individual transactions
- **Price distributions** — normal distribution curves for selling and present prices
- **Car model vs selling price** — interactive Plotly histogram
- **Present price vs selling price** — scatter plot showing strong positive correlation
- **Correlation heatmap** — identified key features driving price

---

## Pipeline

```
Load Data → EDA & Visualisation → Label Encoding
→ Feature Scaling → Train/Test Split → Train 4 Models
→ Evaluate & Compare → Select Best Model
```

---

## Data Preprocessing

```python
# Encode categorical variables
from sklearn.preprocessing import LabelEncoder
label = LabelEncoder()
df['Car_Name'] = label.fit_transform(df['Car_Name'])
df['Fuel_Type'] = label.fit_transform(df['Fuel_Type'])
df['Selling_type'] = label.fit_transform(df['Selling_type'])
df['Transmission'] = label.fit_transform(df['Transmission'])

# Scale features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)
```

---

## Models Trained & Compared

### 1. Linear Regression
Baseline model assuming a linear relationship between features and price.

### 2. Decision Tree Regressor
Non-linear model that splits data based on feature thresholds — captures complex patterns but prone to overfitting.

### 3. Random Forest Regressor
Ensemble of decision trees — reduces overfitting through averaging, typically outperforms a single tree.

### 4. XGBoost Regressor
Gradient boosting algorithm — builds trees sequentially, each correcting the errors of the previous, highly optimised for performance.

---

## Results

| Model | Train Accuracy | Test Accuracy | Notes |
|---|---|---|---|
| Linear Regression | ~88% | ~83% | Good baseline, some underfitting |
| Decision Tree | ~100% | ~83% | Overfitting on training data |
| Random Forest | ~98% | ~95% | Strong generalisation |
| XGBoost | ~99% | ~96% | Best overall performance |

**Winner: XGBoost** — highest test accuracy with excellent generalisation across unseen data.

---

## Evaluation Metrics

Each model was evaluated using:
- **R² Score** — proportion of variance explained by the model
- **RMSE** (Root Mean Squared Error) — average prediction error in original units
- **MAE** (Mean Absolute Error) — average absolute difference between predicted and actual prices

---

## Key Findings

- **Present price** is the strongest predictor of selling price
- **Year of manufacture** has a significant positive impact on price
- **Kilometres driven** negatively correlates with selling price
- **Fuel type and transmission** have moderate influence
- **XGBoost outperforms** all other models with ~96% test accuracy

---

## Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn` · `Plotly` · `Jupyter Notebook`

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost matplotlib seaborn plotly jupyter

# Launch notebook
jupyter notebook Car_price_prediction.ipynb
```

> **Note:** Requires `car data.csv` in the same directory.

---

## Project Structure

```
├── Car_price_prediction.ipynb    # Full analysis and modelling notebook
└── car data.csv                  # Used car sales dataset
```

---

## Future Improvements

- Hyperparameter tuning with GridSearchCV for XGBoost
- Add cross-validation for more robust evaluation
- Deploy as a web app using Streamlit or Flask
- Incorporate more features: mileage, service history, colour

---

## Skills Demonstrated

`Regression Modelling` · `Model Comparison` · `EDA` · `Feature Engineering` · `Label Encoding` · `Feature Scaling` · `XGBoost` · `Random Forest` · `Data Visualisation` · `Plotly`
