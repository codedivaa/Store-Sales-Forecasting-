# 🏪 Store Sales Forecasting using XGBoost & Time Series Feature Engineering

> 🏅 Kaggle Competition Achievement: Achieved a Public Leaderboard Score of **0.55** and secured **Rank #877** through advanced time-series feature engineering and XGBoost modeling.

## 📌 Overview

This project was developed as part of the Kaggle **Store Sales - Time Series Forecasting** competition.

The objective is to forecast future sales for multiple stores and product families using historical sales data, promotions, holidays, oil prices, and store metadata.

Unlike traditional regression problems, this project focuses on **time series forecasting**, where historical patterns, seasonality, and temporal dependencies play a critical role.

---

## 🎯 Problem Statement

Retail businesses need accurate sales forecasts to:

* Optimize inventory management
* Improve supply chain planning
* Reduce overstocking and stockouts
* Increase operational efficiency
* Support strategic business decisions

The goal is to predict future sales values for unseen dates across multiple stores and product categories.

---

## 🏆 Competition Performance

### Kaggle Competition

Store Sales - Time Series Forecasting

### Final Public Leaderboard Results

| Metric                | Result  |
| --------------------- | ------- |
| Initial Public Score  | 1.447   |
| Improved Public Score | 0.55    |
| Improvement           | ~62%    |
| Global Rank           | **877** |

### Highlights

* Improved Kaggle leaderboard score from **1.447 → 0.55**
* Achieved **Global Rank #877**
* Reduced Validation MAE from **127.17 → 98.59**
* Implemented advanced time-series feature engineering techniques
* Successfully leveraged lag features and rolling statistics for forecasting


### Improved Model

After implementing advanced time-series feature engineering:

| Metric                   | Score    |
| ------------------------ | -------- |
| Public Leaderboard Score | **0.55** |

### Improvement Achieved

```text
1.447 → 0.55

Approximate Improvement:
62%
```

This improvement was achieved primarily through:

* Lag Features
* Rolling Window Statistics
* Improved Feature Engineering
* Better Temporal Pattern Capture

---

## 📂 Dataset

The project utilizes multiple datasets provided by Kaggle:

### train.csv

Historical sales records.

### test.csv

Future records requiring predictions.

### stores.csv

Store-level metadata.

### oil.csv

Historical oil prices.

### holidays_events.csv

National and regional holidays.

### transactions.csv

Store transaction information.

---

## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* XGBoost
* Kaggle

---

## 🏗️ Project Architecture

```text
StoreSalesForecasting
│
├── data
│   ├── train.csv
│   ├── test.csv
│   ├── stores.csv
│   ├── oil.csv
│   ├── holidays_events.csv
│   └── transactions.csv
│
├── src
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── preprocess_final.py
│   ├── model_baseline.py
│   ├── predict.py
│   ├── train_model.py
│   └── utils.py
│
├── outputs
│   └── submission.csv
│
├── models
│
├── requirements.txt
│
└── README.md
```

---

## 🔄 Machine Learning Pipeline

```text
Raw Data
    │
    ▼
Data Cleaning
    │
    ▼
Date Feature Extraction
    │
    ▼
Store Metadata Integration
    │
    ▼
Oil Price Integration
    │
    ▼
Holiday Feature Integration
    │
    ▼
Lag Feature Generation
    │
    ▼
Rolling Statistics
    │
    ▼
Categorical Encoding
    │
    ▼
XGBoost Training
    │
    ▼
Prediction Generation
    │
    ▼
Kaggle Submission
```

---

## 🧠 Feature Engineering

### Date Features

Extracted from the date column:

* Year
* Month
* Day
* Day of Week
* Quarter
* Week of Year
* Weekend Indicator

---

### Store Features

Integrated information such as:

* City
* State
* Store Type
* Cluster

---

### Oil Price Features

Merged historical oil prices to capture macroeconomic trends affecting consumer spending.

---

### Holiday Features

Created holiday indicators using:

* Holiday Type
* Locale
* Holiday Flag

---

### Lag Features

Implemented historical sales-based lag features:

```text
lag_7
lag_14
lag_28
```

These features allow the model to learn temporal dependencies from past sales behavior.

---

### Rolling Statistics

Implemented moving averages to capture sales trends:

```text
rolling_mean_7
```

Rolling statistics significantly improved forecasting performance.

---

## 🤖 Model

### XGBoost Regressor

Model Configuration:

```python
'''XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)'''
```

---

## 📊 Validation Results

### Baseline

```text
Validation MAE: 127.17
```

### Improved Version

```text
Validation MAE: 98.59
```

### Improvement

```text
127.17 → 98.59

Approximate Reduction:
22%
```

---

## 🚀 Key Achievements

✅ Built a complete end-to-end Time Series Forecasting Pipeline

✅ Integrated multiple external datasets

✅ Implemented advanced feature engineering

✅ Improved Kaggle public score from **1.447 to 0.55**

✅ Reduced validation MAE from **127.17 to 98.59**

✅ Successfully deployed a competition-grade forecasting workflow

---

## ▶️ How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train Model

```bash
python src/train_model.py
```

### Generate Submission

```bash
python src/train_model.py
```

Generated file:

```text
outputs/submission.csv
```

---

## 📈 Future Improvements

Potential enhancements include:

* Rolling Mean 14 & 28
* Transaction-Based Features
* Additional Lag Windows
* Hyperparameter Optimization
* TimeSeriesSplit Validation
* LightGBM Ensemble
* CatBoost Ensemble

---

## 👩‍💻 Author


GitHub: https://github.com/codedivaa
