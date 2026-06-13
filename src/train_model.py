from predict import create_submission
from preprocess_final import encode_features
from model_baseline import train_xgb
from feature_engineering import (
    create_date_features,
    create_lag_features,
    create_rolling_features
)
from preprocessing import load_data
import pandas as pd
import matplotlib.pyplot as plt

train, test, stores, oil, holidays, transactions = load_data()
train["date"] = pd.to_datetime(train["date"])
test["date"] = pd.to_datetime(test["date"])
train = create_date_features(train)
train = create_lag_features(train)
train = create_rolling_features(train)
latest_features = (
    train
    .sort_values("date")
    .groupby(
        ["store_nbr", "family"]
    )
    .last()[
        [
            "lag_7",
            "lag_14",
            "lag_28",
            "rolling_mean_7"
        ]
    ]
    .reset_index()
)
test = create_date_features(test)
test = test.merge(
    latest_features,
    on=["store_nbr", "family"],
    how="left"
)
train = train.merge(
    stores,
    on="store_nbr",
    how="left"
)

test = test.merge(
    stores,
    on="store_nbr",
    how="left"
)
oil["date"] = pd.to_datetime(oil["date"])
train = train.merge(
    oil,
    on="date",
    how="left"
)

test = test.merge(
    oil,
    on="date",
    how="left"
)
print(
    test[
        ["lag_7", "lag_14", "lag_28", "rolling_mean_7"]
    ].head()
)
train["dcoilwtico"] = (
    train["dcoilwtico"]
    .ffill()
    .bfill()
)

test["dcoilwtico"] = (
    test["dcoilwtico"]
    .ffill()
    .bfill()
)
# ==========================
# HOLIDAYS
# ==========================

holidays["date"] = pd.to_datetime(
    holidays["date"]
)

holiday_features = holidays[
    ["date", "type", "locale"]
].copy()

holiday_features["is_holiday"] = 1

train = train.merge(
    holiday_features,
    on="date",
    how="left"
)

test = test.merge(
    holiday_features,
    on="date",
    how="left"
)

train["is_holiday"] = (
    train["is_holiday"]
    .fillna(0)
)

test["is_holiday"] = (
    test["is_holiday"]
    .fillna(0)
)
train = train.fillna(0)
test = test.fillna(0)
daily_sales = train.groupby("date")["sales"].sum()
daily_sales.plot(figsize=(15,6))
plt.title("Daily Store Sales")
plt.show()
train, test = encode_features(
    train,
    test
)
print(
    train[
        [
            "lag_7",
            "lag_14",
            "lag_28"
        ]
    ].head(35)
)
model, features = train_xgb(train)

submission = create_submission(
    model,
    test,
    features
)