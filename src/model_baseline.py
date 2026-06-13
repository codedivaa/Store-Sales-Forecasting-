from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

def train_xgb(train):
    features = [
        col for col in train.columns
        if col not in ["sales", "date"]
    ]

    print("TRAIN FEATURES:")
    print(features)
    X = train[features]
    y = train["sales"]

    split_idx = int(len(train) * 0.8)

    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]

    X_valid = X.iloc[split_idx:]
    y_valid = y.iloc[split_idx:]

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_valid)

    mae = mean_absolute_error(
        y_valid,
        preds
    )

    print(f"Validation MAE: {mae}")

    return model, features