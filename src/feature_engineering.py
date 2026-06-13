def create_date_features(df):

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    df["dayofweek"] = df["date"].dt.dayofweek

    df["quarter"] = df["date"].dt.quarter

    df["weekofyear"] = (
        df["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    df["is_weekend"] = (
        df["dayofweek"] >= 5
    ).astype(int)

    return df
def create_lag_features(df):

    df = df.sort_values(
        ["store_nbr", "family", "date"]
    )

    df["lag_7"] = (
        df.groupby(
            ["store_nbr", "family"]
        )["sales"]
        .shift(7)
    )

    df["lag_14"] = (
        df.groupby(
            ["store_nbr", "family"]
        )["sales"]
        .shift(14)
    )

    df["lag_28"] = (
        df.groupby(
            ["store_nbr", "family"]
        )["sales"]
        .shift(28)
    )

    return df
def create_rolling_features(df):

    df["rolling_mean_7"] = (
        df.groupby(
            ["store_nbr", "family"]
        )["sales"]
        .transform(
            lambda x:
            x.shift(1)
             .rolling(7)
             .mean()
        )
    )

    return df