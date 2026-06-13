from sklearn.preprocessing import LabelEncoder

def encode_features(train, test):

    categorical_cols = [
        "family",
        "city",
        "state",
        "type_x",
        "locale",
        "type_y"
    ]

    for col in categorical_cols:

        if col in train.columns:

            encoder = LabelEncoder()

            combined = (
                train[col].astype(str).tolist()
                +
                test[col].astype(str).tolist()
            )

            encoder.fit(combined)

            train[col] = encoder.transform(
                train[col].astype(str)
            )

            test[col] = encoder.transform(
                test[col].astype(str)
            )

    return train, test