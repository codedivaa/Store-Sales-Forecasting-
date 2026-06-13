import pandas as pd


def create_submission(model, test, features):

    predictions = model.predict(
        test[features]
    )

    submission = pd.DataFrame({
        "id": test["id"],
        "sales": predictions
    })

    submission.to_csv(
        "outputs/submission.csv",
        index=False
    )

    print("Submission file saved!")

    return submission