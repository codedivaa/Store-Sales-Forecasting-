import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")


def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    stores = pd.read_csv(os.path.join(DATA_DIR, "stores.csv"))
    oil = pd.read_csv(os.path.join(DATA_DIR, "oil.csv"))
    holidays = pd.read_csv(os.path.join(DATA_DIR, "holidays_events.csv"))
    transactions = pd.read_csv(os.path.join(DATA_DIR, "transactions.csv"))

    return train, test, stores, oil, holidays, transactions