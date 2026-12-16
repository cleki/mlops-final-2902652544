import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# path relative to this file so it works from any folder
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ai4i2020.csv")

# new column names for the 5 features
COLS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}
FEATURES = list(COLS.values())


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.rename(columns=COLS)
    X = df[FEATURES]
    y = df["Machine failure"]
    return X, y


def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def train_model(X_train, y_train):
    # best config from the W&B experiments (rf-exp-3)
    model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1_score": float(f1_score(y_test, pred)),
    }


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("accuracy:", round(metrics["accuracy"], 4))
    print("f1 score:", round(metrics["f1_score"], 4))
