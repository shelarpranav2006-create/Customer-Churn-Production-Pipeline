"""Train churn models and save the best one.

Run:  python train.py
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import add_features

DATA_PATH = "data/Telco-Customer-Churn.csv"
MODEL_PATH = "churn_model.joblib"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumServices"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "TenureGroup",
]

# Business assumptions: an offer costs $100; a saved churner is worth $300 net.
OFFER_COST = 100
SAVED_CUSTOMER_GAIN = 300


def load_data():
    df = pd.read_csv(DATA_PATH)
    # TotalCharges is text and blank for new customers -> make numeric, fill with 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["customerID", "Churn"])
    return X, y


def make_pipeline(model):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", preprocess),
        ("model", model),
    ])


def profit(y_true, y_pred):
    """Money made by sending a retention offer to every predicted churner."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tp * SAVED_CUSTOMER_GAIN - fp * OFFER_COST


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # class_weight="balanced" because only ~27% of customers churn.
    models = {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=1000),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {"model__n_estimators": [200], "model__max_depth": [8, 12],
             "model__min_samples_leaf": [5, 15]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
            {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]},
        ),
    }

    results = {}
    for name, (model, params) in models.items():
        search = GridSearchCV(make_pipeline(model), params, cv=5, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)

        proba = search.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "pipeline": search.best_estimator_,
            "AUC-ROC": roc_auc_score(y_test, proba),
            "PR-AUC": average_precision_score(y_test, proba),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "Profit ($)": profit(y_test, pred),
        }
        print(f"{name}: best params {search.best_params_}")

    table = pd.DataFrame(results).T.drop(columns="pipeline").astype(float)
    print("\nTest set results:\n", table.round(3).to_string())

    # Pick the model that makes the most money, not just the highest accuracy.
    best = table["Profit ($)"].idxmax()
    joblib.dump(results[best]["pipeline"], MODEL_PATH)
    print(f"\nBest model: {best} -> saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
