'''Feature engineering and preprocessing'''
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import(FunctionTransformer, OneHotEncoder, StandardScaler,)

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_addons",
    "avg_monthly_spend",
    "charge_diff",
]

CATEGORICAL_FEATURES = [
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "auto_pay",
    "tenure_group",
]


def add_features(data):
    """Return a copy with new features added."""
    out = data.copy()

    merge_cols = ADDON_COLS + ["MultipleLines"]
    for col in merge_cols:
        out[col] = out[col].replace(
            {
                "No internet service": "No",
                "No phone service": "No",
            }
        )

    out["num_addons"] = (
        (out[ADDON_COLS] == "Yes").sum(axis=1)
    )

    is_auto = out["PaymentMethod"].str.contains(
        "automatic"
    )
    out["auto_pay"] = np.where(is_auto, "Yes", "No")

    out["tenure_group"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"],
    ).astype(str)

    months = out["tenure"].replace(0, np.nan)
    average = out["TotalCharges"] / months
    out["avg_monthly_spend"] = average.fillna(
        out["MonthlyCharges"]
    )
    out["charge_diff"] = (
        out["MonthlyCharges"]
        - out["avg_monthly_spend"]
    )

    return out.drop(columns=["gender"])

def build_preprocessor():
    '''Build the unfitted preprocessing pipeline.'''
    num_pipe = Pipeline(
        [
            ('impute', SimpleImputer(strategy = 'median')),
            ('scale', StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )
    columns.set_output(transform="pandas")
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(add_features),
            ),
            ("columns", columns),
        ]
    )
