from pathlib import Path
import gc

import numpy as np
import pandas as pd

try:
    import joblib
    import sklearn
    from scipy import sparse
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import OneHotEncoder
except ImportError as exc:
    raise ImportError(
        "\nStep 32 requires scikit-learn and scipy.\n"
        "Install them in the PyCharm terminal with:\n\n"
        "python -m pip install scikit-learn scipy\n"
    ) from exc


# ============================================================
# STEP 32 — POOLED OLS LINEAR REGRESSION BASELINE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "features_v1"
)

TRAIN_FILE = FEATURE_ROOT / "feature_matrix_train_2024.parquet"
VALIDATION_FILE = FEATURE_ROOT / "feature_matrix_validation_2025.parquet"
TEST_FILE = FEATURE_ROOT / "feature_matrix_test_2026.parquet"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "linear_regression"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "forecasting"
    / "linear_regression"
)

PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "predictions"
    / "linear_regression"
)

for path in [OUTPUT_ROOT, MODEL_ROOT, PREDICTION_ROOT]:
    path.mkdir(parents=True, exist_ok=True)

VALIDATION_PREDICTION_FILE = (
    PREDICTION_ROOT
    / "linear_regression_validation_2025.parquet"
)

TEST_PREDICTION_FILE = (
    PREDICTION_ROOT
    / "linear_regression_test_2026.parquet"
)

OVERALL_METRICS_FILE = (
    OUTPUT_ROOT
    / "linear_regression_accuracy_overall.csv"
)

NODE_METRICS_FILE = (
    OUTPUT_ROOT
    / "linear_regression_accuracy_by_node.csv"
)

HORIZON_METRICS_FILE = (
    OUTPUT_ROOT
    / "linear_regression_accuracy_by_horizon.csv"
)

COMPARISON_FILE = (
    OUTPUT_ROOT
    / "linear_regression_vs_seasonal24.csv"
)

SPECIFICATION_FILE = (
    OUTPUT_ROOT
    / "linear_regression_specification.csv"
)

TRAIN_COEFFICIENT_FILE = (
    OUTPUT_ROOT
    / "linear_regression_coefficients_train2024.csv"
)

FINAL_COEFFICIENT_FILE = (
    OUTPUT_ROOT
    / "linear_regression_coefficients_refit2024_2025.csv"
)

VALIDATION_MODEL_FILE = (
    MODEL_ROOT
    / "linear_regression_train2024.joblib"
)

FINAL_MODEL_FILE = (
    MODEL_ROOT
    / "linear_regression_refit2024_2025.joblib"
)


# ============================================================
# FORMAL MODEL SPECIFICATION
# ============================================================

TARGET_COLUMN = "target_rt_lmp"

#
# OLS V1 deliberately uses a subset of Feature Set V1.
#
# Excluded:
# - zone: nested within pnode_id
# - origin_rt_range_24 / 168: exact linear combinations of max-min
# - raw hour/day/month integers: cyclical encodings are used instead
#

NUMERIC_FEATURES = [
    "rt_lag_24",
    "rt_lag_48",
    "rt_lag_168",

    "origin_rt_lmp",

    "origin_rt_mean_24",
    "origin_rt_std_24",
    "origin_rt_min_24",
    "origin_rt_max_24",

    "origin_rt_mean_168",
    "origin_rt_std_168",
    "origin_rt_min_168",
    "origin_rt_max_168",

    "forecast_horizon_hour",
    "target_is_weekend",

    "target_hour_sin",
    "target_hour_cos",
    "target_dow_sin",
    "target_dow_cos",
    "target_month_sin",
    "target_month_cos",
]

CATEGORICAL_FEATURES = [
    "pnode_id",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

METADATA_COLUMNS = [
    "pnode_id",
    "pnode_name",
    "zone",
    "sample_group",
    "selection_role",
    "datetime_beginning_utc",
    "datetime_target_ept",
    "forecast_block_id",
    "forecast_origin_utc",
    "forecast_horizon_hour",
    "complete_24h_block",
]

READ_COLUMNS = list(
    dict.fromkeys(
        METADATA_COLUMNS
        + MODEL_FEATURES
        + [TARGET_COLUMN]
    )
)

EXPECTED_ROWS = {
    "VALIDATION": 1_314_000,
    "TEST": 983_400,
}

EXPECTED_NODES = 150


# ============================================================
# HELPERS
# ============================================================

def make_encoder():
    try:
        return OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )
    except TypeError:
        return OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse=True,
            dtype=np.float32,
        )


def load_matrix(file_path, split_name):
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing {split_name} feature matrix:\n{file_path}"
        )

    print(f"Loading {split_name}: {file_path.name}")

    df = pd.read_parquet(
        file_path,
        columns=READ_COLUMNS,
        engine="pyarrow",
    )

    df["datetime_beginning_utc"] = pd.to_datetime(
        df["datetime_beginning_utc"],
        utc=True,
        errors="raise",
    )

    df["forecast_origin_utc"] = pd.to_datetime(
        df["forecast_origin_utc"],
        utc=True,
        errors="raise",
    )

    df["pnode_id"] = pd.to_numeric(
        df["pnode_id"],
        errors="raise",
    ).astype("int64")

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="raise",
        ).astype("float32")

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="raise",
    ).astype("float64")

    missing = int(
        df[MODEL_FEATURES + [TARGET_COLUMN]]
        .isna()
        .sum()
        .sum()
    )

    if missing != 0:
        raise ValueError(
            f"{split_name}: {missing} missing model/target cells."
        )

    if df["pnode_id"].nunique() != EXPECTED_NODES:
        raise ValueError(
            f"{split_name}: expected {EXPECTED_NODES} nodes."
        )

    duplicates = int(
        df.duplicated(
            subset=[
                "pnode_id",
                "datetime_beginning_utc",
            ]
        ).sum()
    )

    if duplicates != 0:
        raise ValueError(
            f"{split_name}: {duplicates} duplicate node-hours."
        )

    print(f"{split_name} rows: {len(df):,}")
    return df


def calculate_metrics(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)

    valid = (
        np.isfinite(actual)
        &
        np.isfinite(forecast)
    )

    actual = actual[valid]
    forecast = forecast[valid]

    error = forecast - actual

    return {
        "n": int(len(actual)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
    }


def build_prediction_df(df, prediction):
    out = df[
        METADATA_COLUMNS
        + [
            TARGET_COLUMN,
            "rt_lag_24",
            "rt_lag_168",
        ]
    ].copy()

    out["forecast_linear_regression"] = np.asarray(
        prediction,
        dtype=float,
    )

    out["forecast_seasonal24"] = out["rt_lag_24"].astype(float)
    out["forecast_seasonal168"] = out["rt_lag_168"].astype(float)

    out["linear_error"] = (
        out["forecast_linear_regression"]
        -
        out[TARGET_COLUMN]
    )

    out["linear_absolute_error"] = out["linear_error"].abs()
    out["linear_squared_error"] = out["linear_error"] ** 2

    return out


MODEL_FORECAST_COLUMNS = {
    "LinearRegression_OLS": "forecast_linear_regression",
    "Seasonal24": "forecast_seasonal24",
    "Seasonal168": "forecast_seasonal168",
}


def overall_metrics(pred_df, split_name):
    records = []

    scopes = {
        "ALL_HOURS": pred_df,
        "COMPLETE_24H_BLOCKS": pred_df[
            pred_df["complete_24h_block"]
        ],
    }

    for scope_name, scope_df in scopes.items():
        for model_name, forecast_col in MODEL_FORECAST_COLUMNS.items():
            records.append(
                {
                    "split": split_name,
                    "evaluation_scope": scope_name,
                    "model": model_name,
                    **calculate_metrics(
                        scope_df[TARGET_COLUMN],
                        scope_df[forecast_col],
                    ),
                }
            )

    return records


def grouped_metrics(pred_df, split_name, group_cols):
    records = []

    for model_name, forecast_col in MODEL_FORECAST_COLUMNS.items():
        grouped = pred_df.groupby(
            group_cols,
            observed=True,
            sort=True,
        )

        for key, group_df in grouped:
            if not isinstance(key, tuple):
                key = (key,)

            row = {
                "split": split_name,
                "model": model_name,
            }

            for col, value in zip(group_cols, key):
                row[col] = value

            row.update(
                calculate_metrics(
                    group_df[TARGET_COLUMN],
                    group_df[forecast_col],
                )
            )

            records.append(row)

    return records


def save_coefficients(preprocessor, model, output_file, fit_name):
    names = preprocessor.get_feature_names_out()
    coefs = np.asarray(model.coef_, dtype=float)

    if len(names) != len(coefs):
        raise ValueError(
            "Transformed feature count does not match coefficient count."
        )

    coef_df = pd.DataFrame(
        {
            "fit": fit_name,
            "feature": names,
            "coefficient": coefs,
        }
    )

    intercept_df = pd.DataFrame(
        {
            "fit": [fit_name],
            "feature": ["INTERCEPT"],
            "coefficient": [float(model.intercept_)],
        }
    )

    coef_df = pd.concat(
        [intercept_df, coef_df],
        ignore_index=True,
    )

    coef_df["absolute_coefficient"] = (
        coef_df["coefficient"].abs()
    )

    coef_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# SAVE MODEL SPECIFICATION
# ============================================================

spec_rows = [
    {
        "item": "Model",
        "definition":
            "Pooled OLS Linear Regression with PNode fixed effects",
    },
    {
        "item": "Validation",
        "definition":
            "Fit 2024 -> evaluate 2025",
    },
    {
        "item": "Final test",
        "definition":
            "Refit 2024+2025 -> evaluate 2026",
    },
    {
        "item": "Hyperparameter tuning",
        "definition":
            "None",
    },
    {
        "item": "Zone predictor",
        "definition":
            "Excluded because zone is nested within PNode",
    },
    {
        "item": "Range features",
        "definition":
            "Excluded because range = max - min",
    },
    {
        "item": "Prediction clipping",
        "definition":
            "None",
    },
]

for feature in CATEGORICAL_FEATURES:
    spec_rows.append(
        {
            "item": "Categorical feature",
            "definition": feature,
        }
    )

for feature in NUMERIC_FEATURES:
    spec_rows.append(
        {
            "item": "Numeric feature",
            "definition": feature,
        }
    )

pd.DataFrame(spec_rows).to_csv(
    SPECIFICATION_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# LOAD TRAIN + VALIDATION
# ============================================================

print("========================================")
print("STEP 32 — LINEAR REGRESSION BASELINE")
print("========================================")
print(f"scikit-learn version: {sklearn.__version__}")

train_df = load_matrix(
    TRAIN_FILE,
    "TRAIN",
)

validation_df = load_matrix(
    VALIDATION_FILE,
    "VALIDATION",
)

if len(validation_df) != EXPECTED_ROWS["VALIDATION"]:
    raise ValueError("Validation row count mismatch.")


# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "pnode",
            make_encoder(),
            CATEGORICAL_FEATURES,
        ),
        (
            "numeric",
            "passthrough",
            NUMERIC_FEATURES,
        ),
    ],
    remainder="drop",
    sparse_threshold=1.0,
    verbose_feature_names_out=True,
)

print("\nFitting preprocessing on 2024...")

X_train = preprocessor.fit_transform(
    train_df[MODEL_FEATURES]
)

X_validation = preprocessor.transform(
    validation_df[MODEL_FEATURES]
)

if not sparse.issparse(X_train):
    X_train = sparse.csr_matrix(
        X_train,
        dtype=np.float32,
    )
else:
    X_train = X_train.tocsr()

if not sparse.issparse(X_validation):
    X_validation = sparse.csr_matrix(
        X_validation,
        dtype=np.float32,
    )
else:
    X_validation = X_validation.tocsr()

y_train = train_df[TARGET_COLUMN].to_numpy(
    dtype=np.float64
)

y_validation = validation_df[TARGET_COLUMN].to_numpy(
    dtype=np.float64
)

print(
    f"Transformed matrix: "
    f"{X_train.shape[0]:,} rows x "
    f"{X_train.shape[1]:,} columns"
)


# ============================================================
# FIT 2024 OLS -> VALIDATE 2025
# ============================================================

print("\nFitting OLS on 2024...")

validation_model = LinearRegression(
    fit_intercept=True,
    copy_X=False,
    n_jobs=-1,
)

validation_model.fit(
    X_train,
    y_train,
)

validation_pred = validation_model.predict(
    X_validation
)

if not np.isfinite(validation_pred).all():
    raise RuntimeError(
        "Non-finite validation predictions detected."
    )

save_coefficients(
    preprocessor,
    validation_model,
    TRAIN_COEFFICIENT_FILE,
    "TRAIN_2024",
)

joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": validation_model,
        "model_features": MODEL_FEATURES,
        "target": TARGET_COLUMN,
        "fit_period": "2024",
    },
    VALIDATION_MODEL_FILE,
    compress=3,
)

validation_pred_df = build_prediction_df(
    validation_df,
    validation_pred,
)

validation_pred_df.to_parquet(
    VALIDATION_PREDICTION_FILE,
    index=False,
    engine="pyarrow",
    compression="snappy",
)


# ============================================================
# VALIDATION METRICS
# ============================================================

overall_records = overall_metrics(
    validation_pred_df,
    "VALIDATION",
)

node_records = grouped_metrics(
    validation_pred_df,
    "VALIDATION",
    [
        "pnode_id",
        "pnode_name",
        "zone",
        "sample_group",
    ],
)

horizon_records = grouped_metrics(
    validation_pred_df,
    "VALIDATION",
    ["forecast_horizon_hour"],
)


# ============================================================
# REFIT SAME LOCKED SPECIFICATION ON 2024 + 2025
# ============================================================

print(
    "\nRefitting the locked OLS specification "
    "on 2024 + 2025..."
)

X_refit = sparse.vstack(
    [
        X_train,
        X_validation,
    ],
    format="csr",
)

y_refit = np.concatenate(
    [
        y_train,
        y_validation,
    ]
)

del X_train
del X_validation
gc.collect()

final_model = LinearRegression(
    fit_intercept=True,
    copy_X=False,
    n_jobs=-1,
)

final_model.fit(
    X_refit,
    y_refit,
)

save_coefficients(
    preprocessor,
    final_model,
    FINAL_COEFFICIENT_FILE,
    "REFIT_2024_2025",
)

joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": final_model,
        "model_features": MODEL_FEATURES,
        "target": TARGET_COLUMN,
        "fit_period": "2024+2025",
    },
    FINAL_MODEL_FILE,
    compress=3,
)

del X_refit
del y_refit
del y_train
del y_validation
del train_df
gc.collect()


# ============================================================
# FINAL TEST 2026
# ============================================================

test_df = load_matrix(
    TEST_FILE,
    "TEST",
)

if len(test_df) != EXPECTED_ROWS["TEST"]:
    raise ValueError("Test row count mismatch.")

print("\nTransforming 2026 test data...")

X_test = preprocessor.transform(
    test_df[MODEL_FEATURES]
)

if not sparse.issparse(X_test):
    X_test = sparse.csr_matrix(
        X_test,
        dtype=np.float32,
    )
else:
    X_test = X_test.tocsr()

test_pred = final_model.predict(
    X_test
)

if not np.isfinite(test_pred).all():
    raise RuntimeError(
        "Non-finite test predictions detected."
    )

del X_test
gc.collect()

test_pred_df = build_prediction_df(
    test_df,
    test_pred,
)

test_pred_df.to_parquet(
    TEST_PREDICTION_FILE,
    index=False,
    engine="pyarrow",
    compression="snappy",
)


# ============================================================
# TEST METRICS
# ============================================================

overall_records.extend(
    overall_metrics(
        test_pred_df,
        "TEST",
    )
)

node_records.extend(
    grouped_metrics(
        test_pred_df,
        "TEST",
        [
            "pnode_id",
            "pnode_name",
            "zone",
            "sample_group",
        ],
    )
)

horizon_records.extend(
    grouped_metrics(
        test_pred_df,
        "TEST",
        ["forecast_horizon_hour"],
    )
)


# ============================================================
# SAVE METRICS
# ============================================================

overall_df = pd.DataFrame(
    overall_records
)

overall_df.to_csv(
    OVERALL_METRICS_FILE,
    index=False,
    encoding="utf-8-sig",
)

pd.DataFrame(
    node_records
).to_csv(
    NODE_METRICS_FILE,
    index=False,
    encoding="utf-8-sig",
)

pd.DataFrame(
    horizon_records
).to_csv(
    HORIZON_METRICS_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# OLS VS SEASONAL24
# ============================================================

comparison_rows = []

for split_name in ["VALIDATION", "TEST"]:
    for scope in [
        "ALL_HOURS",
        "COMPLETE_24H_BLOCKS",
    ]:

        temp = overall_df[
            (
                overall_df["split"]
                ==
                split_name
            )
            &
            (
                overall_df["evaluation_scope"]
                ==
                scope
            )
        ].set_index("model")

        linear_mae = float(
            temp.loc[
                "LinearRegression_OLS",
                "mae",
            ]
        )

        s24_mae = float(
            temp.loc[
                "Seasonal24",
                "mae",
            ]
        )

        linear_rmse = float(
            temp.loc[
                "LinearRegression_OLS",
                "rmse",
            ]
        )

        s24_rmse = float(
            temp.loc[
                "Seasonal24",
                "rmse",
            ]
        )

        comparison_rows.append(
            {
                "split": split_name,
                "evaluation_scope": scope,
                "linear_mae": linear_mae,
                "seasonal24_mae": s24_mae,
                "mae_improvement_absolute":
                    s24_mae - linear_mae,
                "mae_improvement_percent":
                    (
                        (s24_mae - linear_mae)
                        / s24_mae
                        * 100
                    ),
                "linear_rmse": linear_rmse,
                "seasonal24_rmse": s24_rmse,
                "rmse_improvement_absolute":
                    s24_rmse - linear_rmse,
                "rmse_improvement_percent":
                    (
                        (s24_rmse - linear_rmse)
                        / s24_rmse
                        * 100
                    ),
            }
        )

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    COMPARISON_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n========================================")
print("OVERALL ACCURACY")
print("========================================")

print(
    overall_df
    .round(4)
    .to_string(index=False)
)

print("\n========================================")
print("OLS VS SEASONAL24")
print("========================================")

print(
    comparison_df
    .round(4)
    .to_string(index=False)
)

print("\n========================================")
print("STEP 32 — COMPLETE")
print("========================================")

print("\nValidation:")
print("Train 2024 -> Evaluate 2025")

print("\nFinal test:")
print("Refit 2024+2025 -> Evaluate 2026")

print("\nNo hyperparameter tuning.")
print("No test-set tuning.")
print("No prediction clipping.")

print("\nMain metrics:")
print(OVERALL_METRICS_FILE)

print("\nComparison:")
print(COMPARISON_FILE)

print("\nFinal model:")
print(FINAL_MODEL_FILE)
