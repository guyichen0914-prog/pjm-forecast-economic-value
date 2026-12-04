from pathlib import Path
import gc
import os
import time

import numpy as np
import pandas as pd

try:
    import joblib
    import lightgbm as lgb
    from scipy import sparse
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
except ImportError as exc:
    raise ImportError(
        "\nStep 34A requires lightgbm, scikit-learn, scipy, and pyarrow.\n"
        "Install them in the PyCharm terminal with:\n\n"
        "python -m pip install lightgbm scikit-learn scipy pyarrow\n"
    ) from exc


# ============================================================
# STEP 34A
# LightGBM Nonlinear Forecasting Model
# ============================================================
#
# Formal protocol:
#
#   2024 -> Training
#   2025 -> Validation / hyperparameter selection
#   Lock specification
#   2024 + 2025 -> Refit
#   2026 -> Final untouched test
#
# Primary tuning metric:
#
#   MAE — Mean Absolute Error
#
# IMPORTANT:
#
# 2026 is NEVER used for:
#
# - feature selection
# - hyperparameter tuning
# - early stopping
# - model specification decisions
#
# Fair comparison:
#
# LightGBM uses the SAME predictor information set as
# Step 32 OLS and Step 33 XGBoost.
#
# This keeps the comparison focused on model form:
#
# linear vs boosted nonlinear tree models.
#
# NOTE:
# This version uses the current LightGBM sklearn API:
#
#   eval_X=...
#   eval_y=...
#
# instead of deprecated eval_set=...
# ============================================================


# ============================================================
# 1. PROJECT PATHS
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

TRAIN_FILE = (
    FEATURE_ROOT
    / "feature_matrix_train_2024.parquet"
)

VALIDATION_FILE = (
    FEATURE_ROOT
    / "feature_matrix_validation_2025.parquet"
)

TEST_FILE = (
    FEATURE_ROOT
    / "feature_matrix_test_2026.parquet"
)


# ------------------------------------------------------------
# Existing model predictions used only for comparison.
# ------------------------------------------------------------

OLS_PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "predictions"
    / "linear_regression"
)

OLS_VALIDATION_FILE = (
    OLS_PREDICTION_ROOT
    / "linear_regression_validation_2025.parquet"
)

OLS_TEST_FILE = (
    OLS_PREDICTION_ROOT
    / "linear_regression_test_2026.parquet"
)


XGB_PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "predictions"
    / "xgboost"
)

XGB_VALIDATION_FILE = (
    XGB_PREDICTION_ROOT
    / "xgboost_validation_2025.parquet"
)

XGB_TEST_FILE = (
    XGB_PREDICTION_ROOT
    / "xgboost_test_2026.parquet"
)


# ------------------------------------------------------------
# Step 34A outputs.
# ------------------------------------------------------------

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "lightgbm"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "forecasting"
    / "lightgbm"
)

PREDICTION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "predictions"
    / "lightgbm"
)

for folder in [
    OUTPUT_ROOT,
    MODEL_ROOT,
    PREDICTION_ROOT,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 2. OUTPUT FILES
# ============================================================

TUNING_RESULTS_FILE = (
    OUTPUT_ROOT
    / "lightgbm_tuning_results.csv"
)

OVERALL_METRICS_FILE = (
    OUTPUT_ROOT
    / "lightgbm_accuracy_overall.csv"
)

NODE_METRICS_FILE = (
    OUTPUT_ROOT
    / "lightgbm_accuracy_by_node.csv"
)

HORIZON_METRICS_FILE = (
    OUTPUT_ROOT
    / "lightgbm_accuracy_by_horizon.csv"
)

COMPARISON_FILE = (
    OUTPUT_ROOT
    / "lightgbm_vs_baselines.csv"
)

FEATURE_IMPORTANCE_FILE = (
    OUTPUT_ROOT
    / "lightgbm_feature_importance_gain.csv"
)

SPECIFICATION_FILE = (
    OUTPUT_ROOT
    / "lightgbm_specification.csv"
)

RUN_MANIFEST_FILE = (
    OUTPUT_ROOT
    / "lightgbm_run_manifest.csv"
)

VALIDATION_PREDICTION_FILE = (
    PREDICTION_ROOT
    / "lightgbm_validation_2025.parquet"
)

TEST_PREDICTION_FILE = (
    PREDICTION_ROOT
    / "lightgbm_test_2026.parquet"
)

VALIDATION_MODEL_FILE = (
    MODEL_ROOT
    / "lightgbm_best_validation_model.joblib"
)

FINAL_MODEL_FILE = (
    MODEL_ROOT
    / "lightgbm_refit_2024_2025.joblib"
)


# ============================================================
# 3. COMPUTE CONFIGURATION
# ============================================================

RANDOM_STATE = 42

CPU_THREADS = max(
    1,
    (os.cpu_count() or 2) - 1,
)

print(
    f"CPU threads: {CPU_THREADS}"
)


# ============================================================
# 4. FORMAL TARGET AND FEATURE SET
# ============================================================

TARGET_COLUMN = "target_rt_lmp"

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

MODEL_FEATURES = (
    CATEGORICAL_FEATURES
    +
    NUMERIC_FEATURES
)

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
        +
        MODEL_FEATURES
        +
        [
            TARGET_COLUMN,
            "rt_lag_24",
            "rt_lag_168",
        ]
    )
)

EXPECTED_NODES = 150

EXPECTED_ROWS = {
    "TRAIN": 1_288_800,
    "VALIDATION": 1_314_000,
    "TEST": 983_400,
}


# ============================================================
# 5. TUNING CANDIDATES
# ============================================================

TUNING_CANDIDATES = [
    {
        "candidate": "LGB_A",
        "num_leaves": 31,
        "max_depth": 6,
        "learning_rate": 0.05,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },
    {
        "candidate": "LGB_B",
        "num_leaves": 63,
        "max_depth": 8,
        "learning_rate": 0.05,
        "min_child_samples": 50,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    },
    {
        "candidate": "LGB_C",
        "num_leaves": 31,
        "max_depth": 8,
        "learning_rate": 0.03,
        "min_child_samples": 100,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_lambda": 2.0,
        "reg_alpha": 0.0,
    },
    {
        "candidate": "LGB_D",
        "num_leaves": 15,
        "max_depth": 5,
        "learning_rate": 0.08,
        "min_child_samples": 50,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_lambda": 2.0,
        "reg_alpha": 0.05,
    },
    {
        "candidate": "LGB_E",
        "num_leaves": 63,
        "max_depth": 10,
        "learning_rate": 0.03,
        "min_child_samples": 100,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_lambda": 3.0,
        "reg_alpha": 0.05,
    },
]

MAX_ESTIMATORS = 1500
EARLY_STOPPING_ROUNDS = 75


# ============================================================
# 6. HELPERS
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


def load_matrix(
    file_path,
    split_name,
):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing {split_name} feature matrix:\n"
            f"{file_path}"
        )

    print(
        f"\nLoading {split_name}: "
        f"{file_path.name}"
    )

    df = pd.read_parquet(
        file_path,
        columns=READ_COLUMNS,
        engine="pyarrow",
    )

    df[
        "datetime_beginning_utc"
    ] = pd.to_datetime(
        df[
            "datetime_beginning_utc"
        ],
        utc=True,
        errors="raise",
    )

    df[
        "forecast_origin_utc"
    ] = pd.to_datetime(
        df[
            "forecast_origin_utc"
        ],
        utc=True,
        errors="raise",
    )

    df[
        "pnode_id"
    ] = pd.to_numeric(
        df[
            "pnode_id"
        ],
        errors="raise",
    ).astype(
        "int64"
    )

    for column in NUMERIC_FEATURES:

        df[
            column
        ] = pd.to_numeric(
            df[
                column
            ],
            errors="raise",
        ).astype(
            "float32"
        )

    df[
        TARGET_COLUMN
    ] = pd.to_numeric(
        df[
            TARGET_COLUMN
        ],
        errors="raise",
    ).astype(
        "float32"
    )

    expected_rows = EXPECTED_ROWS[
        split_name
    ]

    if len(df) != expected_rows:

        raise ValueError(
            f"{split_name}: "
            f"{len(df):,} rows, "
            f"expected {expected_rows:,}."
        )

    if (
        df[
            "pnode_id"
        ]
        .nunique()
        != EXPECTED_NODES
    ):

        raise ValueError(
            f"{split_name}: "
            f"expected {EXPECTED_NODES} nodes."
        )

    missing_count = int(
        df[
            MODEL_FEATURES
            +
            [TARGET_COLUMN]
        ]
        .isna()
        .sum()
        .sum()
    )

    if missing_count != 0:

        raise ValueError(
            f"{split_name}: "
            f"{missing_count} missing model/target cells."
        )

    duplicate_count = int(
        df.duplicated(
            subset=[
                "pnode_id",
                "datetime_beginning_utc",
            ]
        ).sum()
    )

    if duplicate_count != 0:

        raise ValueError(
            f"{split_name}: "
            f"{duplicate_count} duplicate node-hours."
        )

    print(
        f"{split_name} rows: "
        f"{len(df):,}"
    )

    return df


def to_csr(
    matrix,
):

    if sparse.issparse(
        matrix
    ):

        return matrix.tocsr()

    return sparse.csr_matrix(
        matrix,
        dtype=np.float32,
    )


def calculate_metrics(
    actual,
    forecast,
):

    actual = np.asarray(
        actual,
        dtype=float,
    )

    forecast = np.asarray(
        forecast,
        dtype=float,
    )

    valid = (
        np.isfinite(actual)
        &
        np.isfinite(forecast)
    )

    actual = actual[
        valid
    ]

    forecast = forecast[
        valid
    ]

    error = (
        forecast
        -
        actual
    )

    return {
        "n": int(
            len(actual)
        ),

        "mae": float(
            np.mean(
                np.abs(
                    error
                )
            )
        ),

        "rmse": float(
            np.sqrt(
                np.mean(
                    error ** 2
                )
            )
        ),

        "bias": float(
            np.mean(
                error
            )
        ),
    }


def make_lightgbm_model(
    params,
    n_estimators,
):

    return lgb.LGBMRegressor(
        objective="regression",

        n_estimators=int(
            n_estimators
        ),

        num_leaves=int(
            params[
                "num_leaves"
            ]
        ),

        max_depth=int(
            params[
                "max_depth"
            ]
        ),

        learning_rate=float(
            params[
                "learning_rate"
            ]
        ),

        min_child_samples=int(
            params[
                "min_child_samples"
            ]
        ),

        subsample=float(
            params[
                "subsample"
            ]
        ),

        # Required for subsample < 1.0
        # to actually be applied.
        subsample_freq=1,

        colsample_bytree=float(
            params[
                "colsample_bytree"
            ]
        ),

        reg_lambda=float(
            params[
                "reg_lambda"
            ]
        ),

        reg_alpha=float(
            params[
                "reg_alpha"
            ]
        ),

        random_state=RANDOM_STATE,
        bagging_seed=RANDOM_STATE,
        feature_fraction_seed=RANDOM_STATE,
        data_random_seed=RANDOM_STATE,

        n_jobs=CPU_THREADS,

        importance_type="gain",

        verbosity=-1,
    )


def load_prediction_column(
    file_path,
    split_name,
    forecast_column,
):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required previous-model prediction file is missing:\n"
            f"{file_path}"
        )

    df = pd.read_parquet(
        file_path,
        columns=[
            "pnode_id",
            "datetime_beginning_utc",
            forecast_column,
        ],
        engine="pyarrow",
    )

    df[
        "datetime_beginning_utc"
    ] = pd.to_datetime(
        df[
            "datetime_beginning_utc"
        ],
        utc=True,
        errors="raise",
    )

    if (
        len(df)
        != EXPECTED_ROWS[
            split_name
        ]
    ):

        raise ValueError(
            f"{split_name}: "
            f"{forecast_column} row count mismatch."
        )

    return df


def build_prediction_df(
    source_df,
    lightgbm_prediction,
    ols_file,
    xgb_file,
    split_name,
):

    out = source_df[
        METADATA_COLUMNS
        +
        [
            TARGET_COLUMN,
            "rt_lag_24",
            "rt_lag_168",
        ]
    ].copy()

    out[
        "forecast_lightgbm"
    ] = np.asarray(
        lightgbm_prediction,
        dtype=float,
    )

    out[
        "forecast_seasonal24"
    ] = out[
        "rt_lag_24"
    ].astype(
        float
    )

    out[
        "forecast_seasonal168"
    ] = out[
        "rt_lag_168"
    ].astype(
        float
    )

    ols = load_prediction_column(
        ols_file,
        split_name,
        "forecast_linear_regression",
    )

    xgb = load_prediction_column(
        xgb_file,
        split_name,
        "forecast_xgboost",
    )

    out = out.merge(
        ols,
        how="left",
        on=[
            "pnode_id",
            "datetime_beginning_utc",
        ],
        validate="one_to_one",
    )

    out = out.merge(
        xgb,
        how="left",
        on=[
            "pnode_id",
            "datetime_beginning_utc",
        ],
        validate="one_to_one",
    )

    if (
        out[
            [
                "forecast_linear_regression",
                "forecast_xgboost",
            ]
        ]
        .isna()
        .any()
        .any()
    ):

        raise RuntimeError(
            f"{split_name}: "
            f"missing previous-model forecasts after merge."
        )

    out[
        "lightgbm_error"
    ] = (
        out[
            "forecast_lightgbm"
        ]
        -
        out[
            TARGET_COLUMN
        ]
    )

    out[
        "lightgbm_absolute_error"
    ] = (
        out[
            "lightgbm_error"
        ]
        .abs()
    )

    out[
        "lightgbm_squared_error"
    ] = (
        out[
            "lightgbm_error"
        ]
        ** 2
    )

    return out


MODEL_FORECAST_COLUMNS = {
    "LightGBM":
        "forecast_lightgbm",

    "XGBoost":
        "forecast_xgboost",

    "LinearRegression_OLS":
        "forecast_linear_regression",

    "Seasonal24":
        "forecast_seasonal24",

    "Seasonal168":
        "forecast_seasonal168",
}


def collect_overall_metrics(
    prediction_df,
    split_name,
):

    records = []

    scopes = {
        "ALL_HOURS":
            prediction_df,

        "COMPLETE_24H_BLOCKS":
            prediction_df[
                prediction_df[
                    "complete_24h_block"
                ]
            ],
    }

    for (
        scope_name,
        scope_df,
    ) in scopes.items():

        for (
            model_name,
            forecast_column,
        ) in MODEL_FORECAST_COLUMNS.items():

            records.append(
                {
                    "split":
                        split_name,

                    "evaluation_scope":
                        scope_name,

                    "model":
                        model_name,

                    **calculate_metrics(
                        scope_df[
                            TARGET_COLUMN
                        ],
                        scope_df[
                            forecast_column
                        ],
                    ),
                }
            )

    return records


def collect_grouped_metrics(
    prediction_df,
    split_name,
    group_columns,
):

    records = []

    for (
        model_name,
        forecast_column,
    ) in MODEL_FORECAST_COLUMNS.items():

        grouped = prediction_df.groupby(
            group_columns,
            observed=True,
            sort=True,
        )

        for group_key, group_df in grouped:

            if not isinstance(
                group_key,
                tuple,
            ):

                group_key = (
                    group_key,
                )

            record = {
                "split":
                    split_name,

                "model":
                    model_name,
            }

            for (
                column,
                value,
            ) in zip(
                group_columns,
                group_key,
            ):

                record[
                    column
                ] = value

            record.update(
                calculate_metrics(
                    group_df[
                        TARGET_COLUMN
                    ],
                    group_df[
                        forecast_column
                    ],
                )
            )

            records.append(
                record
            )

    return records


def save_feature_importance(
    model,
    feature_names,
    output_file,
):

    booster = model.booster_

    gain = (
        booster
        .feature_importance(
            importance_type="gain"
        )
        .astype(float)
    )

    if len(
        gain
    ) != len(
        feature_names
    ):

        raise ValueError(
            "Feature-importance length mismatch."
        )

    importance_df = pd.DataFrame(
        {
            "feature":
                feature_names,

            "gain":
                gain,
        }
    )

    total_gain = float(
        importance_df[
            "gain"
        ]
        .sum()
    )

    if total_gain > 0:

        importance_df[
            "gain_share"
        ] = (
            importance_df[
                "gain"
            ]
            /
            total_gain
        )

    else:

        importance_df[
            "gain_share"
        ] = 0.0

    importance_df = (
        importance_df
        .sort_values(
            "gain",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    importance_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 7. LOAD TRAIN + VALIDATION
# ============================================================

print(
    "========================================"
)

print(
    "STEP 34A — LIGHTGBM"
)

print(
    "========================================"
)

print(
    f"LightGBM version: "
    f"{lgb.__version__}"
)

train_df = load_matrix(
    TRAIN_FILE,
    "TRAIN",
)

validation_df = load_matrix(
    VALIDATION_FILE,
    "VALIDATION",
)


# ============================================================
# 8. PREPROCESSING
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

print(
    "\nFitting preprocessing on 2024..."
)

X_train = preprocessor.fit_transform(
    train_df[
        MODEL_FEATURES
    ]
)

X_validation = preprocessor.transform(
    validation_df[
        MODEL_FEATURES
    ]
)

X_train = to_csr(
    X_train
)

X_validation = to_csr(
    X_validation
)

y_train = (
    train_df[
        TARGET_COLUMN
    ]
    .to_numpy(
        dtype=np.float32,
    )
)

y_validation = (
    validation_df[
        TARGET_COLUMN
    ]
    .to_numpy(
        dtype=np.float32,
    )
)

feature_names = (
    preprocessor
    .get_feature_names_out()
)

print(
    f"Transformed training matrix: "
    f"{X_train.shape[0]:,} rows x "
    f"{X_train.shape[1]:,} columns"
)


# ============================================================
# 9. TUNING ON 2025 VALIDATION
# ============================================================

print(
    "\n========================================"
)

print(
    "2025 VALIDATION TUNING"
)

print(
    "========================================"
)

tuning_records = []

best_model = None
best_candidate = None
best_validation_mae = np.inf
best_validation_rmse = np.inf
best_validation_prediction = None
best_iteration_count = None


for candidate in TUNING_CANDIDATES:

    candidate_name = (
        candidate[
            "candidate"
        ]
    )

    print(
        f"\nTraining {candidate_name}..."
    )

    start_time = time.time()

    model = make_lightgbm_model(
        params=candidate,
        n_estimators=MAX_ESTIMATORS,
    )

    #
    # Current LightGBM sklearn API:
    #
    # eval_X + eval_y
    #
    # instead of deprecated eval_set.
    #

    model.fit(
        X_train,
        y_train,

        eval_X=X_validation,
        eval_y=y_validation,

        eval_metric="l1",

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=
                    EARLY_STOPPING_ROUNDS,

                first_metric_only=True,

                verbose=False,
            ),

            lgb.log_evaluation(
                period=0
            ),
        ],
    )

    prediction = model.predict(
        X_validation,
        num_iteration=
            model.best_iteration_,
    )

    metrics = calculate_metrics(
        y_validation,
        prediction,
    )

    elapsed_minutes = (
        time.time()
        -
        start_time
    ) / 60.0

    if (
        model.best_iteration_
        is not None
        and
        model.best_iteration_
        > 0
    ):

        selected_tree_count = int(
            model.best_iteration_
        )

    else:

        selected_tree_count = (
            MAX_ESTIMATORS
        )

    tuning_records.append(
        {
            **candidate,

            "validation_mae":
                metrics[
                    "mae"
                ],

            "validation_rmse":
                metrics[
                    "rmse"
                ],

            "validation_bias":
                metrics[
                    "bias"
                ],

            "selected_tree_count":
                selected_tree_count,

            "training_minutes":
                elapsed_minutes,
        }
    )

    print(
        f"{candidate_name}: "
        f"MAE={metrics['mae']:.4f}, "
        f"RMSE={metrics['rmse']:.4f}, "
        f"trees={selected_tree_count}, "
        f"time={elapsed_minutes:.2f} min"
    )

    #
    # PRIMARY MODEL-SELECTION RULE:
    #
    # lowest 2025 validation MAE.
    #
    # RMSE is only the tie-breaker.
    #

    is_better = False

    if (
        metrics[
            "mae"
        ]
        <
        best_validation_mae
        -
        1e-10
    ):

        is_better = True

    elif (
        abs(
            metrics[
                "mae"
            ]
            -
            best_validation_mae
        )
        <=
        1e-10
        and
        metrics[
            "rmse"
        ]
        <
        best_validation_rmse
    ):

        is_better = True

    if is_better:

        best_validation_mae = (
            metrics[
                "mae"
            ]
        )

        best_validation_rmse = (
            metrics[
                "rmse"
            ]
        )

        best_candidate = (
            candidate.copy()
        )

        best_model = model

        best_validation_prediction = (
            prediction.copy()
        )

        best_iteration_count = (
            selected_tree_count
        )

    else:

        del model
        del prediction
        gc.collect()


# ============================================================
# 10. SAVE TUNING RESULTS
# ============================================================

tuning_df = pd.DataFrame(
    tuning_records
)

tuning_df[
    "selected"
] = (
    tuning_df[
        "candidate"
    ]
    ==
    best_candidate[
        "candidate"
    ]
)

tuning_df = (
    tuning_df
    .sort_values(
        [
            "validation_mae",
            "validation_rmse",
        ]
    )
    .reset_index(
        drop=True
    )
)

tuning_df.to_csv(
    TUNING_RESULTS_FILE,
    index=False,
    encoding="utf-8-sig",
)

print(
    "\n========================================"
)

print(
    "SELECTED LIGHTGBM SPECIFICATION"
)

print(
    "========================================"
)

print(
    f"Candidate: "
    f"{best_candidate['candidate']}"
)

print(
    f"Validation MAE: "
    f"{best_validation_mae:.4f}"
)

print(
    f"Validation RMSE: "
    f"{best_validation_rmse:.4f}"
)

print(
    f"Selected tree count: "
    f"{best_iteration_count}"
)


# ============================================================
# 11. SAVE BEST VALIDATION MODEL
# ============================================================

joblib.dump(
    {
        "preprocessor":
            preprocessor,

        "model":
            best_model,

        "selected_candidate":
            best_candidate,

        "selected_tree_count":
            best_iteration_count,

        "selection_metric":
            "2025 validation MAE",

        "model_features":
            MODEL_FEATURES,

        "target":
            TARGET_COLUMN,
    },

    VALIDATION_MODEL_FILE,

    compress=3,
)


# ============================================================
# 12. VALIDATION OUTPUT + METRICS
# ============================================================

validation_prediction_df = (
    build_prediction_df(
        source_df=
            validation_df,

        lightgbm_prediction=
            best_validation_prediction,

        ols_file=
            OLS_VALIDATION_FILE,

        xgb_file=
            XGB_VALIDATION_FILE,

        split_name=
            "VALIDATION",
    )
)

validation_prediction_df.to_parquet(
    VALIDATION_PREDICTION_FILE,
    index=False,
    engine="pyarrow",
    compression="snappy",
)

overall_records = (
    collect_overall_metrics(
        validation_prediction_df,
        "VALIDATION",
    )
)

node_records = (
    collect_grouped_metrics(
        validation_prediction_df,
        "VALIDATION",
        [
            "pnode_id",
            "pnode_name",
            "zone",
            "sample_group",
        ],
    )
)

horizon_records = (
    collect_grouped_metrics(
        validation_prediction_df,
        "VALIDATION",
        [
            "forecast_horizon_hour",
        ],
    )
)


# ============================================================
# 13. LOCK SPECIFICATION
# ============================================================

locked_params = (
    best_candidate.copy()
)

locked_tree_count = int(
    best_iteration_count
)

specification_rows = [
    {
        "item":
            "Model",

        "definition":
            "LightGBM gradient-boosted decision trees",
    },

    {
        "item":
            "Target",

        "definition":
            TARGET_COLUMN,
    },

    {
        "item":
            "Feature information set",

        "definition":
            "Same predictor information set as OLS V1 and XGBoost",
    },

    {
        "item":
            "Validation training",

        "definition":
            "2024",
    },

    {
        "item":
            "Hyperparameter selection",

        "definition":
            "2025 validation only",
    },

    {
        "item":
            "Primary tuning metric",

        "definition":
            "MAE",
    },

    {
        "item":
            "Early stopping",

        "definition":
            f"{EARLY_STOPPING_ROUNDS} rounds on 2025 validation",
    },

    {
        "item":
            "Selected candidate",

        "definition":
            locked_params[
                "candidate"
            ],
    },

    {
        "item":
            "Selected tree count",

        "definition":
            locked_tree_count,
    },

    {
        "item":
            "Final refit",

        "definition":
            "2024 + 2025",
    },

    {
        "item":
            "Final test",

        "definition":
            "2026 untouched test set",
    },

    {
        "item":
            "Test-set tuning",

        "definition":
            "Forbidden",
    },
]

for key, value in (
    locked_params.items()
):

    specification_rows.append(
        {
            "item":
                f"Selected parameter: {key}",

            "definition":
                value,
        }
    )

pd.DataFrame(
    specification_rows
).to_csv(
    SPECIFICATION_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 14. REFIT LOCKED MODEL ON 2024 + 2025
# ============================================================

print(
    "\nRefitting locked LightGBM "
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

final_model = make_lightgbm_model(
    params=
        locked_params,

    n_estimators=
        locked_tree_count,
)

refit_start = time.time()

final_model.fit(
    X_refit,
    y_refit,
)

refit_minutes = (
    time.time()
    -
    refit_start
) / 60.0

print(
    f"Final refit time: "
    f"{refit_minutes:.2f} min"
)

save_feature_importance(
    model=
        final_model,

    feature_names=
        feature_names,

    output_file=
        FEATURE_IMPORTANCE_FILE,
)

joblib.dump(
    {
        "preprocessor":
            preprocessor,

        "model":
            final_model,

        "selected_candidate":
            locked_params,

        "selected_tree_count":
            locked_tree_count,

        "selection_metric":
            "2025 validation MAE",

        "fit_period":
            "2024+2025",

        "test_period":
            "2026",

        "model_features":
            MODEL_FEATURES,

        "target":
            TARGET_COLUMN,
    },

    FINAL_MODEL_FILE,

    compress=3,
)

del X_refit
del y_refit
del X_train
del X_validation
del y_train
del y_validation
del train_df

gc.collect()


# ============================================================
# 15. LOAD 2026 FINAL TEST
# ============================================================

test_df = load_matrix(
    TEST_FILE,
    "TEST",
)

print(
    "\nTransforming 2026 final test..."
)

X_test = preprocessor.transform(
    test_df[
        MODEL_FEATURES
    ]
)

X_test = to_csr(
    X_test
)

test_prediction = final_model.predict(
    X_test
)

if not np.isfinite(
    test_prediction
).all():

    raise RuntimeError(
        "Non-finite LightGBM test predictions detected."
    )

del X_test

gc.collect()


# ============================================================
# 16. TEST OUTPUT + METRICS
# ============================================================

test_prediction_df = (
    build_prediction_df(
        source_df=
            test_df,

        lightgbm_prediction=
            test_prediction,

        ols_file=
            OLS_TEST_FILE,

        xgb_file=
            XGB_TEST_FILE,

        split_name=
            "TEST",
    )
)

test_prediction_df.to_parquet(
    TEST_PREDICTION_FILE,
    index=False,
    engine="pyarrow",
    compression="snappy",
)

overall_records.extend(
    collect_overall_metrics(
        test_prediction_df,
        "TEST",
    )
)

node_records.extend(
    collect_grouped_metrics(
        test_prediction_df,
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
    collect_grouped_metrics(
        test_prediction_df,
        "TEST",
        [
            "forecast_horizon_hour",
        ],
    )
)


# ============================================================
# 17. SAVE ACCURACY TABLES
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
# 18. LIGHTGBM VS BASELINES
# ============================================================

comparison_records = []

for split_name in [
    "VALIDATION",
    "TEST",
]:

    for evaluation_scope in [
        "ALL_HOURS",
        "COMPLETE_24H_BLOCKS",
    ]:

        temp = (
            overall_df[
                (
                    overall_df[
                        "split"
                    ]
                    ==
                    split_name
                )
                &
                (
                    overall_df[
                        "evaluation_scope"
                    ]
                    ==
                    evaluation_scope
                )
            ]
            .set_index(
                "model"
            )
        )

        lightgbm_mae = float(
            temp.loc[
                "LightGBM",
                "mae",
            ]
        )

        lightgbm_rmse = float(
            temp.loc[
                "LightGBM",
                "rmse",
            ]
        )

        lightgbm_bias = float(
            temp.loc[
                "LightGBM",
                "bias",
            ]
        )

        for baseline_name in [
            "XGBoost",
            "LinearRegression_OLS",
            "Seasonal24",
            "Seasonal168",
        ]:

            baseline_mae = float(
                temp.loc[
                    baseline_name,
                    "mae",
                ]
            )

            baseline_rmse = float(
                temp.loc[
                    baseline_name,
                    "rmse",
                ]
            )

            comparison_records.append(
                {
                    "split":
                        split_name,

                    "evaluation_scope":
                        evaluation_scope,

                    "baseline":
                        baseline_name,

                    "lightgbm_mae":
                        lightgbm_mae,

                    "baseline_mae":
                        baseline_mae,

                    "mae_improvement_absolute":
                        baseline_mae
                        -
                        lightgbm_mae,

                    "mae_improvement_percent":
                        (
                            (
                                baseline_mae
                                -
                                lightgbm_mae
                            )
                            /
                            baseline_mae
                            *
                            100
                        ),

                    "lightgbm_rmse":
                        lightgbm_rmse,

                    "baseline_rmse":
                        baseline_rmse,

                    "rmse_improvement_absolute":
                        baseline_rmse
                        -
                        lightgbm_rmse,

                    "rmse_improvement_percent":
                        (
                            (
                                baseline_rmse
                                -
                                lightgbm_rmse
                            )
                            /
                            baseline_rmse
                            *
                            100
                        ),

                    "lightgbm_bias":
                        lightgbm_bias,
                }
            )

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(
    COMPARISON_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 19. RUN MANIFEST
# ============================================================

run_manifest = pd.DataFrame(
    [
        {
            "step":
                "34A",

            "model":
                "LightGBM",

            "training_data":
                "2024",

            "validation_data":
                "2025",

            "selection_metric":
                "MAE",

            "selected_candidate":
                locked_params[
                    "candidate"
                ],

            "selected_tree_count":
                locked_tree_count,

            "final_refit_data":
                "2024+2025",

            "final_test_data":
                "2026",

            "test_set_tuning":
                False,

            "same_information_set_as_ols_xgboost":
                True,

            "raw_model_feature_count":
                len(
                    MODEL_FEATURES
                ),

            "transformed_feature_count":
                len(
                    feature_names
                ),

            "refit_minutes":
                refit_minutes,

            "lightgbm_version":
                lgb.__version__,

            "status":
                "PASS",
        }
    ]
)

run_manifest.to_csv(
    RUN_MANIFEST_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 20. FINAL PRINT
# ============================================================

print(
    "\n========================================"
)

print(
    "TUNING RESULTS"
)

print(
    "========================================"
)

print(
    tuning_df[
        [
            "candidate",
            "validation_mae",
            "validation_rmse",
            "selected_tree_count",
            "selected",
        ]
    ]
    .round(4)
    .to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "OVERALL ACCURACY"
)

print(
    "========================================"
)

print(
    overall_df
    .round(4)
    .to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "LIGHTGBM VS BASELINES"
)

print(
    "========================================"
)

print(
    comparison_df
    .round(4)
    .to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "STEP 34A — COMPLETE"
)

print(
    "========================================"
)

print(
    "\nSelected candidate:"
)

print(
    locked_params[
        "candidate"
    ]
)

print(
    "\nSelected trees:"
)

print(
    locked_tree_count
)

print(
    "\nValidation:"
)

print(
    "Train 2024 -> Tune/evaluate 2025"
)

print(
    "\nFinal test:"
)

print(
    "Refit 2024+2025 -> Evaluate 2026"
)

print(
    "\n2026 was not used for tuning."
)

print(
    "\nMain outputs:"
)

print(
    TUNING_RESULTS_FILE
)

print(
    OVERALL_METRICS_FILE
)

print(
    COMPARISON_FILE
)

print(
    FEATURE_IMPORTANCE_FILE
)

print(
    FINAL_MODEL_FILE
)
