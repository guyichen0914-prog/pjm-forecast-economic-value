from pathlib import Path
import itertools

import numpy as np
import pandas as pd


# ============================================================
# STEP 34C
# Forecast Model Comparison & Lock
# ============================================================
#
# Purpose:
#
# 1. Consolidate the final forecasting model family.
# 2. Compare models using completed forecast results.
# 3. Lock the model set BEFORE battery economic-value analysis.
# 4. Prevent further model tuning or model-family expansion.
#
# Research rule:
#
# - 2025 Validation = model-selection period.
# - 2026 Test = descriptive holdout evidence only.
# - 2026 MUST NOT be used to add, remove, or retune models.
#
# Locked primary forecast models:
#
#   Seasonal24
#   LinearRegression_OLS
#   RandomForest
#   XGBoost
#   LightGBM
#
# Supplemental benchmark:
#
#   Seasonal168
#
# PerfectForesight is added in Step 35 as the economic upper bound.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RF_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "random_forest"
)

RF_OVERALL_FILE = (
    RF_OUTPUT_ROOT
    / "random_forest_accuracy_overall.csv"
)

RF_NODE_FILE = (
    RF_OUTPUT_ROOT
    / "random_forest_accuracy_by_node.csv"
)

RF_HORIZON_FILE = (
    RF_OUTPUT_ROOT
    / "random_forest_accuracy_by_horizon.csv"
)

OLS_OVERALL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "linear_regression"
    / "linear_regression_accuracy_overall.csv"
)

XGB_OVERALL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "xgboost"
    / "xgboost_accuracy_overall.csv"
)

LGB_OVERALL_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "lightgbm"
    / "lightgbm_accuracy_overall.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "model_lock"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

OVERALL_COMPARISON_FILE = (
    OUTPUT_ROOT
    / "forecast_model_comparison_overall.csv"
)

VALIDATION_RANKING_FILE = (
    OUTPUT_ROOT
    / "forecast_model_validation_ranking.csv"
)

TEST_REPORT_FILE = (
    OUTPUT_ROOT
    / "forecast_model_test_report.csv"
)

NODE_SUMMARY_FILE = (
    OUTPUT_ROOT
    / "forecast_model_node_summary.csv"
)

HORIZON_SUMMARY_FILE = (
    OUTPUT_ROOT
    / "forecast_model_horizon_summary.csv"
)

PAIRWISE_NODE_FILE = (
    OUTPUT_ROOT
    / "forecast_model_pairwise_node_wins.csv"
)

PAIRWISE_HORIZON_FILE = (
    OUTPUT_ROOT
    / "forecast_model_pairwise_horizon_wins.csv"
)

MODEL_LOCK_FILE = (
    OUTPUT_ROOT
    / "forecast_model_lock.csv"
)

BATTERY_MODEL_SET_FILE = (
    OUTPUT_ROOT
    / "battery_dispatch_model_set.csv"
)

AUDIT_FILE = (
    OUTPUT_ROOT
    / "forecast_model_lock_audit.csv"
)

SUMMARY_FILE = (
    OUTPUT_ROOT
    / "forecast_model_lock_summary.txt"
)


# ============================================================
# 3. FORMAL MODEL SET
# ============================================================

PRIMARY_MODELS = [
    "Seasonal24",
    "LinearRegression_OLS",
    "RandomForest",
    "XGBoost",
    "LightGBM",
]

SUPPLEMENTAL_MODELS = [
    "Seasonal168",
]

EXPECTED_ALL_MODELS = (
    PRIMARY_MODELS
    +
    SUPPLEMENTAL_MODELS
)

BATTERY_PRIMARY_MODELS = [
    "Seasonal24",
    "LinearRegression_OLS",
    "RandomForest",
    "XGBoost",
    "LightGBM",
]

EXPECTED_SPLITS = [
    "VALIDATION",
    "TEST",
]

EXPECTED_SCOPES = [
    "ALL_HOURS",
    "COMPLETE_24H_BLOCKS",
]

EXPECTED_COMPLETE_BLOCK_ROWS = {
    "VALIDATION": 1_314_000,
    "TEST": 982_800,
}

EXPECTED_NODES = 150
EXPECTED_HORIZONS = 24

MODEL_ROLES = {
    "Seasonal24":
        "Primary naive persistence benchmark",

    "LinearRegression_OLS":
        "Primary linear benchmark with PNode fixed effects",

    "RandomForest":
        "Primary bagging nonlinear benchmark",

    "XGBoost":
        "Primary boosting model and validation-MAE champion",

    "LightGBM":
        "Primary boosting robustness model",

    "Seasonal168":
        "Supplemental weekly seasonal benchmark",
}


# ============================================================
# 4. HELPERS
# ============================================================

def require_file(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )


def validate_columns(
    df,
    required_columns,
    label,
):

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{label}: missing columns: {missing}"
        )


def add_ranks(df):

    out = df.copy()

    out[
        "mae_rank"
    ] = (
        out["mae"]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    out[
        "rmse_rank"
    ] = (
        out["rmse"]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    out[
        "abs_bias"
    ] = (
        out["bias"]
        .abs()
    )

    out[
        "abs_bias_rank"
    ] = (
        out["abs_bias"]
        .rank(
            method="min",
            ascending=True,
        )
        .astype(int)
    )

    return out


def pairwise_wins(
    df,
    split_name,
    group_column,
):

    split_df = df[
        df["split"]
        ==
        split_name
    ].copy()

    models = [
        model
        for model in EXPECTED_ALL_MODELS
        if model in split_df["model"].unique()
    ]

    records = []

    for model_a, model_b in itertools.combinations(
        models,
        2,
    ):

        a = (
            split_df[
                split_df["model"]
                ==
                model_a
            ][
                [
                    group_column,
                    "mae",
                    "rmse",
                ]
            ]
            .rename(
                columns={
                    "mae": "mae_a",
                    "rmse": "rmse_a",
                }
            )
        )

        b = (
            split_df[
                split_df["model"]
                ==
                model_b
            ][
                [
                    group_column,
                    "mae",
                    "rmse",
                ]
            ]
            .rename(
                columns={
                    "mae": "mae_b",
                    "rmse": "rmse_b",
                }
            )
        )

        merged = a.merge(
            b,
            on=group_column,
            how="inner",
            validate="one_to_one",
        )

        records.append(
            {
                "split": split_name,
                "model_a": model_a,
                "model_b": model_b,
                "groups_compared": len(merged),

                "model_a_mae_wins":
                    int(
                        (
                            merged["mae_a"]
                            <
                            merged["mae_b"]
                        )
                        .sum()
                    ),

                "model_b_mae_wins":
                    int(
                        (
                            merged["mae_b"]
                            <
                            merged["mae_a"]
                        )
                        .sum()
                    ),

                "mae_ties":
                    int(
                        np.isclose(
                            merged["mae_a"],
                            merged["mae_b"],
                            rtol=0.0,
                            atol=1e-12,
                        )
                        .sum()
                    ),

                "model_a_rmse_wins":
                    int(
                        (
                            merged["rmse_a"]
                            <
                            merged["rmse_b"]
                        )
                        .sum()
                    ),

                "model_b_rmse_wins":
                    int(
                        (
                            merged["rmse_b"]
                            <
                            merged["rmse_a"]
                        )
                        .sum()
                    ),

                "rmse_ties":
                    int(
                        np.isclose(
                            merged["rmse_a"],
                            merged["rmse_b"],
                            rtol=0.0,
                            atol=1e-12,
                        )
                        .sum()
                    ),
            }
        )

    return records


def consistency_check(
    master_df,
    comparison_file,
    model_names,
    label,
):

    records = []

    if not comparison_file.exists():

        records.append(
            {
                "audit":
                    f"{label}_consistency",

                "status":
                    "SKIPPED",

                "detail":
                    f"Optional file not found: {comparison_file.name}",
            }
        )

        return records

    other = pd.read_csv(
        comparison_file
    )

    validate_columns(
        other,
        [
            "split",
            "evaluation_scope",
            "model",
            "n",
            "mae",
            "rmse",
            "bias",
        ],
        label,
    )

    for model_name in model_names:

        left = (
            master_df[
                master_df["model"]
                ==
                model_name
            ][
                [
                    "split",
                    "evaluation_scope",
                    "n",
                    "mae",
                    "rmse",
                    "bias",
                ]
            ]
            .sort_values(
                [
                    "split",
                    "evaluation_scope",
                ]
            )
            .reset_index(drop=True)
        )

        right = (
            other[
                other["model"]
                ==
                model_name
            ][
                [
                    "split",
                    "evaluation_scope",
                    "n",
                    "mae",
                    "rmse",
                    "bias",
                ]
            ]
            .sort_values(
                [
                    "split",
                    "evaluation_scope",
                ]
            )
            .reset_index(drop=True)
        )

        if len(left) != len(right):

            records.append(
                {
                    "audit":
                        f"{label}_{model_name}",

                    "status":
                        "FAIL",

                    "detail":
                        "Row-count mismatch",
                }
            )

            continue

        # Row counts must match exactly.
        n_match = np.array_equal(
            left["n"].to_numpy(dtype=np.int64),
            right["n"].to_numpy(dtype=np.int64),
        )

        # Forecast metrics can differ at tiny floating-point precision
        # because later model-comparison steps may read/write values
        # through float32 / float64 representations.
        #
        # A tolerance of 1e-6 $/MWh is numerically negligible and is
        # strict enough to catch any economically meaningful mismatch.
        metric_match = np.allclose(
            left[
                [
                    "mae",
                    "rmse",
                    "bias",
                ]
            ].to_numpy(
                dtype=float
            ),

            right[
                [
                    "mae",
                    "rmse",
                    "bias",
                ]
            ].to_numpy(
                dtype=float
            ),

            rtol=0.0,
            atol=1e-6,
        )

        numeric_match = (
            n_match
            and
            metric_match
        )

        records.append(
            {
                "audit":
                    f"{label}_{model_name}",

                "status":
                    (
                        "PASS"
                        if numeric_match
                        else "FAIL"
                    ),

                "detail":
                    (
                        "Metrics match"
                        if numeric_match
                        else "Metric mismatch"
                    ),
            }
        )

    return records


# ============================================================
# 5. LOAD FINAL CONSOLIDATED TABLES
# ============================================================

for required_file in [
    RF_OVERALL_FILE,
    RF_NODE_FILE,
    RF_HORIZON_FILE,
]:
    require_file(
        required_file
    )

overall_df = pd.read_csv(
    RF_OVERALL_FILE
)

node_df = pd.read_csv(
    RF_NODE_FILE
)

horizon_df = pd.read_csv(
    RF_HORIZON_FILE
)


# ============================================================
# 6. BASIC VALIDATION
# ============================================================

validate_columns(
    overall_df,
    [
        "split",
        "evaluation_scope",
        "model",
        "n",
        "mae",
        "rmse",
        "bias",
    ],
    "Overall metrics",
)

validate_columns(
    node_df,
    [
        "split",
        "model",
        "pnode_id",
        "mae",
        "rmse",
        "bias",
    ],
    "Node metrics",
)

validate_columns(
    horizon_df,
    [
        "split",
        "model",
        "forecast_horizon_hour",
        "mae",
        "rmse",
        "bias",
    ],
    "Horizon metrics",
)

found_models = set(
    overall_df["model"].unique()
)

missing_models = (
    set(EXPECTED_ALL_MODELS)
    -
    found_models
)

if missing_models:

    raise ValueError(
        f"Missing expected models: "
        f"{sorted(missing_models)}"
    )


for split_name in EXPECTED_SPLITS:

    for scope_name in EXPECTED_SCOPES:

        subset = overall_df[
            (
                overall_df["split"]
                ==
                split_name
            )
            &
            (
                overall_df["evaluation_scope"]
                ==
                scope_name
            )
        ]

        model_count = (
            subset["model"]
            .nunique()
        )

        if model_count != len(
            EXPECTED_ALL_MODELS
        ):

            raise ValueError(
                f"{split_name} / {scope_name}: "
                f"expected {len(EXPECTED_ALL_MODELS)} models, "
                f"found {model_count}."
            )


for split_name, expected_n in (
    EXPECTED_COMPLETE_BLOCK_ROWS.items()
):

    subset = overall_df[
        (
            overall_df["split"]
            ==
            split_name
        )
        &
        (
            overall_df["evaluation_scope"]
            ==
            "COMPLETE_24H_BLOCKS"
        )
    ]

    if not (
        subset["n"]
        ==
        expected_n
    ).all():

        raise ValueError(
            f"{split_name}: unexpected complete-block row count."
        )


for split_name in EXPECTED_SPLITS:

    split_nodes = node_df[
        node_df["split"]
        ==
        split_name
    ]

    for model_name in EXPECTED_ALL_MODELS:

        count = (
            split_nodes[
                split_nodes["model"]
                ==
                model_name
            ]["pnode_id"]
            .nunique()
        )

        if count != EXPECTED_NODES:

            raise ValueError(
                f"{split_name} / {model_name}: "
                f"expected {EXPECTED_NODES} nodes, "
                f"found {count}."
            )

    split_horizons = horizon_df[
        horizon_df["split"]
        ==
        split_name
    ]

    for model_name in EXPECTED_ALL_MODELS:

        count = (
            split_horizons[
                split_horizons["model"]
                ==
                model_name
            ]["forecast_horizon_hour"]
            .nunique()
        )

        if count != EXPECTED_HORIZONS:

            raise ValueError(
                f"{split_name} / {model_name}: "
                f"expected {EXPECTED_HORIZONS} horizons, "
                f"found {count}."
            )


# ============================================================
# 7. CONSOLIDATED OVERALL COMPARISON
# ============================================================

overall_out = overall_df.copy()

overall_out[
    "abs_bias"
] = (
    overall_out["bias"]
    .abs()
)

overall_out[
    "model_role"
] = overall_out[
    "model"
].map(
    MODEL_ROLES
)

overall_out[
    "primary_model_family"
] = overall_out[
    "model"
].isin(
    PRIMARY_MODELS
)

overall_out.to_csv(
    OVERALL_COMPARISON_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 8. VALIDATION RANKING
# ============================================================

validation_ranking = overall_out[
    (
        overall_out["split"]
        ==
        "VALIDATION"
    )
    &
    (
        overall_out["evaluation_scope"]
        ==
        "COMPLETE_24H_BLOCKS"
    )
].copy()

validation_ranking = add_ranks(
    validation_ranking
)

validation_ranking[
    "selection_period"
] = True

validation_ranking[
    "test_used_for_selection"
] = False

validation_ranking = (
    validation_ranking
    .sort_values(
        [
            "mae",
            "rmse",
        ]
    )
    .reset_index(drop=True)
)

validation_ranking.to_csv(
    VALIDATION_RANKING_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 9. 2026 TEST REPORT
# ============================================================

test_report = overall_out[
    (
        overall_out["split"]
        ==
        "TEST"
    )
    &
    (
        overall_out["evaluation_scope"]
        ==
        "COMPLETE_24H_BLOCKS"
    )
].copy()

test_report = add_ranks(
    test_report
)

test_report[
    "selection_period"
] = False

test_report[
    "descriptive_holdout_only"
] = True

test_report = (
    test_report
    .sort_values(
        [
            "mae",
            "rmse",
        ]
    )
    .reset_index(drop=True)
)

test_report.to_csv(
    TEST_REPORT_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 10. NODE-LEVEL SUMMARY
# ============================================================

node_summary = (
    node_df
    .groupby(
        [
            "split",
            "model",
        ],
        as_index=False,
    )
    .agg(
        node_count=(
            "pnode_id",
            "nunique",
        ),

        median_node_mae=(
            "mae",
            "median",
        ),

        mean_node_mae=(
            "mae",
            "mean",
        ),

        median_node_rmse=(
            "rmse",
            "median",
        ),

        mean_node_rmse=(
            "rmse",
            "mean",
        ),

        median_node_bias=(
            "bias",
            "median",
        ),
    )
)

node_summary[
    "model_role"
] = node_summary[
    "model"
].map(
    MODEL_ROLES
)

node_summary.to_csv(
    NODE_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 11. HORIZON-LEVEL SUMMARY
# ============================================================

horizon_summary = (
    horizon_df
    .groupby(
        [
            "split",
            "model",
        ],
        as_index=False,
    )
    .agg(
        horizon_count=(
            "forecast_horizon_hour",
            "nunique",
        ),

        median_horizon_mae=(
            "mae",
            "median",
        ),

        mean_horizon_mae=(
            "mae",
            "mean",
        ),

        median_horizon_rmse=(
            "rmse",
            "median",
        ),

        mean_horizon_rmse=(
            "rmse",
            "mean",
        ),

        median_horizon_bias=(
            "bias",
            "median",
        ),
    )
)

horizon_summary[
    "model_role"
] = horizon_summary[
    "model"
].map(
    MODEL_ROLES
)

horizon_summary.to_csv(
    HORIZON_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 12. PAIRWISE NODE / HORIZON WINS
# ============================================================

node_pairwise_records = []
horizon_pairwise_records = []

for split_name in EXPECTED_SPLITS:

    node_pairwise_records.extend(
        pairwise_wins(
            node_df,
            split_name,
            "pnode_id",
        )
    )

    horizon_pairwise_records.extend(
        pairwise_wins(
            horizon_df,
            split_name,
            "forecast_horizon_hour",
        )
    )

pd.DataFrame(
    node_pairwise_records
).to_csv(
    PAIRWISE_NODE_FILE,
    index=False,
    encoding="utf-8-sig",
)

pd.DataFrame(
    horizon_pairwise_records
).to_csv(
    PAIRWISE_HORIZON_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 13. MODEL LOCK
# ============================================================

primary_validation = validation_ranking[
    validation_ranking["model"]
    .isin(
        PRIMARY_MODELS
    )
].copy()

validation_mae_champion = (
    primary_validation
    .sort_values(
        [
            "mae",
            "rmse",
        ]
    )
    .iloc[0]["model"]
)

lock_rows = []

for model_name in EXPECTED_ALL_MODELS:

    if model_name == "Seasonal24":

        lock_status = "LOCKED_PRIMARY"
        battery_inclusion = True
        lock_reason = (
            "Naive persistence benchmark retained for "
            "economic-value comparison."
        )

    elif model_name == "LinearRegression_OLS":

        lock_status = "LOCKED_PRIMARY"
        battery_inclusion = True
        lock_reason = (
            "Linear benchmark retained to test whether "
            "forecast accuracy rankings translate into economic value."
        )

    elif model_name == "RandomForest":

        lock_status = "LOCKED_PRIMARY"
        battery_inclusion = True
        lock_reason = (
            "Distinct bagging-tree model retained as nonlinear "
            "robustness benchmark."
        )

    elif model_name == "XGBoost":

        lock_status = "LOCKED_PRIMARY"
        battery_inclusion = True
        lock_reason = (
            "Selected as primary statistical model using "
            "2025 Validation MAE."
        )

    elif model_name == "LightGBM":

        lock_status = "LOCKED_PRIMARY"
        battery_inclusion = True
        lock_reason = (
            "Independent boosting implementation retained for "
            "economic-value robustness analysis."
        )

    else:

        lock_status = "LOCKED_SUPPLEMENTAL"
        battery_inclusion = False
        lock_reason = (
            "Weekly seasonal benchmark retained for statistical "
            "reference but excluded from primary battery dispatch."
        )

    validation_row = validation_ranking[
        validation_ranking["model"]
        ==
        model_name
    ].iloc[0]

    test_row = test_report[
        test_report["model"]
        ==
        model_name
    ].iloc[0]

    lock_rows.append(
        {
            "model":
                model_name,

            "model_role":
                MODEL_ROLES[
                    model_name
                ],

            "lock_status":
                lock_status,

            "battery_dispatch_primary":
                battery_inclusion,

            "validation_mae":
                validation_row["mae"],

            "validation_rmse":
                validation_row["rmse"],

            "validation_bias":
                validation_row["bias"],

            "validation_mae_rank":
                validation_row["mae_rank"],

            "test_mae_descriptive":
                test_row["mae"],

            "test_rmse_descriptive":
                test_row["rmse"],

            "test_bias_descriptive":
                test_row["bias"],

            "selection_basis":
                "2025 Validation + pre-specified methodological role",

            "test_used_for_selection":
                False,

            "lock_reason":
                lock_reason,
        }
    )

model_lock_df = pd.DataFrame(
    lock_rows
)

model_lock_df.to_csv(
    MODEL_LOCK_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 14. BATTERY-DISPATCH MODEL SET
# ============================================================

battery_model_set = (
    model_lock_df[
        model_lock_df[
            "battery_dispatch_primary"
        ]
    ][
        [
            "model",
            "model_role",
            "validation_mae",
            "validation_rmse",
            "validation_bias",
            "selection_basis",
        ]
    ]
    .copy()
)

battery_model_set[
    "dispatch_role"
] = (
    "Forecast-driven battery policy"
)

perfect_foresight_row = pd.DataFrame(
    [
        {
            "model":
                "PerfectForesight",

            "model_role":
                "Economic upper-bound benchmark",

            "validation_mae":
                np.nan,

            "validation_rmse":
                np.nan,

            "validation_bias":
                np.nan,

            "selection_basis":
                "Not a forecast model",

            "dispatch_role":
                "Perfect-information battery policy",
        }
    ]
)

battery_model_set = pd.concat(
    [
        battery_model_set,
        perfect_foresight_row,
    ],
    ignore_index=True,
)

battery_model_set.to_csv(
    BATTERY_MODEL_SET_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 15. CONSISTENCY AUDIT
# ============================================================

audit_records = [
    {
        "audit":
            "Expected model set",

        "status":
            "PASS",

        "detail":
            ", ".join(
                EXPECTED_ALL_MODELS
            ),
    },

    {
        "audit":
            "Validation complete-block rows",

        "status":
            "PASS",

        "detail":
            str(
                EXPECTED_COMPLETE_BLOCK_ROWS[
                    "VALIDATION"
                ]
            ),
    },

    {
        "audit":
            "Test complete-block rows",

        "status":
            "PASS",

        "detail":
            str(
                EXPECTED_COMPLETE_BLOCK_ROWS[
                    "TEST"
                ]
            ),
    },

    {
        "audit":
            "Node coverage",

        "status":
            "PASS",

        "detail":
            f"{EXPECTED_NODES} nodes per model and split",
    },

    {
        "audit":
            "Forecast horizon coverage",

        "status":
            "PASS",

        "detail":
            f"{EXPECTED_HORIZONS} horizons per model and split",
    },

    {
        "audit":
            "Primary statistical model selection",

        "status":
            "PASS",

        "detail":
            (
                f"{validation_mae_champion} selected by "
                f"2025 Validation MAE"
            ),
    },

    {
        "audit":
            "2026 test used for model selection",

        "status":
            "PASS",

        "detail":
            "No",
    },
]

audit_records.extend(
    consistency_check(
        master_df=
            overall_df,

        comparison_file=
            OLS_OVERALL_FILE,

        model_names=[
            "LinearRegression_OLS",
            "Seasonal24",
            "Seasonal168",
        ],

        label=
            "OLS",
    )
)

audit_records.extend(
    consistency_check(
        master_df=
            overall_df,

        comparison_file=
            XGB_OVERALL_FILE,

        model_names=[
            "XGBoost",
            "LinearRegression_OLS",
            "Seasonal24",
            "Seasonal168",
        ],

        label=
            "XGBoost",
    )
)

audit_records.extend(
    consistency_check(
        master_df=
            overall_df,

        comparison_file=
            LGB_OVERALL_FILE,

        model_names=[
            "LightGBM",
            "XGBoost",
            "LinearRegression_OLS",
            "Seasonal24",
            "Seasonal168",
        ],

        label=
            "LightGBM",
    )
)

audit_df = pd.DataFrame(
    audit_records
)

audit_df.to_csv(
    AUDIT_FILE,
    index=False,
    encoding="utf-8-sig",
)

failed_audits = audit_df[
    audit_df["status"]
    ==
    "FAIL"
]

if not failed_audits.empty:

    raise RuntimeError(
        "Step 34C audit failed. "
        "Inspect forecast_model_lock_audit.csv."
    )


# ============================================================
# 16. HUMAN-READABLE SUMMARY
# ============================================================

validation_display = validation_ranking[
    [
        "model",
        "mae",
        "rmse",
        "bias",
        "mae_rank",
        "rmse_rank",
    ]
].copy()

test_display = test_report[
    [
        "model",
        "mae",
        "rmse",
        "bias",
        "mae_rank",
        "rmse_rank",
    ]
].copy()

summary_text = f"""
STEP 34C — FORECAST MODEL COMPARISON & LOCK
===========================================

Research protocol
-----------------
Selection period: 2025 Validation
Final holdout report: 2026 Test
Battery evaluation scope: COMPLETE_24H_BLOCKS
2026 used for model selection: NO

Primary statistical model
-------------------------
{validation_mae_champion}

Selection rule:
Lowest 2025 Validation MAE among the primary model family.

Locked primary forecast models
------------------------------
Seasonal24
LinearRegression_OLS
RandomForest
XGBoost
LightGBM

Supplemental statistical benchmark
----------------------------------
Seasonal168

Step 35 economic upper bound
----------------------------
PerfectForesight

2025 Validation ranking
-----------------------
{validation_display.round(4).to_string(index=False)}

2026 Test report
----------------
{test_display.round(4).to_string(index=False)}

Interpretation
--------------
The forecasting stage is now frozen.

No additional model families, feature changes, or hyperparameter tuning
should be introduced based on 2026 results.

Step 35 should test whether statistical forecast rankings translate into
battery-arbitrage economic value under identical battery constraints and
realized RT settlement.
""".strip()

SUMMARY_FILE.write_text(
    summary_text,
    encoding="utf-8",
)


# ============================================================
# 17. FINAL PRINT
# ============================================================

print(
    "========================================"
)

print(
    "STEP 34C — FORECAST MODEL LOCK"
)

print(
    "========================================"
)

print(
    "\n2025 Validation ranking "
    "(COMPLETE_24H_BLOCKS):"
)

print(
    validation_display
    .round(4)
    .to_string(
        index=False
    )
)

print(
    "\n2026 Test report "
    "(descriptive holdout only):"
)

print(
    test_display
    .round(4)
    .to_string(
        index=False
    )
)

print(
    "\nPrimary statistical model:"
)

print(
    validation_mae_champion
)

print(
    "\nLocked battery-dispatch forecast set:"
)

for model_name in BATTERY_PRIMARY_MODELS:

    print(
        f"  - {model_name}"
    )

print(
    "  - PerfectForesight "
    "(economic upper bound)"
)

print(
    "\nNo further forecast-model tuning is allowed."
)

print(
    "\nMain outputs:"
)

print(
    MODEL_LOCK_FILE
)

print(
    BATTERY_MODEL_SET_FILE
)

print(
    VALIDATION_RANKING_FILE
)

print(
    TEST_REPORT_FILE
)

print(
    AUDIT_FILE
)

print(
    SUMMARY_FILE
)

print(
    "\n========================================"
)

print(
    "STEP 34C — COMPLETE"
)

print(
    "NEXT: STEP 35 — BATTERY DISPATCH"
)

print(
    "========================================"
)
