from __future__ import annotations

from pathlib import Path
import itertools
import math

import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr
except ImportError as exc:
    raise ImportError(
        "\nStep 36 requires scipy, pandas, numpy, and pyarrow.\n"
        "Install them in the PyCharm terminal with:\n\n"
        "python -m pip install scipy pandas numpy pyarrow\n"
    ) from exc


# ============================================================
# STEP 36
# Economic Regret & Value Capture Ratio (VCR)
# ============================================================
#
# Research purpose:
#
# Convert Step 35 realized battery-dispatch profits into formal
# economic-value metrics.
#
# Core definitions:
#
#   Economic Regret:
#
#       Regret_(n,d,m)
#       =
#       Profit_PerfectForesight_(n,d)
#       -
#       Profit_Model_(n,d,m)
#
#
#   Aggregate Value Capture Ratio:
#
#                  Sum Profit_Model
#       VCR_m = ------------------------
#                  Sum Profit_Perfect
#
#
# IMPORTANT:
#
# The PRIMARY VCR is a RATIO OF AGGREGATE PROFITS.
#
# We do NOT use the simple arithmetic mean of node-day VCRs,
# because daily Perfect-Foresight profit can be close to zero,
# making individual ratios unstable.
#
#
# Formal sample:
#
#   2026 TEST
#   COMPLETE_24H_BLOCKS
#   150 nodes
#   273 complete blocks
#
# Forecast-driven strategies:
#
#   Seasonal24
#   LinearRegression_OLS
#   RandomForest
#   XGBoost
#   LightGBM
#
# Economic upper bound:
#
#   PerfectForesight
#
#
# This step also formally tests:
#
#   Forecast accuracy ranking
#   versus
#   Economic-value ranking
#
# without changing or retuning any forecast model.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STEP35_DAILY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "economic_value"
    / "battery_dispatch_v1"
    / "test_2026"
    / "battery_dispatch_daily_test_2026.parquet"
)

FORECAST_TEST_REPORT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "model_lock"
    / "forecast_model_test_report.csv"
)

OUTPUT_DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "economic_value"
    / "economic_metrics_v1"
    / "test_2026"
)

OUTPUT_TABLE_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "economic_value"
    / "economic_metrics_v1"
)

OUTPUT_DATA_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_TABLE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

NODE_DAY_PARQUET = (
    OUTPUT_DATA_ROOT
    / "economic_value_node_day_test_2026.parquet"
)

OVERALL_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_overall.csv"
)

BY_NODE_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_by_node.csv"
)

BY_DAY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_by_day.csv"
)

NODE_WIN_SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_model_node_win_summary.csv"
)

DAY_WIN_SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_model_day_win_summary.csv"
)

PAIRWISE_NODE_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_pairwise_node_wins.csv"
)

PAIRWISE_DAY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_pairwise_day_wins.csv"
)

ACCURACY_VS_VALUE_FILE = (
    OUTPUT_TABLE_ROOT
    / "forecast_accuracy_vs_economic_value.csv"
)

RANK_ALIGNMENT_FILE = (
    OUTPUT_TABLE_ROOT
    / "forecast_accuracy_economic_rank_alignment.csv"
)

DOMINANCE_AUDIT_FILE = (
    OUTPUT_TABLE_ROOT
    / "perfect_foresight_dominance_audit.csv"
)

AUDIT_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_audit.csv"
)

SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_summary.txt"
)


# ============================================================
# 3. FORMAL MODEL SET
# ============================================================

FORECAST_MODELS = [
    "Seasonal24",
    "LinearRegression_OLS",
    "RandomForest",
    "XGBoost",
    "LightGBM",
]

PERFECT_MODEL = (
    "PerfectForesight"
)

ALL_MODELS = (
    FORECAST_MODELS
    +
    [
        PERFECT_MODEL
    ]
)

BASELINE_MODEL = (
    "Seasonal24"
)


# ============================================================
# 4. EXPECTED SAMPLE
# ============================================================

EXPECTED_NODES = 150

EXPECTED_BLOCKS = 273

EXPECTED_NODE_DAYS_PER_MODEL = (
    EXPECTED_NODES
    *
    EXPECTED_BLOCKS
)

EXPECTED_TOTAL_ROWS = (
    EXPECTED_NODE_DAYS_PER_MODEL
    *
    len(
        ALL_MODELS
    )
)

EXPECTED_FORECAST_NODE_DAY_ROWS = (
    EXPECTED_NODE_DAYS_PER_MODEL
    *
    len(
        FORECAST_MODELS
    )
)


# ============================================================
# 5. NUMERICAL TOLERANCES
# ============================================================

#
# Perfect Foresight is the exact upper-bound optimization using
# realized RT prices.
#
# Any material forecast-strategy profit above Perfect Foresight
# is therefore impossible under identical battery constraints.
#
# Tiny floating-point discrepancies within one cent are treated
# as numerical noise.
#

PF_DOMINANCE_TOLERANCE_USD = 0.01

IDENTITY_TOLERANCE_USD = 0.01

RATIO_TOLERANCE = 1e-10


# ============================================================
# 6. HELPERS
# ============================================================

def require_file(
    file_path: Path,
):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )


def validate_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    label: str,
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


def safe_pct_change(
    numerator,
    denominator,
):

    if (
        denominator is None
        or
        not np.isfinite(
            denominator
        )
        or
        abs(
            denominator
        )
        <
        1e-12
    ):

        return np.nan

    return (
        numerator
        /
        denominator
    )


def build_pairwise_win_table(
    grouped_df: pd.DataFrame,
    group_key: str,
):

    records = []

    for model_a, model_b in itertools.combinations(
        FORECAST_MODELS,
        2,
    ):

        a = (
            grouped_df[
                grouped_df[
                    "model"
                ]
                ==
                model_a
            ][
                [
                    group_key,
                    "total_realized_profit",
                ]
            ]
            .rename(
                columns={
                    "total_realized_profit":
                        "profit_a"
                }
            )
        )

        b = (
            grouped_df[
                grouped_df[
                    "model"
                ]
                ==
                model_b
            ][
                [
                    group_key,
                    "total_realized_profit",
                ]
            ]
            .rename(
                columns={
                    "total_realized_profit":
                        "profit_b"
                }
            )
        )

        merged = a.merge(
            b,
            on=group_key,
            how="inner",
            validate="one_to_one",
        )

        difference = (
            merged[
                "profit_a"
            ]
            -
            merged[
                "profit_b"
            ]
        )

        a_wins = int(
            (
                difference
                >
                IDENTITY_TOLERANCE_USD
            )
            .sum()
        )

        b_wins = int(
            (
                difference
                <
                -IDENTITY_TOLERANCE_USD
            )
            .sum()
        )

        ties = int(
            len(
                merged
            )
            -
            a_wins
            -
            b_wins
        )

        records.append(
            {
                "model_a":
                    model_a,

                "model_b":
                    model_b,

                "groups_compared":
                    len(
                        merged
                    ),

                "model_a_wins":
                    a_wins,

                "model_b_wins":
                    b_wins,

                "ties":
                    ties,

                "model_a_win_rate":
                    (
                        a_wins
                        /
                        len(
                            merged
                        )
                        if len(
                            merged
                        )
                        >
                        0
                        else np.nan
                    ),

                "mean_profit_difference_a_minus_b":
                    float(
                        difference.mean()
                    ),

                "median_profit_difference_a_minus_b":
                    float(
                        difference.median()
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# 7. LOAD + AUDIT STEP 35 DATA
# ============================================================

def load_step35_data():

    require_file(
        STEP35_DAILY_FILE
    )

    print(
        "Loading Step 35 daily battery-dispatch output..."
    )

    df = pd.read_parquet(
        STEP35_DAILY_FILE,
        engine="pyarrow",
    )

    required = [
        "pnode_id",
        "pnode_name",
        "zone",
        "sample_group",
        "selection_role",
        "forecast_block_id",
        "forecast_origin_utc",
        "block_start_utc",
        "block_end_utc",
        "model",
        "forecast_objective_profit",
        "realized_profit",
        "total_charge_grid_mwh",
        "total_discharge_grid_mwh",
        "equivalent_full_cycles",
        "terminal_soc_mwh",
    ]

    validate_columns(
        df,
        required,
        "Step 35 daily dispatch",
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
        "block_start_utc"
    ] = pd.to_datetime(
        df[
            "block_start_utc"
        ],
        utc=True,
        errors="raise",
    )

    df[
        "block_end_utc"
    ] = pd.to_datetime(
        df[
            "block_end_utc"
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

    # --------------------------------------------------------
    # Basic sample integrity
    # --------------------------------------------------------

    if (
        len(
            df
        )
        !=
        EXPECTED_TOTAL_ROWS
    ):

        raise ValueError(
            f"Expected {EXPECTED_TOTAL_ROWS:,} Step 35 rows, "
            f"found {len(df):,}."
        )

    found_models = (
        df[
            "model"
        ]
        .drop_duplicates()
        .tolist()
    )

    if set(
        found_models
    ) != set(
        ALL_MODELS
    ):

        raise ValueError(
            "Unexpected Step 35 model set.\n"
            f"Expected: {ALL_MODELS}\n"
            f"Found:    {found_models}"
        )

    if (
        df[
            "pnode_id"
        ]
        .nunique()
        !=
        EXPECTED_NODES
    ):

        raise ValueError(
            f"Expected {EXPECTED_NODES} nodes."
        )

    if (
        df[
            "forecast_block_id"
        ]
        .nunique()
        !=
        EXPECTED_BLOCKS
    ):

        raise ValueError(
            f"Expected {EXPECTED_BLOCKS} forecast blocks."
        )

    duplicates = int(
        df.duplicated(
            subset=[
                "pnode_id",
                "forecast_block_id",
                "model",
            ]
        )
        .sum()
    )

    if (
        duplicates
        !=
        0
    ):

        raise ValueError(
            f"Duplicate node-block-model rows: "
            f"{duplicates}"
        )

    group_sizes = (
        df.groupby(
            [
                "pnode_id",
                "forecast_block_id",
            ],
            observed=True,
        )
        .size()
    )

    if not (
        group_sizes
        ==
        len(
            ALL_MODELS
        )
    ).all():

        raise ValueError(
            "At least one node-block does not contain "
            "all six strategies."
        )

    if not np.isfinite(
        df[
            [
                "forecast_objective_profit",
                "realized_profit",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite profit values detected."
        )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Nodes: {df['pnode_id'].nunique():,}"
    )

    print(
        f"Complete blocks: "
        f"{df['forecast_block_id'].nunique():,}"
    )

    print(
        f"Strategies: "
        f"{df['model'].nunique():,}"
    )

    return df


# ============================================================
# 8. PERFECT-FORESIGHT MATCH + NODE-DAY REGRET
# ============================================================

def build_node_day_economic_metrics(
    df: pd.DataFrame,
):

    key_columns = [
        "pnode_id",
        "forecast_block_id",
    ]

    pf = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ][
            key_columns
            +
            [
                "realized_profit",
            ]
        ]
        .rename(
            columns={
                "realized_profit":
                    "perfect_foresight_profit"
            }
        )
        .copy()
    )

    if (
        len(
            pf
        )
        !=
        EXPECTED_NODE_DAYS_PER_MODEL
    ):

        raise ValueError(
            "Unexpected PerfectForesight row count."
        )

    forecast_df = (
        df[
            df[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ]
        .copy()
    )

    node_day = forecast_df.merge(
        pf,
        on=key_columns,
        how="left",
        validate="many_to_one",
    )

    if (
        len(
            node_day
        )
        !=
        EXPECTED_FORECAST_NODE_DAY_ROWS
    ):

        raise ValueError(
            "Unexpected forecast node-day row count."
        )

    if (
        node_day[
            "perfect_foresight_profit"
        ]
        .isna()
        .any()
    ):

        raise ValueError(
            "PerfectForesight match failure."
        )

    node_day[
        "economic_regret_raw"
    ] = (
        node_day[
            "perfect_foresight_profit"
        ]
        -
        node_day[
            "realized_profit"
        ]
    )

    # --------------------------------------------------------
    # Perfect-Foresight dominance audit.
    # --------------------------------------------------------

    material_violation = (
        node_day[
            "economic_regret_raw"
        ]
        <
        -PF_DOMINANCE_TOLERANCE_USD
    )

    if material_violation.any():

        worst = (
            node_day.loc[
                material_violation
            ]
            .sort_values(
                "economic_regret_raw"
            )
            .head(
                10
            )
        )

        worst_file = (
            OUTPUT_TABLE_ROOT
            / "perfect_foresight_dominance_violations.csv"
        )

        worst.to_csv(
            worst_file,
            index=False,
            encoding="utf-8-sig",
        )

        raise RuntimeError(
            "Perfect Foresight dominance failed. "
            "A forecast strategy exceeded the exact "
            "Perfect-Foresight optimum by more than "
            f"${PF_DOMINANCE_TOLERANCE_USD:.2f}.\n"
            f"Inspect:\n{worst_file}"
        )

    # Tiny negative values are solver / floating-point noise.
    node_day[
        "economic_regret"
    ] = np.where(
        node_day[
            "economic_regret_raw"
        ]
        <
        0.0,

        0.0,

        node_day[
            "economic_regret_raw"
        ],
    )

    node_day[
        "normalized_regret_node_day_diagnostic"
    ] = np.where(
        node_day[
            "perfect_foresight_profit"
        ]
        >
        0.0,

        node_day[
            "economic_regret"
        ]
        /
        node_day[
            "perfect_foresight_profit"
        ],

        np.nan,
    )

    node_day[
        "vcr_node_day_diagnostic"
    ] = np.where(
        node_day[
            "perfect_foresight_profit"
        ]
        >
        0.0,

        node_day[
            "realized_profit"
        ]
        /
        node_day[
            "perfect_foresight_profit"
        ],

        np.nan,
    )

    node_day[
        "forecast_objective_minus_realized"
    ] = (
        node_day[
            "forecast_objective_profit"
        ]
        -
        node_day[
            "realized_profit"
        ]
    )

    #
    # NOTE:
    #
    # Node-day VCR fields above are DIAGNOSTIC ONLY.
    #
    # The formal primary VCR is always constructed after
    # aggregation:
    #
    #   Sum(model profit) / Sum(PF profit)
    #

    node_day.to_parquet(
        NODE_DAY_PARQUET,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    return node_day


# ============================================================
# 9. PERFECT-FORESIGHT DOMINANCE REPORT
# ============================================================

def build_dominance_audit(
    node_day: pd.DataFrame,
):

    records = []

    for model_name in FORECAST_MODELS:

        subset = node_day[
            node_day[
                "model"
            ]
            ==
            model_name
        ]

        raw_regret = subset[
            "economic_regret_raw"
        ]

        records.append(
            {
                "model":
                    model_name,

                "node_days":
                    len(
                        subset
                    ),

                "material_pf_violations":
                    int(
                        (
                            raw_regret
                            <
                            -PF_DOMINANCE_TOLERANCE_USD
                        )
                        .sum()
                    ),

                "numerical_negative_regret_cases":
                    int(
                        (
                            (
                                raw_regret
                                <
                                0.0
                            )
                            &
                            (
                                raw_regret
                                >=
                                -PF_DOMINANCE_TOLERANCE_USD
                            )
                        )
                        .sum()
                    ),

                "minimum_raw_regret":
                    float(
                        raw_regret.min()
                    ),

                "maximum_model_profit_above_pf":
                    float(
                        max(
                            0.0,
                            -raw_regret.min(),
                        )
                    ),

                "dominance_status":
                    (
                        "PASS"
                        if (
                            raw_regret
                            <
                            -PF_DOMINANCE_TOLERANCE_USD
                        )
                        .sum()
                        ==
                        0
                        else
                        "FAIL"
                    ),
            }
        )

    out = pd.DataFrame(
        records
    )

    out.to_csv(
        DOMINANCE_AUDIT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return out


# ============================================================
# 10. OVERALL ECONOMIC VALUE
# ============================================================

def build_overall_economic_value(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_total = float(
        df.loc[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL,
            "realized_profit",
        ]
        .sum()
    )

    if (
        pf_total
        <=
        0.0
    ):

        raise RuntimeError(
            "Aggregate PerfectForesight profit must be positive."
        )

    baseline_total = float(
        df.loc[
            df[
                "model"
            ]
            ==
            BASELINE_MODEL,
            "realized_profit",
        ]
        .sum()
    )

    baseline_regret = (
        pf_total
        -
        baseline_total
    )

    records = []

    for model_name in ALL_MODELS:

        subset = df[
            df[
                "model"
            ]
            ==
            model_name
        ]

        total_profit = float(
            subset[
                "realized_profit"
            ]
            .sum()
        )

        total_objective = float(
            subset[
                "forecast_objective_profit"
            ]
            .sum()
        )

        if (
            model_name
            ==
            PERFECT_MODEL
        ):

            total_regret = 0.0

            aggregate_vcr = 1.0

            regret_share = 0.0

            regret_series = pd.Series(
                np.zeros(
                    len(
                        subset
                    )
                ),
                dtype=float,
            )

        else:

            regret_subset = node_day[
                node_day[
                    "model"
                ]
                ==
                model_name
            ]

            total_regret = float(
                regret_subset[
                    "economic_regret"
                ]
                .sum()
            )

            aggregate_vcr = (
                total_profit
                /
                pf_total
            )

            regret_share = (
                total_regret
                /
                pf_total
            )

            regret_series = (
                regret_subset[
                    "economic_regret"
                ]
            )

        profit_uplift = (
            total_profit
            -
            baseline_total
        )

        profit_uplift_pct = (
            profit_uplift
            /
            baseline_total
        )

        regret_reduction = (
            baseline_regret
            -
            total_regret
        )

        regret_reduction_pct = (
            regret_reduction
            /
            baseline_regret
        )

        records.append(
            {
                "model":
                    model_name,

                "strategy_type":
                    (
                        "Perfect-information upper bound"
                        if model_name
                        ==
                        PERFECT_MODEL
                        else
                        "Forecast-driven strategy"
                    ),

                "node_days":
                    len(
                        subset
                    ),

                "total_realized_profit":
                    total_profit,

                "mean_node_day_realized_profit":
                    float(
                        subset[
                            "realized_profit"
                        ]
                        .mean()
                    ),

                "median_node_day_realized_profit":
                    float(
                        subset[
                            "realized_profit"
                        ]
                        .median()
                    ),

                "negative_profit_node_days":
                    int(
                        (
                            subset[
                                "realized_profit"
                            ]
                            <
                            0.0
                        )
                        .sum()
                    ),

                "negative_profit_node_day_share":
                    float(
                        (
                            subset[
                                "realized_profit"
                            ]
                            <
                            0.0
                        )
                        .mean()
                    ),

                "total_forecast_objective_profit":
                    total_objective,

                "objective_minus_realized_profit":
                    (
                        total_objective
                        -
                        total_profit
                    ),

                "perfect_foresight_total_profit":
                    pf_total,

                "total_economic_regret":
                    total_regret,

                "mean_node_day_regret":
                    float(
                        regret_series.mean()
                    ),

                "median_node_day_regret":
                    float(
                        regret_series.median()
                    ),

                "p90_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.90
                        )
                    ),

                "p95_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.95
                        )
                    ),

                "p99_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.99
                        )
                    ),

                "aggregate_vcr":
                    aggregate_vcr,

                "normalized_economic_regret":
                    regret_share,

                "profit_uplift_vs_seasonal24":
                    profit_uplift,

                "profit_uplift_pct_vs_seasonal24":
                    profit_uplift_pct,

                "regret_reduction_vs_seasonal24":
                    regret_reduction,

                "regret_reduction_pct_vs_seasonal24":
                    regret_reduction_pct,
            }
        )

    overall = pd.DataFrame(
        records
    )

    overall[
        "economic_rank_all"
    ] = (
        overall[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    overall[
        "economic_rank_forecast_models"
    ] = np.nan

    forecast_mask = overall[
        "model"
    ].isin(
        FORECAST_MODELS
    )

    overall.loc[
        forecast_mask,
        "economic_rank_forecast_models",
    ] = (
        overall.loc[
            forecast_mask,
            "total_realized_profit",
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    overall[
        "economic_rank_forecast_models"
    ] = overall[
        "economic_rank_forecast_models"
    ].astype(
        "Int64"
    )

    overall = (
        overall
        .sort_values(
            "economic_rank_all"
        )
        .reset_index(
            drop=True
        )
    )

    overall.to_csv(
        OVERALL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return overall


# ============================================================
# 11. NODE-LEVEL ECONOMIC VALUE
# ============================================================

def build_node_level(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_node = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ]
        .groupby(
            [
                "pnode_id",
                "pnode_name",
                "zone",
                "sample_group",
                "selection_role",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            perfect_foresight_total_profit=(
                "realized_profit",
                "sum",
            ),
        )
    )

    model_node = (
        node_day
        .groupby(
            [
                "pnode_id",
                "pnode_name",
                "zone",
                "sample_group",
                "selection_role",
                "model",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            node_days=(
                "realized_profit",
                "size",
            ),

            total_realized_profit=(
                "realized_profit",
                "sum",
            ),

            mean_node_day_realized_profit=(
                "realized_profit",
                "mean",
            ),

            median_node_day_realized_profit=(
                "realized_profit",
                "median",
            ),

            total_economic_regret=(
                "economic_regret",
                "sum",
            ),

            mean_node_day_regret=(
                "economic_regret",
                "mean",
            ),

            median_node_day_regret=(
                "economic_regret",
                "median",
            ),

            p95_node_day_regret=(
                "economic_regret",
                lambda x:
                    x.quantile(
                        0.95
                    ),
            ),

            negative_profit_node_days=(
                "realized_profit",
                lambda x:
                    int(
                        (
                            x
                            <
                            0.0
                        )
                        .sum()
                    ),
            ),
        )
    )

    model_node = model_node.merge(
        pf_node,
        on=[
            "pnode_id",
            "pnode_name",
            "zone",
            "sample_group",
            "selection_role",
        ],
        how="left",
        validate="many_to_one",
    )

    model_node[
        "aggregate_vcr"
    ] = (
        model_node[
            "total_realized_profit"
        ]
        /from __future__ import annotations

from pathlib import Path
import itertools
import math

import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr
except ImportError as exc:
    raise ImportError(
        "\nStep 36 requires scipy, pandas, numpy, and pyarrow.\n"
        "Install them in the PyCharm terminal with:\n\n"
        "python -m pip install scipy pandas numpy pyarrow\n"
    ) from exc


# ============================================================
# STEP 36
# Economic Regret & Value Capture Ratio (VCR)
# ============================================================
#
# Research purpose:
#
# Convert Step 35 realized battery-dispatch profits into formal
# economic-value metrics.
#
# Core definitions:
#
#   Economic Regret:
#
#       Regret_(n,d,m)
#       =
#       Profit_PerfectForesight_(n,d)
#       -
#       Profit_Model_(n,d,m)
#
#
#   Aggregate Value Capture Ratio:
#
#                  Sum Profit_Model
#       VCR_m = ------------------------
#                  Sum Profit_Perfect
#
#
# IMPORTANT:
#
# The PRIMARY VCR is a RATIO OF AGGREGATE PROFITS.
#
# We do NOT use the simple arithmetic mean of node-day VCRs,
# because daily Perfect-Foresight profit can be close to zero,
# making individual ratios unstable.
#
#
# Formal sample:
#
#   2026 TEST
#   COMPLETE_24H_BLOCKS
#   150 nodes
#   273 complete blocks
#
# Forecast-driven strategies:
#
#   Seasonal24
#   LinearRegression_OLS
#   RandomForest
#   XGBoost
#   LightGBM
#
# Economic upper bound:
#
#   PerfectForesight
#
#
# This step also formally tests:
#
#   Forecast accuracy ranking
#   versus
#   Economic-value ranking
#
# without changing or retuning any forecast model.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STEP35_DAILY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "economic_value"
    / "battery_dispatch_v1"
    / "test_2026"
    / "battery_dispatch_daily_test_2026.parquet"
)

FORECAST_TEST_REPORT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "model_lock"
    / "forecast_model_test_report.csv"
)

OUTPUT_DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "economic_value"
    / "economic_metrics_v1"
    / "test_2026"
)

OUTPUT_TABLE_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "economic_value"
    / "economic_metrics_v1"
)

OUTPUT_DATA_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_TABLE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. OUTPUT FILES
# ============================================================

NODE_DAY_PARQUET = (
    OUTPUT_DATA_ROOT
    / "economic_value_node_day_test_2026.parquet"
)

OVERALL_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_overall.csv"
)

BY_NODE_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_by_node.csv"
)

BY_DAY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_by_day.csv"
)

NODE_WIN_SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_model_node_win_summary.csv"
)

DAY_WIN_SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_model_day_win_summary.csv"
)

PAIRWISE_NODE_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_pairwise_node_wins.csv"
)

PAIRWISE_DAY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_pairwise_day_wins.csv"
)

ACCURACY_VS_VALUE_FILE = (
    OUTPUT_TABLE_ROOT
    / "forecast_accuracy_vs_economic_value.csv"
)

RANK_ALIGNMENT_FILE = (
    OUTPUT_TABLE_ROOT
    / "forecast_accuracy_economic_rank_alignment.csv"
)

DOMINANCE_AUDIT_FILE = (
    OUTPUT_TABLE_ROOT
    / "perfect_foresight_dominance_audit.csv"
)

AUDIT_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_audit.csv"
)

SUMMARY_FILE = (
    OUTPUT_TABLE_ROOT
    / "economic_value_summary.txt"
)


# ============================================================
# 3. FORMAL MODEL SET
# ============================================================

FORECAST_MODELS = [
    "Seasonal24",
    "LinearRegression_OLS",
    "RandomForest",
    "XGBoost",
    "LightGBM",
]

PERFECT_MODEL = (
    "PerfectForesight"
)

ALL_MODELS = (
    FORECAST_MODELS
    +
    [
        PERFECT_MODEL
    ]
)

BASELINE_MODEL = (
    "Seasonal24"
)


# ============================================================
# 4. EXPECTED SAMPLE
# ============================================================

EXPECTED_NODES = 150

EXPECTED_BLOCKS = 273

EXPECTED_NODE_DAYS_PER_MODEL = (
    EXPECTED_NODES
    *
    EXPECTED_BLOCKS
)

EXPECTED_TOTAL_ROWS = (
    EXPECTED_NODE_DAYS_PER_MODEL
    *
    len(
        ALL_MODELS
    )
)

EXPECTED_FORECAST_NODE_DAY_ROWS = (
    EXPECTED_NODE_DAYS_PER_MODEL
    *
    len(
        FORECAST_MODELS
    )
)


# ============================================================
# 5. NUMERICAL TOLERANCES
# ============================================================

#
# Perfect Foresight is the exact upper-bound optimization using
# realized RT prices.
#
# Any material forecast-strategy profit above Perfect Foresight
# is therefore impossible under identical battery constraints.
#
# Tiny floating-point discrepancies within one cent are treated
# as numerical noise.
#

PF_DOMINANCE_TOLERANCE_USD = 0.01

IDENTITY_TOLERANCE_USD = 0.01

RATIO_TOLERANCE = 1e-10


# ============================================================
# 6. HELPERS
# ============================================================

def require_file(
    file_path: Path,
):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found:\n{file_path}"
        )


def validate_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    label: str,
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


def safe_pct_change(
    numerator,
    denominator,
):

    if (
        denominator is None
        or
        not np.isfinite(
            denominator
        )
        or
        abs(
            denominator
        )
        <
        1e-12
    ):

        return np.nan

    return (
        numerator
        /
        denominator
    )


def build_pairwise_win_table(
    grouped_df: pd.DataFrame,
    group_key: str,
):

    records = []

    for model_a, model_b in itertools.combinations(
        FORECAST_MODELS,
        2,
    ):

        a = (
            grouped_df[
                grouped_df[
                    "model"
                ]
                ==
                model_a
            ][
                [
                    group_key,
                    "total_realized_profit",
                ]
            ]
            .rename(
                columns={
                    "total_realized_profit":
                        "profit_a"
                }
            )
        )

        b = (
            grouped_df[
                grouped_df[
                    "model"
                ]
                ==
                model_b
            ][
                [
                    group_key,
                    "total_realized_profit",
                ]
            ]
            .rename(
                columns={
                    "total_realized_profit":
                        "profit_b"
                }
            )
        )

        merged = a.merge(
            b,
            on=group_key,
            how="inner",
            validate="one_to_one",
        )

        difference = (
            merged[
                "profit_a"
            ]
            -
            merged[
                "profit_b"
            ]
        )

        a_wins = int(
            (
                difference
                >
                IDENTITY_TOLERANCE_USD
            )
            .sum()
        )

        b_wins = int(
            (
                difference
                <
                -IDENTITY_TOLERANCE_USD
            )
            .sum()
        )

        ties = int(
            len(
                merged
            )
            -
            a_wins
            -
            b_wins
        )

        records.append(
            {
                "model_a":
                    model_a,

                "model_b":
                    model_b,

                "groups_compared":
                    len(
                        merged
                    ),

                "model_a_wins":
                    a_wins,

                "model_b_wins":
                    b_wins,

                "ties":
                    ties,

                "model_a_win_rate":
                    (
                        a_wins
                        /
                        len(
                            merged
                        )
                        if len(
                            merged
                        )
                        >
                        0
                        else np.nan
                    ),

                "mean_profit_difference_a_minus_b":
                    float(
                        difference.mean()
                    ),

                "median_profit_difference_a_minus_b":
                    float(
                        difference.median()
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# 7. LOAD + AUDIT STEP 35 DATA
# ============================================================

def load_step35_data():

    require_file(
        STEP35_DAILY_FILE
    )

    print(
        "Loading Step 35 daily battery-dispatch output..."
    )

    df = pd.read_parquet(
        STEP35_DAILY_FILE,
        engine="pyarrow",
    )

    required = [
        "pnode_id",
        "pnode_name",
        "zone",
        "sample_group",
        "selection_role",
        "forecast_block_id",
        "forecast_origin_utc",
        "block_start_utc",
        "block_end_utc",
        "model",
        "forecast_objective_profit",
        "realized_profit",
        "total_charge_grid_mwh",
        "total_discharge_grid_mwh",
        "equivalent_full_cycles",
        "terminal_soc_mwh",
    ]

    validate_columns(
        df,
        required,
        "Step 35 daily dispatch",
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
        "block_start_utc"
    ] = pd.to_datetime(
        df[
            "block_start_utc"
        ],
        utc=True,
        errors="raise",
    )

    df[
        "block_end_utc"
    ] = pd.to_datetime(
        df[
            "block_end_utc"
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

    # --------------------------------------------------------
    # Basic sample integrity
    # --------------------------------------------------------

    if (
        len(
            df
        )
        !=
        EXPECTED_TOTAL_ROWS
    ):

        raise ValueError(
            f"Expected {EXPECTED_TOTAL_ROWS:,} Step 35 rows, "
            f"found {len(df):,}."
        )

    found_models = (
        df[
            "model"
        ]
        .drop_duplicates()
        .tolist()
    )

    if set(
        found_models
    ) != set(
        ALL_MODELS
    ):

        raise ValueError(
            "Unexpected Step 35 model set.\n"
            f"Expected: {ALL_MODELS}\n"
            f"Found:    {found_models}"
        )

    if (
        df[
            "pnode_id"
        ]
        .nunique()
        !=
        EXPECTED_NODES
    ):

        raise ValueError(
            f"Expected {EXPECTED_NODES} nodes."
        )

    if (
        df[
            "forecast_block_id"
        ]
        .nunique()
        !=
        EXPECTED_BLOCKS
    ):

        raise ValueError(
            f"Expected {EXPECTED_BLOCKS} forecast blocks."
        )

    duplicates = int(
        df.duplicated(
            subset=[
                "pnode_id",
                "forecast_block_id",
                "model",
            ]
        )
        .sum()
    )

    if (
        duplicates
        !=
        0
    ):

        raise ValueError(
            f"Duplicate node-block-model rows: "
            f"{duplicates}"
        )

    group_sizes = (
        df.groupby(
            [
                "pnode_id",
                "forecast_block_id",
            ],
            observed=True,
        )
        .size()
    )

    if not (
        group_sizes
        ==
        len(
            ALL_MODELS
        )
    ).all():

        raise ValueError(
            "At least one node-block does not contain "
            "all six strategies."
        )

    if not np.isfinite(
        df[
            [
                "forecast_objective_profit",
                "realized_profit",
            ]
        ]
        .to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite profit values detected."
        )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Nodes: {df['pnode_id'].nunique():,}"
    )

    print(
        f"Complete blocks: "
        f"{df['forecast_block_id'].nunique():,}"
    )

    print(
        f"Strategies: "
        f"{df['model'].nunique():,}"
    )

    return df


# ============================================================
# 8. PERFECT-FORESIGHT MATCH + NODE-DAY REGRET
# ============================================================

def build_node_day_economic_metrics(
    df: pd.DataFrame,
):

    key_columns = [
        "pnode_id",
        "forecast_block_id",
    ]

    pf = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ][
            key_columns
            +
            [
                "realized_profit",
            ]
        ]
        .rename(
            columns={
                "realized_profit":
                    "perfect_foresight_profit"
            }
        )
        .copy()
    )

    if (
        len(
            pf
        )
        !=
        EXPECTED_NODE_DAYS_PER_MODEL
    ):

        raise ValueError(
            "Unexpected PerfectForesight row count."
        )

    forecast_df = (
        df[
            df[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ]
        .copy()
    )

    node_day = forecast_df.merge(
        pf,
        on=key_columns,
        how="left",
        validate="many_to_one",
    )

    if (
        len(
            node_day
        )
        !=
        EXPECTED_FORECAST_NODE_DAY_ROWS
    ):

        raise ValueError(
            "Unexpected forecast node-day row count."
        )

    if (
        node_day[
            "perfect_foresight_profit"
        ]
        .isna()
        .any()
    ):

        raise ValueError(
            "PerfectForesight match failure."
        )

    node_day[
        "economic_regret_raw"
    ] = (
        node_day[
            "perfect_foresight_profit"
        ]
        -
        node_day[
            "realized_profit"
        ]
    )

    # --------------------------------------------------------
    # Perfect-Foresight dominance audit.
    # --------------------------------------------------------

    material_violation = (
        node_day[
            "economic_regret_raw"
        ]
        <
        -PF_DOMINANCE_TOLERANCE_USD
    )

    if material_violation.any():

        worst = (
            node_day.loc[
                material_violation
            ]
            .sort_values(
                "economic_regret_raw"
            )
            .head(
                10
            )
        )

        worst_file = (
            OUTPUT_TABLE_ROOT
            / "perfect_foresight_dominance_violations.csv"
        )

        worst.to_csv(
            worst_file,
            index=False,
            encoding="utf-8-sig",
        )

        raise RuntimeError(
            "Perfect Foresight dominance failed. "
            "A forecast strategy exceeded the exact "
            "Perfect-Foresight optimum by more than "
            f"${PF_DOMINANCE_TOLERANCE_USD:.2f}.\n"
            f"Inspect:\n{worst_file}"
        )

    # Tiny negative values are solver / floating-point noise.
    node_day[
        "economic_regret"
    ] = np.where(
        node_day[
            "economic_regret_raw"
        ]
        <
        0.0,

        0.0,

        node_day[
            "economic_regret_raw"
        ],
    )

    node_day[
        "normalized_regret_node_day_diagnostic"
    ] = np.where(
        node_day[
            "perfect_foresight_profit"
        ]
        >
        0.0,

        node_day[
            "economic_regret"
        ]
        /
        node_day[
            "perfect_foresight_profit"
        ],

        np.nan,
    )

    node_day[
        "vcr_node_day_diagnostic"
    ] = np.where(
        node_day[
            "perfect_foresight_profit"
        ]
        >
        0.0,

        node_day[
            "realized_profit"
        ]
        /
        node_day[
            "perfect_foresight_profit"
        ],

        np.nan,
    )

    node_day[
        "forecast_objective_minus_realized"
    ] = (
        node_day[
            "forecast_objective_profit"
        ]
        -
        node_day[
            "realized_profit"
        ]
    )

    #
    # NOTE:
    #
    # Node-day VCR fields above are DIAGNOSTIC ONLY.
    #
    # The formal primary VCR is always constructed after
    # aggregation:
    #
    #   Sum(model profit) / Sum(PF profit)
    #

    node_day.to_parquet(
        NODE_DAY_PARQUET,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    return node_day


# ============================================================
# 9. PERFECT-FORESIGHT DOMINANCE REPORT
# ============================================================

def build_dominance_audit(
    node_day: pd.DataFrame,
):

    records = []

    for model_name in FORECAST_MODELS:

        subset = node_day[
            node_day[
                "model"
            ]
            ==
            model_name
        ]

        raw_regret = subset[
            "economic_regret_raw"
        ]

        records.append(
            {
                "model":
                    model_name,

                "node_days":
                    len(
                        subset
                    ),

                "material_pf_violations":
                    int(
                        (
                            raw_regret
                            <
                            -PF_DOMINANCE_TOLERANCE_USD
                        )
                        .sum()
                    ),

                "numerical_negative_regret_cases":
                    int(
                        (
                            (
                                raw_regret
                                <
                                0.0
                            )
                            &
                            (
                                raw_regret
                                >=
                                -PF_DOMINANCE_TOLERANCE_USD
                            )
                        )
                        .sum()
                    ),

                "minimum_raw_regret":
                    float(
                        raw_regret.min()
                    ),

                "maximum_model_profit_above_pf":
                    float(
                        max(
                            0.0,
                            -raw_regret.min(),
                        )
                    ),

                "dominance_status":
                    (
                        "PASS"
                        if (
                            raw_regret
                            <
                            -PF_DOMINANCE_TOLERANCE_USD
                        )
                        .sum()
                        ==
                        0
                        else
                        "FAIL"
                    ),
            }
        )

    out = pd.DataFrame(
        records
    )

    out.to_csv(
        DOMINANCE_AUDIT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return out


# ============================================================
# 10. OVERALL ECONOMIC VALUE
# ============================================================

def build_overall_economic_value(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_total = float(
        df.loc[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL,
            "realized_profit",
        ]
        .sum()
    )

    if (
        pf_total
        <=
        0.0
    ):

        raise RuntimeError(
            "Aggregate PerfectForesight profit must be positive."
        )

    baseline_total = float(
        df.loc[
            df[
                "model"
            ]
            ==
            BASELINE_MODEL,
            "realized_profit",
        ]
        .sum()
    )

    baseline_regret = (
        pf_total
        -
        baseline_total
    )

    records = []

    for model_name in ALL_MODELS:

        subset = df[
            df[
                "model"
            ]
            ==
            model_name
        ]

        total_profit = float(
            subset[
                "realized_profit"
            ]
            .sum()
        )

        total_objective = float(
            subset[
                "forecast_objective_profit"
            ]
            .sum()
        )

        if (
            model_name
            ==
            PERFECT_MODEL
        ):

            total_regret = 0.0

            aggregate_vcr = 1.0

            regret_share = 0.0

            regret_series = pd.Series(
                np.zeros(
                    len(
                        subset
                    )
                ),
                dtype=float,
            )

        else:

            regret_subset = node_day[
                node_day[
                    "model"
                ]
                ==
                model_name
            ]

            total_regret = float(
                regret_subset[
                    "economic_regret"
                ]
                .sum()
            )

            aggregate_vcr = (
                total_profit
                /
                pf_total
            )

            regret_share = (
                total_regret
                /
                pf_total
            )

            regret_series = (
                regret_subset[
                    "economic_regret"
                ]
            )

        profit_uplift = (
            total_profit
            -
            baseline_total
        )

        profit_uplift_pct = (
            profit_uplift
            /
            baseline_total
        )

        regret_reduction = (
            baseline_regret
            -
            total_regret
        )

        regret_reduction_pct = (
            regret_reduction
            /
            baseline_regret
        )

        records.append(
            {
                "model":
                    model_name,

                "strategy_type":
                    (
                        "Perfect-information upper bound"
                        if model_name
                        ==
                        PERFECT_MODEL
                        else
                        "Forecast-driven strategy"
                    ),

                "node_days":
                    len(
                        subset
                    ),

                "total_realized_profit":
                    total_profit,

                "mean_node_day_realized_profit":
                    float(
                        subset[
                            "realized_profit"
                        ]
                        .mean()
                    ),

                "median_node_day_realized_profit":
                    float(
                        subset[
                            "realized_profit"
                        ]
                        .median()
                    ),

                "negative_profit_node_days":
                    int(
                        (
                            subset[
                                "realized_profit"
                            ]
                            <
                            0.0
                        )
                        .sum()
                    ),

                "negative_profit_node_day_share":
                    float(
                        (
                            subset[
                                "realized_profit"
                            ]
                            <
                            0.0
                        )
                        .mean()
                    ),

                "total_forecast_objective_profit":
                    total_objective,

                "objective_minus_realized_profit":
                    (
                        total_objective
                        -
                        total_profit
                    ),

                "perfect_foresight_total_profit":
                    pf_total,

                "total_economic_regret":
                    total_regret,

                "mean_node_day_regret":
                    float(
                        regret_series.mean()
                    ),

                "median_node_day_regret":
                    float(
                        regret_series.median()
                    ),

                "p90_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.90
                        )
                    ),

                "p95_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.95
                        )
                    ),

                "p99_node_day_regret":
                    float(
                        regret_series.quantile(
                            0.99
                        )
                    ),

                "aggregate_vcr":
                    aggregate_vcr,

                "normalized_economic_regret":
                    regret_share,

                "profit_uplift_vs_seasonal24":
                    profit_uplift,

                "profit_uplift_pct_vs_seasonal24":
                    profit_uplift_pct,

                "regret_reduction_vs_seasonal24":
                    regret_reduction,

                "regret_reduction_pct_vs_seasonal24":
                    regret_reduction_pct,
            }
        )

    overall = pd.DataFrame(
        records
    )

    overall[
        "economic_rank_all"
    ] = (
        overall[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    overall[
        "economic_rank_forecast_models"
    ] = np.nan

    forecast_mask = overall[
        "model"
    ].isin(
        FORECAST_MODELS
    )

    overall.loc[
        forecast_mask,
        "economic_rank_forecast_models",
    ] = (
        overall.loc[
            forecast_mask,
            "total_realized_profit",
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    overall[
        "economic_rank_forecast_models"
    ] = overall[
        "economic_rank_forecast_models"
    ].astype(
        "Int64"
    )

    overall = (
        overall
        .sort_values(
            "economic_rank_all"
        )
        .reset_index(
            drop=True
        )
    )

    overall.to_csv(
        OVERALL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return overall


# ============================================================
# 11. NODE-LEVEL ECONOMIC VALUE
# ============================================================

def build_node_level(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_node = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ]
        .groupby(
            [
                "pnode_id",
                "pnode_name",
                "zone",
                "sample_group",
                "selection_role",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            perfect_foresight_total_profit=(
                "realized_profit",
                "sum",
            ),
        )
    )

    model_node = (
        node_day
        .groupby(
            [
                "pnode_id",
                "pnode_name",
                "zone",
                "sample_group",
                "selection_role",
                "model",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            node_days=(
                "realized_profit",
                "size",
            ),

            total_realized_profit=(
                "realized_profit",
                "sum",
            ),

            mean_node_day_realized_profit=(
                "realized_profit",
                "mean",
            ),

            median_node_day_realized_profit=(
                "realized_profit",
                "median",
            ),

            total_economic_regret=(
                "economic_regret",
                "sum",
            ),

            mean_node_day_regret=(
                "economic_regret",
                "mean",
            ),

            median_node_day_regret=(
                "economic_regret",
                "median",
            ),

            p95_node_day_regret=(
                "economic_regret",
                lambda x:
                    x.quantile(
                        0.95
                    ),
            ),

            negative_profit_node_days=(
                "realized_profit",
                lambda x:
                    int(
                        (
                            x
                            <
                            0.0
                        )
                        .sum()
                    ),
            ),
        )
    )

    model_node = model_node.merge(
        pf_node,
        on=[
            "pnode_id",
            "pnode_name",
            "zone",
            "sample_group",
            "selection_role",
        ],
        how="left",
        validate="many_to_one",
    )

    model_node[
        "aggregate_vcr"
    ] = (
        model_node[
            "total_realized_profit"
        ]
        /
        model_node[
            "perfect_foresight_total_profit"
        ]
    )

    model_node[
        "normalized_economic_regret"
    ] = (
        model_node[
            "total_economic_regret"
        ]
        /
        model_node[
            "perfect_foresight_total_profit"
        ]
    )

    model_node[
        "negative_profit_node_day_share"
    ] = (
        model_node[
            "negative_profit_node_days"
        ]
        /
        model_node[
            "node_days"
        ]
    )

    model_node[
        "economic_rank_within_node"
    ] = (
        model_node
        .groupby(
            "pnode_id",
            observed=True,
        )[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    model_node = (
        model_node
        .sort_values(
            [
                "pnode_id",
                "economic_rank_within_node",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    model_node.to_csv(
        BY_NODE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    node_win_summary = (
        model_node[
            model_node[
                "economic_rank_within_node"
            ]
            ==
            1
        ]
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            nodes_won=(
                "pnode_id",
                "nunique",
            )
        )
    )

    all_models = pd.DataFrame(
        {
            "model":
                FORECAST_MODELS
        }
    )

    node_win_summary = (
        all_models
        .merge(
            node_win_summary,
            on="model",
            how="left",
        )
        .fillna(
            {
                "nodes_won":
                    0
            }
        )
    )

    node_win_summary[
        "nodes_won"
    ] = node_win_summary[
        "nodes_won"
    ].astype(int)

    node_win_summary[
        "node_win_rate"
    ] = (
        node_win_summary[
            "nodes_won"
        ]
        /
        EXPECTED_NODES
    )

    node_win_summary = (
        node_win_summary
        .sort_values(
            [
                "nodes_won",
                "model",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    node_win_summary.to_csv(
        NODE_WIN_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    pairwise_node = (
        build_pairwise_win_table(
            model_node,
            "pnode_id",
        )
    )

    pairwise_node.to_csv(
        PAIRWISE_NODE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        model_node,
        node_win_summary,
        pairwise_node,
    )


# ============================================================
# 12. DAY / FORECAST-BLOCK ECONOMIC VALUE
# ============================================================

def build_day_level(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_day = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ]
        .groupby(
            [
                "forecast_block_id",
                "forecast_origin_utc",
                "block_start_utc",
                "block_end_utc",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            perfect_foresight_total_profit=(
                "realized_profit",
                "sum",
            ),
        )
    )

    model_day = (
        node_day
        .groupby(
            [
                "forecast_block_id",
                "forecast_origin_utc",
                "block_start_utc",
                "block_end_utc",
                "model",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            nodes=(
                "pnode_id",
                "nunique",
            ),

            total_realized_profit=(
                "realized_profit",
                "sum",
            ),

            total_economic_regret=(
                "economic_regret",
                "sum",
            ),

            mean_node_realized_profit=(
                "realized_profit",
                "mean",
            ),

            mean_node_regret=(
                "economic_regret",
                "mean",
            ),
        )
    )

    model_day = model_day.merge(
        pf_day,
        on=[
            "forecast_block_id",
            "forecast_origin_utc",
            "block_start_utc",
            "block_end_utc",
        ],
        how="left",
        validate="many_to_one",
    )

    model_day[
        "aggregate_vcr"
    ] = (
        model_day[
            "total_realized_profit"
        ]
        /
        model_day[
            "perfect_foresight_total_profit"
        ]
    )

    model_day[
        "normalized_economic_regret"
    ] = (
        model_day[
            "total_economic_regret"
        ]
        /
        model_day[
            "perfect_foresight_total_profit"
        ]
    )

    model_day[
        "economic_rank_within_day"
    ] = (
        model_day
        .groupby(
            "forecast_block_id",
            observed=True,
        )[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    model_day = (
        model_day
        .sort_values(
            [
                "forecast_origin_utc",
                "economic_rank_within_day",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    model_day.to_csv(
        BY_DAY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    day_win_summary = (
        model_day[
            model_day[
                "economic_rank_within_day"
            ]
            ==
            1
        ]
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            days_won=(
                "forecast_block_id",
                "nunique",
            )
        )
    )

    all_models = pd.DataFrame(
        {
            "model":
                FORECAST_MODELS
        }
    )

    day_win_summary = (
        all_models
        .merge(
            day_win_summary,
            on="model",
            how="left",
        )
        .fillna(
            {
                "days_won":
                    0
            }
        )
    )

    day_win_summary[
        "days_won"
    ] = day_win_summary[
        "days_won"
    ].astype(int)

    day_win_summary[
        "day_win_rate"
    ] = (
        day_win_summary[
            "days_won"
        ]
        /
        EXPECTED_BLOCKS
    )

    day_win_summary = (
        day_win_summary
        .sort_values(
            [
                "days_won",
                "model",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    day_win_summary.to_csv(
        DAY_WIN_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    pairwise_day = (
        build_pairwise_win_table(
            model_day,
            "forecast_block_id",
        )
    )

    pairwise_day.to_csv(
        PAIRWISE_DAY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        model_day,
        day_win_summary,
        pairwise_day,
    )


# ============================================================
# 13. FORECAST ACCURACY VS ECONOMIC VALUE
# ============================================================

def build_accuracy_vs_value(
    overall: pd.DataFrame,
):

    require_file(
        FORECAST_TEST_REPORT_FILE
    )

    forecast = pd.read_csv(
        FORECAST_TEST_REPORT_FILE
    )

    validate_columns(
        forecast,
        [
            "split",
            "evaluation_scope",
            "model",
            "mae",
            "rmse",
            "bias",
            "mae_rank",
            "rmse_rank",
        ],
        "Forecast test report",
    )

    forecast = forecast[
        (
            forecast[
                "split"
            ]
            ==
            "TEST"
        )
        &
        (
            forecast[
                "evaluation_scope"
            ]
            ==
            "COMPLETE_24H_BLOCKS"
        )
        &
        (
            forecast[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        )
    ].copy()

    if (
        forecast[
            "model"
        ]
        .nunique()
        !=
        len(
            FORECAST_MODELS
        )
    ):

        raise ValueError(
            "Forecast test report does not contain all "
            "five locked forecast models."
        )

    economic = overall[
        overall[
            "model"
        ]
        .isin(
            FORECAST_MODELS
        )
    ][
        [
            "model",
            "total_realized_profit",
            "total_economic_regret",
            "aggregate_vcr",
            "normalized_economic_regret",
            "profit_uplift_vs_seasonal24",
            "profit_uplift_pct_vs_seasonal24",
            "regret_reduction_vs_seasonal24",
            "regret_reduction_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ].copy()

    comparison = forecast.merge(
        economic,
        on="model",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.rename(
        columns={
            "mae":
                "test_mae",

            "rmse":
                "test_rmse",

            "bias":
                "test_bias",

            "mae_rank":
                "test_mae_rank",

            "rmse_rank":
                "test_rmse_rank",
        }
    )

    comparison[
        "mae_rank_minus_economic_rank"
    ] = (
        comparison[
            "test_mae_rank"
        ]
        -
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison[
        "rmse_rank_minus_economic_rank"
    ] = (
        comparison[
            "test_rmse_rank"
        ]
        -
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison[
        "mae_economic_rank_match"
    ] = (
        comparison[
            "test_mae_rank"
        ]
        ==
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison = (
        comparison
        .sort_values(
            "economic_rank_forecast_models"
        )
        .reset_index(
            drop=True
        )
    )

    comparison.to_csv(
        ACCURACY_VS_VALUE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Rank-alignment metrics
    #
    # Rank 1 = best for both statistics and economics.
    #
    # +1 means perfect agreement.
    #  0 means no monotonic rank agreement.
    # -1 means complete reversal.
    # --------------------------------------------------------

    mae_alignment = spearmanr(
        comparison[
            "test_mae_rank"
        ],
        comparison[
            "economic_rank_forecast_models"
        ].astype(int),
    )

    rmse_alignment = spearmanr(
        comparison[
            "test_rmse_rank"
        ],
        comparison[
            "economic_rank_forecast_models"
        ].astype(int),
    )

    raw_mae_profit = spearmanr(
        comparison[
            "test_mae"
        ],
        comparison[
            "total_realized_profit"
        ],
    )

    raw_rmse_profit = spearmanr(
        comparison[
            "test_rmse"
        ],
        comparison[
            "total_realized_profit"
        ],
    )

    rank_alignment = pd.DataFrame(
        [
            {
                "comparison":
                    "MAE rank vs economic-value rank",

                "spearman_rho":
                    float(
                        mae_alignment.statistic
                    ),

                "p_value_descriptive":
                    float(
                        mae_alignment.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Rank 1 is best for both metrics. "
                        "Small n; use descriptively, not as "
                        "standalone statistical evidence."
                    ),
            },

            {
                "comparison":
                    "RMSE rank vs economic-value rank",

                "spearman_rho":
                    float(
                        rmse_alignment.statistic
                    ),

                "p_value_descriptive":
                    float(
                        rmse_alignment.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Rank 1 is best for both metrics. "
                        "Small n; use descriptively, not as "
                        "standalone statistical evidence."
                    ),
            },

            {
                "comparison":
                    "Raw MAE vs total realized profit",

                "spearman_rho":
                    float(
                        raw_mae_profit.statistic
                    ),

                "p_value_descriptive":
                    float(
                        raw_mae_profit.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Lower MAE is better, while higher profit "
                        "is better; therefore negative rho means "
                        "greater directional alignment."
                    ),
            },

            {
                "comparison":
                    "Raw RMSE vs total realized profit",

                "spearman_rho":
                    float(
                        raw_rmse_profit.statistic
                    ),

                "p_value_descriptive":
                    float(
                        raw_rmse_profit.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Lower RMSE is better, while higher profit "
                        "is better; therefore negative rho means "
                        "greater directional alignment."
                    ),
            },
        ]
    )

    rank_alignment.to_csv(
        RANK_ALIGNMENT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        comparison,
        rank_alignment,
    )


# ============================================================
# 14. FINAL AUDIT
# ============================================================

def build_final_audit(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
    overall: pd.DataFrame,
    dominance: pd.DataFrame,
    by_node: pd.DataFrame,
    by_day: pd.DataFrame,
):

    audit_records = []

    def add_audit(
        audit,
        passed,
        detail,
    ):

        audit_records.append(
            {
                "audit":
                    audit,

                "status":
                    (
                        "PASS"
                        if passed
                        else
                        "FAIL"
                    ),

                "detail":
                    detail,
            }
        )

    add_audit(
        "Step 35 input rows",
        (
            len(
                df
            )
            ==
            EXPECTED_TOTAL_ROWS
        ),
        (
            f"{len(df):,} of "
            f"{EXPECTED_TOTAL_ROWS:,}"
        ),
    )

    add_audit(
        "Forecast node-day rows",
        (
            len(
                node_day
            )
            ==
            EXPECTED_FORECAST_NODE_DAY_ROWS
        ),
        (
            f"{len(node_day):,} of "
            f"{EXPECTED_FORECAST_NODE_DAY_ROWS:,}"
        ),
    )

    add_audit(
        "Node count",
        (
            node_day[
                "pnode_id"
            ]
            .nunique()
            ==
            EXPECTED_NODES
        ),
        (
            f"{node_day['pnode_id'].nunique()} "
            f"of {EXPECTED_NODES}"
        ),
    )

    add_audit(
        "Complete block count",
        (
            node_day[
                "forecast_block_id"
            ]
            .nunique()
            ==
            EXPECTED_BLOCKS
        ),
        (
            f"{node_day['forecast_block_id'].nunique()} "
            f"of {EXPECTED_BLOCKS}"
        ),
    )

    material_pf_violations = int(
        dominance[
            "material_pf_violations"
        ]
        .sum()
    )

    add_audit(
        "Perfect Foresight dominance",
        (
            material_pf_violations
            ==
            0
        ),
        (
            f"{material_pf_violations} "
            f"material violations"
        ),
    )

    # --------------------------------------------------------
    # Regret identity:
    #
    # PF total - Model total = Total Regret
    # --------------------------------------------------------

    identity_differences = []

    pf_total = float(
        overall.loc[
            overall[
                "model"
            ]
            ==
            PERFECT_MODEL,
            "total_realized_profit",
        ].iloc[0]
    )

    for model_name in FORECAST_MODELS:

        row = overall[
            overall[
                "model"
            ]
            ==
            model_name
        ].iloc[0]

        lhs = (
            pf_total
            -
            float(
                row[
                    "total_realized_profit"
                ]
            )
        )

        rhs = float(
            row[
                "total_economic_regret"
            ]
        )

        identity_differences.append(
            abs(
                lhs
                -
                rhs
            )
        )

    max_regret_identity_error = max(
        identity_differences
    )

    add_audit(
        "Aggregate regret identity",
        (
            max_regret_identity_error
            <=
            IDENTITY_TOLERANCE_USD
        ),
        (
            "max absolute identity error = "
            f"${max_regret_identity_error:.8f}"
        ),
    )

    # --------------------------------------------------------
    # VCR + normalized regret = 1
    # --------------------------------------------------------

    forecast_overall = overall[
        overall[
            "model"
        ]
        .isin(
            FORECAST_MODELS
        )
    ]

    vcr_identity_error = float(
        np.max(
            np.abs(
                forecast_overall[
                    "aggregate_vcr"
                ]
                +
                forecast_overall[
                    "normalized_economic_regret"
                ]
                -
                1.0
            )
        )
    )

    add_audit(
        "VCR-regret identity",
        (
            vcr_identity_error
            <=
            RATIO_TOLERANCE
        ),
        (
            "max absolute identity error = "
            f"{vcr_identity_error:.12f}"
        ),
    )

    expected_node_rows = (
        EXPECTED_NODES
        *
        len(
            FORECAST_MODELS
        )
    )

    add_audit(
        "Node-level rows",
        (
            len(
                by_node
            )
            ==
            expected_node_rows
        ),
        (
            f"{len(by_node):,} of "
            f"{expected_node_rows:,}"
        ),
    )

    expected_day_rows = (
        EXPECTED_BLOCKS
        *
        len(
            FORECAST_MODELS
        )
    )

    add_audit(
        "Day-level rows",
        (
            len(
                by_day
            )
            ==
            expected_day_rows
        ),
        (
            f"{len(by_day):,} of "
            f"{expected_day_rows:,}"
        ),
    )

    add_audit(
        "Primary VCR aggregation rule",
        True,
        (
            "PASS: ratio of aggregate profits; "
            "simple mean of node-day VCRs is not used."
        ),
    )

    audit_df = pd.DataFrame(
        audit_records
    )

    audit_df.to_csv(
        AUDIT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    failed = audit_df[
        audit_df[
            "status"
        ]
        ==
        "FAIL"
    ]

    if not failed.empty:

        raise RuntimeError(
            "Step 36 final audit failed. "
            "Inspect economic_value_audit.csv."
        )

    return audit_df


# ============================================================
# 15. HUMAN-READABLE SUMMARY
# ============================================================

def save_summary(
    overall: pd.DataFrame,
    accuracy_vs_value: pd.DataFrame,
    rank_alignment: pd.DataFrame,
    node_win_summary: pd.DataFrame,
    day_win_summary: pd.DataFrame,
):

    forecast_overall = (
        overall[
            overall[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ]
        .sort_values(
            "economic_rank_forecast_models"
        )
        .copy()
    )

    best_economic = (
        forecast_overall
        .iloc[0]
    )

    best_accuracy = (
        accuracy_vs_value
        .sort_values(
            "test_mae"
        )
        .iloc[0]
    )

    best_rmse = (
        accuracy_vs_value
        .sort_values(
            "test_rmse"
        )
        .iloc[0]
    )

    xgb_row = accuracy_vs_value[
        accuracy_vs_value[
            "model"
        ]
        ==
        "XGBoost"
    ].iloc[0]

    rf_row = accuracy_vs_value[
        accuracy_vs_value[
            "model"
        ]
        ==
        "RandomForest"
    ].iloc[0]

    rf_minus_xgb_profit = (
        float(
            rf_row[
                "total_realized_profit"
            ]
        )
        -
        float(
            xgb_row[
                "total_realized_profit"
            ]
        )
    )

    rf_vs_xgb_pct = (
        rf_minus_xgb_profit
        /
        float(
            xgb_row[
                "total_realized_profit"
            ]
        )
    )

    overall_display = forecast_overall[
        [
            "model",
            "total_realized_profit",
            "total_economic_regret",
            "aggregate_vcr",
            "profit_uplift_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ].copy()

    overall_display[
        "total_realized_profit_m"
    ] = (
        overall_display[
            "total_realized_profit"
        ]
        /
        1_000_000
    )

    overall_display[
        "total_economic_regret_m"
    ] = (
        overall_display[
            "total_economic_regret"
        ]
        /
        1_000_000
    )

    overall_display = overall_display[
        [
            "model",
            "total_realized_profit_m",
            "total_economic_regret_m",
            "aggregate_vcr",
            "profit_uplift_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ]

    summary_text = f"""
STEP 36 — ECONOMIC REGRET & VALUE CAPTURE
=========================================

Formal sample
-------------
2026 TEST
COMPLETE_24H_BLOCKS
150 PJM nodes
273 complete 24-hour blocks
40,950 node-days per strategy

Primary definitions
-------------------
Economic Regret = Perfect-Foresight Profit - Forecast-Strategy Profit

Aggregate VCR = Sum(Forecast-Strategy Profit) / Sum(Perfect-Foresight Profit)

Primary VCR is NOT the arithmetic mean of node-day ratios.

Forecast-model economic ranking
-------------------------------
{overall_display.round(6).to_string(index=False)}

Key result
----------
Best 2026 MAE model: {best_accuracy['model']}
Best 2026 RMSE model: {best_rmse['model']}
Best realized economic-value model: {best_economic['model']}

RandomForest minus XGBoost realized profit:
${rf_minus_xgb_profit:,.2f}

RandomForest profit advantage over XGBoost:
{rf_vs_xgb_pct:.4%}

Accuracy-value rank alignment
-----------------------------
{rank_alignment[['comparison', 'spearman_rho', 'n_models']].round(6).to_string(index=False)}

Node-level forecast-model winners
---------------------------------
{node_win_summary.to_string(index=False)}

Day-level forecast-model winners
--------------------------------
{day_win_summary.to_string(index=False)}

Interpretation rule
-------------------
These results quantify counterfactual battery-arbitrage value from identical
100 MWh / 25 MW standardized storage probes placed independently at each node.

The aggregate dollar totals must NOT be described as realized company earnings.

The key research question is whether lower statistical forecast error translates
into higher decision value. Step 36 reports the economic ranking without any
further forecast-model tuning.

Next
----
Step 37: Spatial Forecast Value — Where is forecasting economically valuable?
""".strip()

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print(
        "========================================"
    )

    print(
        "STEP 36 — ECONOMIC REGRET & VCR"
    )

    print(
        "========================================"
    )

    df = load_step35_data()

    print(
        "\nBuilding node-day economic regret..."
    )

    node_day = (
        build_node_day_economic_metrics(
            df
        )
    )

    print(
        "Building Perfect-Foresight dominance audit..."
    )

    dominance = (
        build_dominance_audit(
            node_day
        )
    )

    print(
        "Building overall economic-value table..."
    )

    overall = (
        build_overall_economic_value(
            df,
            node_day,
        )
    )

    print(
        "Building node-level economic-value table..."
    )

    (
        by_node,
        node_win_summary,
        pairwise_node,
    ) = build_node_level(
        df,
        node_day,
    )

    print(
        "Building day-level economic-value table..."
    )

    (
        by_day,
        day_win_summary,
        pairwise_day,
    ) = build_day_level(
        df,
        node_day,
    )

    print(
        "Comparing forecast accuracy with economic value..."
    )

    (
        accuracy_vs_value,
        rank_alignment,
    ) = build_accuracy_vs_value(
        overall
    )

    print(
        "Running final Step 36 audit..."
    )

    audit_df = build_final_audit(
        df,
        node_day,
        overall,
        dominance,
        by_node,
        by_day,
    )

    save_summary(
        overall,
        accuracy_vs_value,
        rank_alignment,
        node_win_summary,
        day_win_summary,
    )

    print(
        "\n========================================"
    )

    print(
        "FINAL AUDIT"
    )

    print(
        "========================================"
    )

    print(
        audit_df.to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "ECONOMIC VALUE — FORECAST MODELS"
    )

    print(
        "========================================"
    )

    display = (
        overall[
            overall[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ][
            [
                "model",
                "total_realized_profit",
                "total_economic_regret",
                "aggregate_vcr",
                "profit_uplift_pct_vs_seasonal24",
                "economic_rank_forecast_models",
            ]
        ]
        .sort_values(
            "economic_rank_forecast_models"
        )
        .copy()
    )

    print(
        display
        .round(
            {
                "total_realized_profit":
                    2,

                "total_economic_regret":
                    2,

                "aggregate_vcr":
                    6,

                "profit_uplift_pct_vs_seasonal24":
                    6,
            }
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "ACCURACY VS ECONOMIC VALUE"
    )

    print(
        "========================================"
    )

    print(
        accuracy_vs_value[
            [
                "model",
                "test_mae",
                "test_mae_rank",
                "test_rmse",
                "test_rmse_rank",
                "economic_rank_forecast_models",
                "aggregate_vcr",
                "total_realized_profit",
            ]
        ]
        .round(
            6
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "RANK ALIGNMENT"
    )

    print(
        "========================================"
    )

    print(
        rank_alignment[
            [
                "comparison",
                "spearman_rho",
                "n_models",
            ]
        ]
        .round(
            6
        )
        .to_string(
            index=False
        )
    )

    print(
        "\nMain outputs:"
    )

    for file_path in [
        OVERALL_FILE,
        BY_NODE_FILE,
        BY_DAY_FILE,
        NODE_WIN_SUMMARY_FILE,
        DAY_WIN_SUMMARY_FILE,
        ACCURACY_VS_VALUE_FILE,
        RANK_ALIGNMENT_FILE,
        DOMINANCE_AUDIT_FILE,
        AUDIT_FILE,
        SUMMARY_FILE,
        NODE_DAY_PARQUET,
    ]:

        print(
            file_path
        )

    print(
        "\n========================================"
    )

    print(
        "STEP 36 — COMPLETE"
    )

    print(
        "NEXT: STEP 37 — SPATIAL FORECAST VALUE"
    )

    print(
        "========================================"
    )


if __name__ == "__main__":

    main()

        model_node[
            "perfect_foresight_total_profit"
        ]
    )

    model_node[
        "normalized_economic_regret"
    ] = (
        model_node[
            "total_economic_regret"
        ]
        /
        model_node[
            "perfect_foresight_total_profit"
        ]
    )

    model_node[
        "negative_profit_node_day_share"
    ] = (
        model_node[
            "negative_profit_node_days"
        ]
        /
        model_node[
            "node_days"
        ]
    )

    model_node[
        "economic_rank_within_node"
    ] = (
        model_node
        .groupby(
            "pnode_id",
            observed=True,
        )[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    model_node = (
        model_node
        .sort_values(
            [
                "pnode_id",
                "economic_rank_within_node",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    model_node.to_csv(
        BY_NODE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    node_win_summary = (
        model_node[
            model_node[
                "economic_rank_within_node"
            ]
            ==
            1
        ]
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            nodes_won=(
                "pnode_id",
                "nunique",
            )
        )
    )

    all_models = pd.DataFrame(
        {
            "model":
                FORECAST_MODELS
        }
    )

    node_win_summary = (
        all_models
        .merge(
            node_win_summary,
            on="model",
            how="left",
        )
        .fillna(
            {
                "nodes_won":
                    0
            }
        )
    )

    node_win_summary[
        "nodes_won"
    ] = node_win_summary[
        "nodes_won"
    ].astype(int)

    node_win_summary[
        "node_win_rate"
    ] = (
        node_win_summary[
            "nodes_won"
        ]
        /
        EXPECTED_NODES
    )

    node_win_summary = (
        node_win_summary
        .sort_values(
            [
                "nodes_won",
                "model",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    node_win_summary.to_csv(
        NODE_WIN_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    pairwise_node = (
        build_pairwise_win_table(
            model_node,
            "pnode_id",
        )
    )

    pairwise_node.to_csv(
        PAIRWISE_NODE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        model_node,
        node_win_summary,
        pairwise_node,
    )


# ============================================================
# 12. DAY / FORECAST-BLOCK ECONOMIC VALUE
# ============================================================

def build_day_level(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
):

    pf_day = (
        df[
            df[
                "model"
            ]
            ==
            PERFECT_MODEL
        ]
        .groupby(
            [
                "forecast_block_id",
                "forecast_origin_utc",
                "block_start_utc",
                "block_end_utc",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            perfect_foresight_total_profit=(
                "realized_profit",
                "sum",
            ),
        )
    )

    model_day = (
        node_day
        .groupby(
            [
                "forecast_block_id",
                "forecast_origin_utc",
                "block_start_utc",
                "block_end_utc",
                "model",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            nodes=(
                "pnode_id",
                "nunique",
            ),

            total_realized_profit=(
                "realized_profit",
                "sum",
            ),

            total_economic_regret=(
                "economic_regret",
                "sum",
            ),

            mean_node_realized_profit=(
                "realized_profit",
                "mean",
            ),

            mean_node_regret=(
                "economic_regret",
                "mean",
            ),
        )
    )

    model_day = model_day.merge(
        pf_day,
        on=[
            "forecast_block_id",
            "forecast_origin_utc",
            "block_start_utc",
            "block_end_utc",
        ],
        how="left",
        validate="many_to_one",
    )

    model_day[
        "aggregate_vcr"
    ] = (
        model_day[
            "total_realized_profit"
        ]
        /
        model_day[
            "perfect_foresight_total_profit"
        ]
    )

    model_day[
        "normalized_economic_regret"
    ] = (
        model_day[
            "total_economic_regret"
        ]
        /
        model_day[
            "perfect_foresight_total_profit"
        ]
    )

    model_day[
        "economic_rank_within_day"
    ] = (
        model_day
        .groupby(
            "forecast_block_id",
            observed=True,
        )[
            "total_realized_profit"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    model_day = (
        model_day
        .sort_values(
            [
                "forecast_origin_utc",
                "economic_rank_within_day",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    model_day.to_csv(
        BY_DAY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    day_win_summary = (
        model_day[
            model_day[
                "economic_rank_within_day"
            ]
            ==
            1
        ]
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            days_won=(
                "forecast_block_id",
                "nunique",
            )
        )
    )

    all_models = pd.DataFrame(
        {
            "model":
                FORECAST_MODELS
        }
    )

    day_win_summary = (
        all_models
        .merge(
            day_win_summary,
            on="model",
            how="left",
        )
        .fillna(
            {
                "days_won":
                    0
            }
        )
    )

    day_win_summary[
        "days_won"
    ] = day_win_summary[
        "days_won"
    ].astype(int)

    day_win_summary[
        "day_win_rate"
    ] = (
        day_win_summary[
            "days_won"
        ]
        /
        EXPECTED_BLOCKS
    )

    day_win_summary = (
        day_win_summary
        .sort_values(
            [
                "days_won",
                "model",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    day_win_summary.to_csv(
        DAY_WIN_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    pairwise_day = (
        build_pairwise_win_table(
            model_day,
            "forecast_block_id",
        )
    )

    pairwise_day.to_csv(
        PAIRWISE_DAY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        model_day,
        day_win_summary,
        pairwise_day,
    )


# ============================================================
# 13. FORECAST ACCURACY VS ECONOMIC VALUE
# ============================================================

def build_accuracy_vs_value(
    overall: pd.DataFrame,
):

    require_file(
        FORECAST_TEST_REPORT_FILE
    )

    forecast = pd.read_csv(
        FORECAST_TEST_REPORT_FILE
    )

    validate_columns(
        forecast,
        [
            "split",
            "evaluation_scope",
            "model",
            "mae",
            "rmse",
            "bias",
            "mae_rank",
            "rmse_rank",
        ],
        "Forecast test report",
    )

    forecast = forecast[
        (
            forecast[
                "split"
            ]
            ==
            "TEST"
        )
        &
        (
            forecast[
                "evaluation_scope"
            ]
            ==
            "COMPLETE_24H_BLOCKS"
        )
        &
        (
            forecast[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        )
    ].copy()

    if (
        forecast[
            "model"
        ]
        .nunique()
        !=
        len(
            FORECAST_MODELS
        )
    ):

        raise ValueError(
            "Forecast test report does not contain all "
            "five locked forecast models."
        )

    economic = overall[
        overall[
            "model"
        ]
        .isin(
            FORECAST_MODELS
        )
    ][
        [
            "model",
            "total_realized_profit",
            "total_economic_regret",
            "aggregate_vcr",
            "normalized_economic_regret",
            "profit_uplift_vs_seasonal24",
            "profit_uplift_pct_vs_seasonal24",
            "regret_reduction_vs_seasonal24",
            "regret_reduction_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ].copy()

    comparison = forecast.merge(
        economic,
        on="model",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.rename(
        columns={
            "mae":
                "test_mae",

            "rmse":
                "test_rmse",

            "bias":
                "test_bias",

            "mae_rank":
                "test_mae_rank",

            "rmse_rank":
                "test_rmse_rank",
        }
    )

    comparison[
        "mae_rank_minus_economic_rank"
    ] = (
        comparison[
            "test_mae_rank"
        ]
        -
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison[
        "rmse_rank_minus_economic_rank"
    ] = (
        comparison[
            "test_rmse_rank"
        ]
        -
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison[
        "mae_economic_rank_match"
    ] = (
        comparison[
            "test_mae_rank"
        ]
        ==
        comparison[
            "economic_rank_forecast_models"
        ].astype(int)
    )

    comparison = (
        comparison
        .sort_values(
            "economic_rank_forecast_models"
        )
        .reset_index(
            drop=True
        )
    )

    comparison.to_csv(
        ACCURACY_VS_VALUE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Rank-alignment metrics
    #
    # Rank 1 = best for both statistics and economics.
    #
    # +1 means perfect agreement.
    #  0 means no monotonic rank agreement.
    # -1 means complete reversal.
    # --------------------------------------------------------

    mae_alignment = spearmanr(
        comparison[
            "test_mae_rank"
        ],
        comparison[
            "economic_rank_forecast_models"
        ].astype(int),
    )

    rmse_alignment = spearmanr(
        comparison[
            "test_rmse_rank"
        ],
        comparison[
            "economic_rank_forecast_models"
        ].astype(int),
    )

    raw_mae_profit = spearmanr(
        comparison[
            "test_mae"
        ],
        comparison[
            "total_realized_profit"
        ],
    )

    raw_rmse_profit = spearmanr(
        comparison[
            "test_rmse"
        ],
        comparison[
            "total_realized_profit"
        ],
    )

    rank_alignment = pd.DataFrame(
        [
            {
                "comparison":
                    "MAE rank vs economic-value rank",

                "spearman_rho":
                    float(
                        mae_alignment.statistic
                    ),

                "p_value_descriptive":
                    float(
                        mae_alignment.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Rank 1 is best for both metrics. "
                        "Small n; use descriptively, not as "
                        "standalone statistical evidence."
                    ),
            },

            {
                "comparison":
                    "RMSE rank vs economic-value rank",

                "spearman_rho":
                    float(
                        rmse_alignment.statistic
                    ),

                "p_value_descriptive":
                    float(
                        rmse_alignment.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Rank 1 is best for both metrics. "
                        "Small n; use descriptively, not as "
                        "standalone statistical evidence."
                    ),
            },

            {
                "comparison":
                    "Raw MAE vs total realized profit",

                "spearman_rho":
                    float(
                        raw_mae_profit.statistic
                    ),

                "p_value_descriptive":
                    float(
                        raw_mae_profit.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Lower MAE is better, while higher profit "
                        "is better; therefore negative rho means "
                        "greater directional alignment."
                    ),
            },

            {
                "comparison":
                    "Raw RMSE vs total realized profit",

                "spearman_rho":
                    float(
                        raw_rmse_profit.statistic
                    ),

                "p_value_descriptive":
                    float(
                        raw_rmse_profit.pvalue
                    ),

                "n_models":
                    len(
                        comparison
                    ),

                "interpretation_note":
                    (
                        "Lower RMSE is better, while higher profit "
                        "is better; therefore negative rho means "
                        "greater directional alignment."
                    ),
            },
        ]
    )

    rank_alignment.to_csv(
        RANK_ALIGNMENT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    return (
        comparison,
        rank_alignment,
    )


# ============================================================
# 14. FINAL AUDIT
# ============================================================

def build_final_audit(
    df: pd.DataFrame,
    node_day: pd.DataFrame,
    overall: pd.DataFrame,
    dominance: pd.DataFrame,
    by_node: pd.DataFrame,
    by_day: pd.DataFrame,
):

    audit_records = []

    def add_audit(
        audit,
        passed,
        detail,
    ):

        audit_records.append(
            {
                "audit":
                    audit,

                "status":
                    (
                        "PASS"
                        if passed
                        else
                        "FAIL"
                    ),

                "detail":
                    detail,
            }
        )

    add_audit(
        "Step 35 input rows",
        (
            len(
                df
            )
            ==
            EXPECTED_TOTAL_ROWS
        ),
        (
            f"{len(df):,} of "
            f"{EXPECTED_TOTAL_ROWS:,}"
        ),
    )

    add_audit(
        "Forecast node-day rows",
        (
            len(
                node_day
            )
            ==
            EXPECTED_FORECAST_NODE_DAY_ROWS
        ),
        (
            f"{len(node_day):,} of "
            f"{EXPECTED_FORECAST_NODE_DAY_ROWS:,}"
        ),
    )

    add_audit(
        "Node count",
        (
            node_day[
                "pnode_id"
            ]
            .nunique()
            ==
            EXPECTED_NODES
        ),
        (
            f"{node_day['pnode_id'].nunique()} "
            f"of {EXPECTED_NODES}"
        ),
    )

    add_audit(
        "Complete block count",
        (
            node_day[
                "forecast_block_id"
            ]
            .nunique()
            ==
            EXPECTED_BLOCKS
        ),
        (
            f"{node_day['forecast_block_id'].nunique()} "
            f"of {EXPECTED_BLOCKS}"
        ),
    )

    material_pf_violations = int(
        dominance[
            "material_pf_violations"
        ]
        .sum()
    )

    add_audit(
        "Perfect Foresight dominance",
        (
            material_pf_violations
            ==
            0
        ),
        (
            f"{material_pf_violations} "
            f"material violations"
        ),
    )

    # --------------------------------------------------------
    # Regret identity:
    #
    # PF total - Model total = Total Regret
    # --------------------------------------------------------

    identity_differences = []

    pf_total = float(
        overall.loc[
            overall[
                "model"
            ]
            ==
            PERFECT_MODEL,
            "total_realized_profit",
        ].iloc[0]
    )

    for model_name in FORECAST_MODELS:

        row = overall[
            overall[
                "model"
            ]
            ==
            model_name
        ].iloc[0]

        lhs = (
            pf_total
            -
            float(
                row[
                    "total_realized_profit"
                ]
            )
        )

        rhs = float(
            row[
                "total_economic_regret"
            ]
        )

        identity_differences.append(
            abs(
                lhs
                -
                rhs
            )
        )

    max_regret_identity_error = max(
        identity_differences
    )

    add_audit(
        "Aggregate regret identity",
        (
            max_regret_identity_error
            <=
            IDENTITY_TOLERANCE_USD
        ),
        (
            "max absolute identity error = "
            f"${max_regret_identity_error:.8f}"
        ),
    )

    # --------------------------------------------------------
    # VCR + normalized regret = 1
    # --------------------------------------------------------

    forecast_overall = overall[
        overall[
            "model"
        ]
        .isin(
            FORECAST_MODELS
        )
    ]

    vcr_identity_error = float(
        np.max(
            np.abs(
                forecast_overall[
                    "aggregate_vcr"
                ]
                +
                forecast_overall[
                    "normalized_economic_regret"
                ]
                -
                1.0
            )
        )
    )

    add_audit(
        "VCR-regret identity",
        (
            vcr_identity_error
            <=
            RATIO_TOLERANCE
        ),
        (
            "max absolute identity error = "
            f"{vcr_identity_error:.12f}"
        ),
    )

    expected_node_rows = (
        EXPECTED_NODES
        *
        len(
            FORECAST_MODELS
        )
    )

    add_audit(
        "Node-level rows",
        (
            len(
                by_node
            )
            ==
            expected_node_rows
        ),
        (
            f"{len(by_node):,} of "
            f"{expected_node_rows:,}"
        ),
    )

    expected_day_rows = (
        EXPECTED_BLOCKS
        *
        len(
            FORECAST_MODELS
        )
    )

    add_audit(
        "Day-level rows",
        (
            len(
                by_day
            )
            ==
            expected_day_rows
        ),
        (
            f"{len(by_day):,} of "
            f"{expected_day_rows:,}"
        ),
    )

    add_audit(
        "Primary VCR aggregation rule",
        True,
        (
            "PASS: ratio of aggregate profits; "
            "simple mean of node-day VCRs is not used."
        ),
    )

    audit_df = pd.DataFrame(
        audit_records
    )

    audit_df.to_csv(
        AUDIT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    failed = audit_df[
        audit_df[
            "status"
        ]
        ==
        "FAIL"
    ]

    if not failed.empty:

        raise RuntimeError(
            "Step 36 final audit failed. "
            "Inspect economic_value_audit.csv."
        )

    return audit_df


# ============================================================
# 15. HUMAN-READABLE SUMMARY
# ============================================================

def save_summary(
    overall: pd.DataFrame,
    accuracy_vs_value: pd.DataFrame,
    rank_alignment: pd.DataFrame,
    node_win_summary: pd.DataFrame,
    day_win_summary: pd.DataFrame,
):

    forecast_overall = (
        overall[
            overall[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ]
        .sort_values(
            "economic_rank_forecast_models"
        )
        .copy()
    )

    best_economic = (
        forecast_overall
        .iloc[0]
    )

    best_accuracy = (
        accuracy_vs_value
        .sort_values(
            "test_mae"
        )
        .iloc[0]
    )

    best_rmse = (
        accuracy_vs_value
        .sort_values(
            "test_rmse"
        )
        .iloc[0]
    )

    xgb_row = accuracy_vs_value[
        accuracy_vs_value[
            "model"
        ]
        ==
        "XGBoost"
    ].iloc[0]

    rf_row = accuracy_vs_value[
        accuracy_vs_value[
            "model"
        ]
        ==
        "RandomForest"
    ].iloc[0]

    rf_minus_xgb_profit = (
        float(
            rf_row[
                "total_realized_profit"
            ]
        )
        -
        float(
            xgb_row[
                "total_realized_profit"
            ]
        )
    )

    rf_vs_xgb_pct = (
        rf_minus_xgb_profit
        /
        float(
            xgb_row[
                "total_realized_profit"
            ]
        )
    )

    overall_display = forecast_overall[
        [
            "model",
            "total_realized_profit",
            "total_economic_regret",
            "aggregate_vcr",
            "profit_uplift_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ].copy()

    overall_display[
        "total_realized_profit_m"
    ] = (
        overall_display[
            "total_realized_profit"
        ]
        /
        1_000_000
    )

    overall_display[
        "total_economic_regret_m"
    ] = (
        overall_display[
            "total_economic_regret"
        ]
        /
        1_000_000
    )

    overall_display = overall_display[
        [
            "model",
            "total_realized_profit_m",
            "total_economic_regret_m",
            "aggregate_vcr",
            "profit_uplift_pct_vs_seasonal24",
            "economic_rank_forecast_models",
        ]
    ]

    summary_text = f"""
STEP 36 — ECONOMIC REGRET & VALUE CAPTURE
=========================================

Formal sample
-------------
2026 TEST
COMPLETE_24H_BLOCKS
150 PJM nodes
273 complete 24-hour blocks
40,950 node-days per strategy

Primary definitions
-------------------
Economic Regret = Perfect-Foresight Profit - Forecast-Strategy Profit

Aggregate VCR = Sum(Forecast-Strategy Profit) / Sum(Perfect-Foresight Profit)

Primary VCR is NOT the arithmetic mean of node-day ratios.

Forecast-model economic ranking
-------------------------------
{overall_display.round(6).to_string(index=False)}

Key result
----------
Best 2026 MAE model: {best_accuracy['model']}
Best 2026 RMSE model: {best_rmse['model']}
Best realized economic-value model: {best_economic['model']}

RandomForest minus XGBoost realized profit:
${rf_minus_xgb_profit:,.2f}

RandomForest profit advantage over XGBoost:
{rf_vs_xgb_pct:.4%}

Accuracy-value rank alignment
-----------------------------
{rank_alignment[['comparison', 'spearman_rho', 'n_models']].round(6).to_string(index=False)}

Node-level forecast-model winners
---------------------------------
{node_win_summary.to_string(index=False)}

Day-level forecast-model winners
--------------------------------
{day_win_summary.to_string(index=False)}

Interpretation rule
-------------------
These results quantify counterfactual battery-arbitrage value from identical
100 MWh / 25 MW standardized storage probes placed independently at each node.

The aggregate dollar totals must NOT be described as realized company earnings.

The key research question is whether lower statistical forecast error translates
into higher decision value. Step 36 reports the economic ranking without any
further forecast-model tuning.

Next
----
Step 37: Spatial Forecast Value — Where is forecasting economically valuable?
""".strip()

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print(
        "========================================"
    )

    print(
        "STEP 36 — ECONOMIC REGRET & VCR"
    )

    print(
        "========================================"
    )

    df = load_step35_data()

    print(
        "\nBuilding node-day economic regret..."
    )

    node_day = (
        build_node_day_economic_metrics(
            df
        )
    )

    print(
        "Building Perfect-Foresight dominance audit..."
    )

    dominance = (
        build_dominance_audit(
            node_day
        )
    )

    print(
        "Building overall economic-value table..."
    )

    overall = (
        build_overall_economic_value(
            df,
            node_day,
        )
    )

    print(
        "Building node-level economic-value table..."
    )

    (
        by_node,
        node_win_summary,
        pairwise_node,
    ) = build_node_level(
        df,
        node_day,
    )

    print(
        "Building day-level economic-value table..."
    )

    (
        by_day,
        day_win_summary,
        pairwise_day,
    ) = build_day_level(
        df,
        node_day,
    )

    print(
        "Comparing forecast accuracy with economic value..."
    )

    (
        accuracy_vs_value,
        rank_alignment,
    ) = build_accuracy_vs_value(
        overall
    )

    print(
        "Running final Step 36 audit..."
    )

    audit_df = build_final_audit(
        df,
        node_day,
        overall,
        dominance,
        by_node,
        by_day,
    )

    save_summary(
        overall,
        accuracy_vs_value,
        rank_alignment,
        node_win_summary,
        day_win_summary,
    )

    print(
        "\n========================================"
    )

    print(
        "FINAL AUDIT"
    )

    print(
        "========================================"
    )

    print(
        audit_df.to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "ECONOMIC VALUE — FORECAST MODELS"
    )

    print(
        "========================================"
    )

    display = (
        overall[
            overall[
                "model"
            ]
            .isin(
                FORECAST_MODELS
            )
        ][
            [
                "model",
                "total_realized_profit",
                "total_economic_regret",
                "aggregate_vcr",
                "profit_uplift_pct_vs_seasonal24",
                "economic_rank_forecast_models",
            ]
        ]
        .sort_values(
            "economic_rank_forecast_models"
        )
        .copy()
    )

    print(
        display
        .round(
            {
                "total_realized_profit":
                    2,

                "total_economic_regret":
                    2,

                "aggregate_vcr":
                    6,

                "profit_uplift_pct_vs_seasonal24":
                    6,
            }
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "ACCURACY VS ECONOMIC VALUE"
    )

    print(
        "========================================"
    )

    print(
        accuracy_vs_value[
            [
                "model",
                "test_mae",
                "test_mae_rank",
                "test_rmse",
                "test_rmse_rank",
                "economic_rank_forecast_models",
                "aggregate_vcr",
                "total_realized_profit",
            ]
        ]
        .round(
            6
        )
        .to_string(
            index=False
        )
    )

    print(
        "\n========================================"
    )

    print(
        "RANK ALIGNMENT"
    )

    print(
        "========================================"
    )

    print(
        rank_alignment[
            [
                "comparison",
                "spearman_rho",
                "n_models",
            ]
        ]
        .round(
            6
        )
        .to_string(
            index=False
        )
    )

    print(
        "\nMain outputs:"
    )

    for file_path in [
        OVERALL_FILE,
        BY_NODE_FILE,
        BY_DAY_FILE,
        NODE_WIN_SUMMARY_FILE,
        DAY_WIN_SUMMARY_FILE,
        ACCURACY_VS_VALUE_FILE,
        RANK_ALIGNMENT_FILE,
        DOMINANCE_AUDIT_FILE,
        AUDIT_FILE,
        SUMMARY_FILE,
        NODE_DAY_PARQUET,
    ]:

        print(
            file_path
        )

    print(
        "\n========================================"
    )

    print(
        "STEP 36 — COMPLETE"
    )

    print(
        "NEXT: STEP 37 — SPATIAL FORECAST VALUE"
    )

    print(
        "========================================"
    )


if __name__ == "__main__":

    main()
