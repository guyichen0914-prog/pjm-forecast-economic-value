from __future__ import annotations

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import math
import os
import time
import traceback

import numpy as np
import pandas as pd

try:
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError as exc:
    raise ImportError(
        "\nStep 35 requires scipy, pandas, numpy, and pyarrow.\n"
        "Install them in the PyCharm terminal with:\n\n"
        "python -m pip install scipy pandas numpy pyarrow\n"
    ) from exc


# ============================================================
# STEP 35
# Formal Battery Dispatch
# ============================================================
#
# Research purpose:
#
# Convert locked 24-hour electricity-price forecasts into
# standardized battery charge/discharge decisions.
#
# Decision:
#
#   Forecast price
#       -> battery optimization
#       -> charge / discharge schedule
#
# Settlement:
#
#   Actual RT LMP
#       -> realized battery profit
#
# This script DOES NOT calculate final Economic Regret or VCR.
# Those are Step 36 outputs.
#
#
# FORMAL ECONOMIC-EVALUATION SAMPLE
# ---------------------------------
#
# 2026 TEST
# COMPLETE_24H_BLOCKS only
#
# Expected:
#
#   150 nodes
#   273 complete 24-hour forecast blocks
#   40,950 node-days
#
# Locked forecast-driven strategies:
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
# BATTERY SPECIFICATION
# ---------------------
#
# Energy capacity:       100 MWh
# Power limit:            25 MW
# Duration:                4 hours
# Round-trip efficiency:  90%
#
# Symmetric efficiencies:
#
#   eta_charge = eta_discharge = sqrt(0.90)
#
# Daily initial SOC:      50 MWh
# Daily terminal SOC:     50 MWh
#
# Price taker.
# No degradation cost in the primary specification.
#
#
# IMPORTANT:
#
# The battery is a standardized MEASUREMENT PROBE.
# It is not intended to reproduce the operating policy of a
# specific commercial storage asset.
#
# Daily SOC reset / terminal equality isolates the economic value
# of each common-origin 24-hour forecast block and avoids allowing
# one model to create value by leaving a different terminal SOC.
#
#
# OPTIMIZATION
# ------------
#
# Exact MILP using scipy.optimize.milp / HiGHS.
#
# Binary operating mode prevents simultaneous charging and
# discharging, including during negative-price hours.
#
#
# RESUMABILITY
# ------------
#
# Results are written separately by PNode.
# A valid completed node is skipped automatically on rerun.
#
# This means a long formal run can resume after interruption.
# ============================================================


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTION_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "predictions"
    / "random_forest"
    / "random_forest_test_2026.parquet"
)

MODEL_LOCK_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "model_lock"
    / "battery_dispatch_model_set.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "economic_value"
    / "battery_dispatch_v1"
    / "test_2026"
)

HOURLY_NODE_DIR = (
    OUTPUT_ROOT
    / "hourly_by_node"
)

DAILY_NODE_DIR = (
    OUTPUT_ROOT
    / "daily_by_node"
)

TABLE_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "economic_value"
    / "battery_dispatch_v1"
)

for folder in [
    OUTPUT_ROOT,
    HOURLY_NODE_DIR,
    DAILY_NODE_DIR,
    TABLE_ROOT,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 2. FINAL OUTPUT FILES
# ============================================================

DAILY_COMBINED_PARQUET = (
    OUTPUT_ROOT
    / "battery_dispatch_daily_test_2026.parquet"
)

DAILY_COMBINED_CSV = (
    TABLE_ROOT
    / "battery_dispatch_daily_test_2026.csv"
)

NODE_MANIFEST_FILE = (
    TABLE_ROOT
    / "battery_dispatch_node_manifest.csv"
)

BATTERY_SPEC_FILE = (
    TABLE_ROOT
    / "battery_dispatch_specification.csv"
)

AUDIT_FILE = (
    TABLE_ROOT
    / "battery_dispatch_audit.csv"
)

MODEL_SUMMARY_FILE = (
    TABLE_ROOT
    / "battery_dispatch_model_summary.csv"
)

RUN_SUMMARY_FILE = (
    TABLE_ROOT
    / "battery_dispatch_run_summary.txt"
)


# ============================================================
# 3. FORMAL BATTERY SPECIFICATION
# ============================================================

INTERVAL_HOURS = 1.0

ENERGY_CAPACITY_MWH = 100.0

POWER_LIMIT_MW = 25.0

ROUND_TRIP_EFFICIENCY = 0.90

ETA_CHARGE = math.sqrt(
    ROUND_TRIP_EFFICIENCY
)

ETA_DISCHARGE = math.sqrt(
    ROUND_TRIP_EFFICIENCY
)

INITIAL_SOC_MWH = 50.0

TERMINAL_SOC_MWH = 50.0

MIN_SOC_MWH = 0.0

MAX_SOC_MWH = ENERGY_CAPACITY_MWH

DEGRADATION_COST_PER_MWH = 0.0


# ============================================================
# 4. FORMAL SAMPLE EXPECTATIONS
# ============================================================

EXPECTED_NODES = 150

EXPECTED_COMPLETE_BLOCKS = 273

HOURS_PER_BLOCK = 24

EXPECTED_NODE_DAYS = (
    EXPECTED_NODES
    *
    EXPECTED_COMPLETE_BLOCKS
)

EXPECTED_TEST_ROWS = (
    EXPECTED_NODE_DAYS
    *
    HOURS_PER_BLOCK
)

LOCKED_MODELS = [
    "Seasonal24",
    "LinearRegression_OLS",
    "RandomForest",
    "XGBoost",
    "LightGBM",
    "PerfectForesight",
]

FORECAST_COLUMN_MAP = {
    "Seasonal24":
        "forecast_seasonal24",

    "LinearRegression_OLS":
        "forecast_linear_regression",

    "RandomForest":
        "forecast_random_forest",

    "XGBoost":
        "forecast_xgboost",

    "LightGBM":
        "forecast_lightgbm",

    "PerfectForesight":
        "target_rt_lmp",
}

EXPECTED_DAILY_CASES = (
    EXPECTED_NODE_DAYS
    *
    len(
        LOCKED_MODELS
    )
)

EXPECTED_HOURLY_DISPATCH_ROWS = (
    EXPECTED_DAILY_CASES
    *
    HOURS_PER_BLOCK
)


# ============================================================
# 5. PARALLEL / SOLVER CONFIGURATION
# ============================================================

#
# Keep this conservative.
#
# Each worker repeatedly calls HiGHS on small 24-hour MILPs.
# Too many Python processes can reduce performance through
# memory pressure and solver oversubscription.
#

MAX_WORKERS = min(
    4,
    max(
        1,
        (os.cpu_count() or 2) // 2,
    ),
)

MAX_IN_FLIGHT = (
    MAX_WORKERS
    *
    2
)

MIP_REL_GAP = 1e-9

SOLVER_OPTIONS = {
    "disp":
        False,

    "presolve":
        True,

    "mip_rel_gap":
        MIP_REL_GAP,
}

FEASIBILITY_TOLERANCE = 1e-5


# ============================================================
# 6. REQUIRED INPUT COLUMNS
# ============================================================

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

PRICE_COLUMNS = [
    "target_rt_lmp",
    "forecast_seasonal24",
    "forecast_linear_regression",
    "forecast_random_forest",
    "forecast_xgboost",
    "forecast_lightgbm",
]

READ_COLUMNS = (
    METADATA_COLUMNS
    +
    PRICE_COLUMNS
)


# ============================================================
# 7. MILP VARIABLE INDEXING
# ============================================================

#
# Variables for each hour t = 0,...,23:
#
#   c_t   = grid charging power, MW
#   d_t   = grid discharging power, MW
#   s_t   = end-of-hour SOC, MWh
#   u_t   = binary charging-mode indicator
#
# Total:
#
#   24 charge
#   24 discharge
#   24 SOC
#   24 binary mode
#
#   = 96 variables
#

N = HOURS_PER_BLOCK

CHARGE_START = 0

DISCHARGE_START = (
    CHARGE_START
    +
    N
)

SOC_START = (
    DISCHARGE_START
    +
    N
)

MODE_START = (
    SOC_START
    +
    N
)

N_VARIABLES = (
    MODE_START
    +
    N
)


def charge_idx(t):
    return CHARGE_START + t


def discharge_idx(t):
    return DISCHARGE_START + t


def soc_idx(t):
    return SOC_START + t


def mode_idx(t):
    return MODE_START + t


# ============================================================
# 8. BUILD STATIC MILP CONSTRAINTS
# ============================================================

def build_static_milp():

    rows = []
    lower = []
    upper = []

    # --------------------------------------------------------
    # SOC transition equations
    #
    # SOC_t =
    # SOC_(t-1)
    # + eta_c * charge_t
    # - discharge_t / eta_d
    # --------------------------------------------------------

    for t in range(N):

        row = {}

        row[
            soc_idx(t)
        ] = 1.0

        row[
            charge_idx(t)
        ] = (
            -ETA_CHARGE
            *
            INTERVAL_HOURS
        )

        row[
            discharge_idx(t)
        ] = (
            INTERVAL_HOURS
            /
            ETA_DISCHARGE
        )

        if t == 0:

            rhs = (
                INITIAL_SOC_MWH
            )

        else:

            row[
                soc_idx(t - 1)
            ] = -1.0

            rhs = 0.0

        rows.append(
            row
        )

        lower.append(
            rhs
        )

        upper.append(
            rhs
        )

    # --------------------------------------------------------
    # Terminal SOC equality
    # --------------------------------------------------------

    rows.append(
        {
            soc_idx(N - 1):
                1.0
        }
    )

    lower.append(
        TERMINAL_SOC_MWH
    )

    upper.append(
        TERMINAL_SOC_MWH
    )

    # --------------------------------------------------------
    # Mutually exclusive charging/discharging
    #
    # charge_t <= P * u_t
    #
    # discharge_t <= P * (1-u_t)
    #
    # or:
    #
    # charge_t - P*u_t <= 0
    #
    # discharge_t + P*u_t <= P
    # --------------------------------------------------------

    for t in range(N):

        rows.append(
            {
                charge_idx(t):
                    1.0,

                mode_idx(t):
                    -POWER_LIMIT_MW,
            }
        )

        lower.append(
            -np.inf
        )

        upper.append(
            0.0
        )

        rows.append(
            {
                discharge_idx(t):
                    1.0,

                mode_idx(t):
                    POWER_LIMIT_MW,
            }
        )

        lower.append(
            -np.inf
        )

        upper.append(
            POWER_LIMIT_MW
        )

    # --------------------------------------------------------
    # Sparse matrix assembly
    # --------------------------------------------------------

    row_indices = []
    col_indices = []
    data = []

    for r, mapping in enumerate(
        rows
    ):

        for c, value in mapping.items():

            row_indices.append(
                r
            )

            col_indices.append(
                c
            )

            data.append(
                value
            )

    matrix = sparse.csr_matrix(
        (
            data,
            (
                row_indices,
                col_indices,
            ),
        ),
        shape=(
            len(rows),
            N_VARIABLES,
        ),
        dtype=float,
    )

    constraints = LinearConstraint(
        matrix,
        np.asarray(
            lower,
            dtype=float,
        ),
        np.asarray(
            upper,
            dtype=float,
        ),
    )

    # --------------------------------------------------------
    # Variable bounds
    # --------------------------------------------------------

    lb = np.zeros(
        N_VARIABLES,
        dtype=float,
    )

    ub = np.full(
        N_VARIABLES,
        np.inf,
        dtype=float,
    )

    for t in range(N):

        ub[
            charge_idx(t)
        ] = (
            POWER_LIMIT_MW
        )

        ub[
            discharge_idx(t)
        ] = (
            POWER_LIMIT_MW
        )

        lb[
            soc_idx(t)
        ] = (
            MIN_SOC_MWH
        )

        ub[
            soc_idx(t)
        ] = (
            MAX_SOC_MWH
        )

        lb[
            mode_idx(t)
        ] = 0.0

        ub[
            mode_idx(t)
        ] = 1.0

    bounds = Bounds(
        lb,
        ub,
    )

    # --------------------------------------------------------
    # Integrality:
    #
    # only operating-mode variables are binary/integer.
    # --------------------------------------------------------

    integrality = np.zeros(
        N_VARIABLES,
        dtype=np.int8,
    )

    integrality[
        MODE_START:
        MODE_START + N
    ] = 1

    return (
        constraints,
        bounds,
        integrality,
    )


STATIC_CONSTRAINTS, STATIC_BOUNDS, STATIC_INTEGRALITY = (
    build_static_milp()
)


# ============================================================
# 9. SOLVE ONE 24-HOUR DISPATCH PROBLEM
# ============================================================

def solve_dispatch(
    decision_prices,
):

    decision_prices = np.asarray(
        decision_prices,
        dtype=float,
    )

    if (
        decision_prices.shape
        !=
        (N,)
    ):

        raise ValueError(
            "Decision price vector must contain exactly "
            f"{N} hourly prices."
        )

    if not np.isfinite(
        decision_prices
    ).all():

        raise ValueError(
            "Non-finite decision prices detected."
        )

    # --------------------------------------------------------
    # scipy.optimize.milp minimizes.
    #
    # Desired maximization:
    #
    #   sum_t price_t * (discharge_t - charge_t)
    #
    # Therefore minimized objective:
    #
    #   sum_t price_t * charge_t
    # - sum_t price_t * discharge_t
    # --------------------------------------------------------

    objective = np.zeros(
        N_VARIABLES,
        dtype=float,
    )

    for t in range(N):

        objective[
            charge_idx(t)
        ] = (
            decision_prices[t]
            *
            INTERVAL_HOURS
            +
            DEGRADATION_COST_PER_MWH
            *
            INTERVAL_HOURS
        )

        objective[
            discharge_idx(t)
        ] = (
            -decision_prices[t]
            *
            INTERVAL_HOURS
            +
            DEGRADATION_COST_PER_MWH
            *
            INTERVAL_HOURS
        )

    result = milp(
        c=objective,
        integrality=
            STATIC_INTEGRALITY,
        bounds=
            STATIC_BOUNDS,
        constraints=
            STATIC_CONSTRAINTS,
        options=
            SOLVER_OPTIONS,
    )

    if (
        not result.success
        or
        result.x is None
    ):

        raise RuntimeError(
            "MILP failed: "
            f"status={result.status}, "
            f"message={result.message}"
        )

    x = np.asarray(
        result.x,
        dtype=float,
    )

    charge = x[
        CHARGE_START:
        CHARGE_START + N
    ]

    discharge = x[
        DISCHARGE_START:
        DISCHARGE_START + N
    ]

    soc = x[
        SOC_START:
        SOC_START + N
    ]

    mode_raw = x[
        MODE_START:
        MODE_START + N
    ]

    # Clean tiny numerical noise.
    charge[
        np.abs(
            charge
        )
        <
        FEASIBILITY_TOLERANCE
    ] = 0.0

    discharge[
        np.abs(
            discharge
        )
        <
        FEASIBILITY_TOLERANCE
    ] = 0.0

    mode = np.rint(
        mode_raw
    ).astype(int)

    # --------------------------------------------------------
    # Solution audit
    # --------------------------------------------------------

    if (
        charge.min()
        <
        -FEASIBILITY_TOLERANCE
        or
        charge.max()
        >
        POWER_LIMIT_MW
        +
        FEASIBILITY_TOLERANCE
    ):

        raise RuntimeError(
            "Charge-power bound violation."
        )

    if (
        discharge.min()
        <
        -FEASIBILITY_TOLERANCE
        or
        discharge.max()
        >
        POWER_LIMIT_MW
        +
        FEASIBILITY_TOLERANCE
    ):

        raise RuntimeError(
            "Discharge-power bound violation."
        )

    if (
        soc.min()
        <
        MIN_SOC_MWH
        -
        FEASIBILITY_TOLERANCE
        or
        soc.max()
        >
        MAX_SOC_MWH
        +
        FEASIBILITY_TOLERANCE
    ):

        raise RuntimeError(
            "SOC bound violation."
        )

    if (
        abs(
            soc[-1]
            -
            TERMINAL_SOC_MWH
        )
        >
        FEASIBILITY_TOLERANCE
    ):

        raise RuntimeError(
            "Terminal SOC violation."
        )

    simultaneous = (
        (charge > FEASIBILITY_TOLERANCE)
        &
        (discharge > FEASIBILITY_TOLERANCE)
    )

    if simultaneous.any():

        raise RuntimeError(
            "Simultaneous charge/discharge detected."
        )

    forecast_objective_profit = float(
        np.sum(
            decision_prices
            *
            (
                discharge
                -
                charge
            )
            *
            INTERVAL_HOURS
        )
        -
        DEGRADATION_COST_PER_MWH
        *
        np.sum(
            charge
            +
            discharge
        )
        *
        INTERVAL_HOURS
    )

    return {
        "charge":
            charge,

        "discharge":
            discharge,

        "soc":
            soc,

        "mode":
            mode,

        "forecast_objective_profit":
            forecast_objective_profit,

        "solver_status":
            int(
                result.status
            ),

        "solver_message":
            str(
                result.message
            ),
    }


# ============================================================
# 10. VALIDATE EXISTING NODE OUTPUT
# ============================================================

def node_output_paths(
    pnode_id,
):

    tag = str(
        int(
            pnode_id
        )
    )

    hourly_file = (
        HOURLY_NODE_DIR
        / f"pnode_{tag}.parquet"
    )

    daily_file = (
        DAILY_NODE_DIR
        / f"pnode_{tag}.parquet"
    )

    return (
        hourly_file,
        daily_file,
    )


def existing_node_output_is_valid(
    pnode_id,
):

    hourly_file, daily_file = (
        node_output_paths(
            pnode_id
        )
    )

    if (
        not hourly_file.exists()
        or
        not daily_file.exists()
    ):

        return False

    try:

        daily_check = pd.read_parquet(
            daily_file,
            columns=[
                "model",
                "forecast_block_id",
            ],
            engine="pyarrow",
        )

        hourly_check = pd.read_parquet(
            hourly_file,
            columns=[
                "model",
                "forecast_block_id",
                "forecast_horizon_hour",
            ],
            engine="pyarrow",
        )

    except Exception:

        return False

    expected_daily_rows = (
        EXPECTED_COMPLETE_BLOCKS
        *
        len(
            LOCKED_MODELS
        )
    )

    expected_hourly_rows = (
        expected_daily_rows
        *
        HOURS_PER_BLOCK
    )

    if (
        len(
            daily_check
        )
        !=
        expected_daily_rows
    ):

        return False

    if (
        len(
            hourly_check
        )
        !=
        expected_hourly_rows
    ):

        return False

    if (
        daily_check[
            "model"
        ]
        .nunique()
        !=
        len(
            LOCKED_MODELS
        )
    ):

        return False

    if (
        daily_check[
            "forecast_block_id"
        ]
        .nunique()
        !=
        EXPECTED_COMPLETE_BLOCKS
    ):

        return False

    return True


# ============================================================
# 11. PROCESS ONE NODE
# ============================================================

def process_one_node(
    pnode_id,
    node_df,
):

    node_start = time.time()

    hourly_file, daily_file = (
        node_output_paths(
            pnode_id
        )
    )

    if existing_node_output_is_valid(
        pnode_id
    ):

        return {
            "pnode_id":
                int(
                    pnode_id
                ),

            "status":
                "SKIPPED_EXISTING",

            "daily_rows":
                EXPECTED_COMPLETE_BLOCKS
                *
                len(
                    LOCKED_MODELS
                ),

            "hourly_rows":
                EXPECTED_COMPLETE_BLOCKS
                *
                len(
                    LOCKED_MODELS
                )
                *
                HOURS_PER_BLOCK,

            "runtime_minutes":
                0.0,

            "error":
                "",
        }

    node_df = (
        node_df
        .sort_values(
            [
                "forecast_origin_utc",
                "forecast_horizon_hour",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    block_count = (
        node_df[
            "forecast_block_id"
        ]
        .nunique()
    )

    if (
        block_count
        !=
        EXPECTED_COMPLETE_BLOCKS
    ):

        raise ValueError(
            f"PNode {pnode_id}: "
            f"expected {EXPECTED_COMPLETE_BLOCKS} blocks, "
            f"found {block_count}."
        )

    hourly_records = []
    daily_records = []

    grouped = node_df.groupby(
        "forecast_block_id",
        sort=False,
        observed=True,
    )

    for (
        forecast_block_id,
        block_df,
    ) in grouped:

        block_df = (
            block_df
            .sort_values(
                "forecast_horizon_hour"
            )
            .reset_index(
                drop=True
            )
        )

        if (
            len(
                block_df
            )
            !=
            HOURS_PER_BLOCK
        ):

            raise ValueError(
                f"PNode {pnode_id}, "
                f"block {forecast_block_id}: "
                f"expected 24 hours."
            )

        horizons = (
            block_df[
                "forecast_horizon_hour"
            ]
            .to_numpy(
                dtype=int
            )
        )

        if not np.array_equal(
            horizons,
            np.arange(
                1,
                25,
                dtype=int,
            ),
        ):

            raise ValueError(
                f"PNode {pnode_id}, "
                f"block {forecast_block_id}: "
                f"invalid horizon sequence."
            )

        actual_prices = (
            block_df[
                "target_rt_lmp"
            ]
            .to_numpy(
                dtype=float
            )
        )

        if not np.isfinite(
            actual_prices
        ).all():

            raise ValueError(
                f"PNode {pnode_id}, "
                f"block {forecast_block_id}: "
                f"non-finite actual prices."
            )

        metadata = {
            "pnode_id":
                int(
                    pnode_id
                ),

            "pnode_name":
                block_df[
                    "pnode_name"
                ].iloc[0],

            "zone":
                block_df[
                    "zone"
                ].iloc[0],

            "sample_group":
                block_df[
                    "sample_group"
                ].iloc[0],

            "selection_role":
                block_df[
                    "selection_role"
                ].iloc[0],

            "forecast_block_id":
                forecast_block_id,

            "forecast_origin_utc":
                block_df[
                    "forecast_origin_utc"
                ].iloc[0],

            "block_start_utc":
                block_df[
                    "datetime_beginning_utc"
                ].iloc[0],

            "block_end_utc":
                block_df[
                    "datetime_beginning_utc"
                ].iloc[-1],
        }

        for model_name in LOCKED_MODELS:

            decision_column = (
                FORECAST_COLUMN_MAP[
                    model_name
                ]
            )

            decision_prices = (
                block_df[
                    decision_column
                ]
                .to_numpy(
                    dtype=float
                )
            )

            solution = solve_dispatch(
                decision_prices
            )

            charge = solution[
                "charge"
            ]

            discharge = solution[
                "discharge"
            ]

            soc = solution[
                "soc"
            ]

            mode = solution[
                "mode"
            ]

            realized_hourly_pnl = (
                actual_prices
                *
                (
                    discharge
                    -
                    charge
                )
                *
                INTERVAL_HOURS
                -
                DEGRADATION_COST_PER_MWH
                *
                (
                    charge
                    +
                    discharge
                )
                *
                INTERVAL_HOURS
            )

            forecast_hourly_objective_pnl = (
                decision_prices
                *
                (
                    discharge
                    -
                    charge
                )
                *
                INTERVAL_HOURS
                -
                DEGRADATION_COST_PER_MWH
                *
                (
                    charge
                    +
                    discharge
                )
                *
                INTERVAL_HOURS
            )

            realized_revenue = float(
                np.sum(
                    actual_prices
                    *
                    discharge
                    *
                    INTERVAL_HOURS
                )
            )

            realized_charge_cost = float(
                np.sum(
                    actual_prices
                    *
                    charge
                    *
                    INTERVAL_HOURS
                )
            )

            realized_profit = float(
                np.sum(
                    realized_hourly_pnl
                )
            )

            total_charge_grid_mwh = float(
                np.sum(
                    charge
                )
                *
                INTERVAL_HOURS
            )

            total_discharge_grid_mwh = float(
                np.sum(
                    discharge
                )
                *
                INTERVAL_HOURS
            )

            battery_discharge_mwh = float(
                np.sum(
                    discharge
                    /
                    ETA_DISCHARGE
                )
                *
                INTERVAL_HOURS
            )

            equivalent_full_cycles = (
                battery_discharge_mwh
                /
                ENERGY_CAPACITY_MWH
            )

            daily_records.append(
                {
                    **metadata,

                    "model":
                        model_name,

                    "decision_price_column":
                        decision_column,

                    "forecast_objective_profit":
                        solution[
                            "forecast_objective_profit"
                        ],

                    "realized_revenue":
                        realized_revenue,

                    "realized_charge_cost":
                        realized_charge_cost,

                    "realized_profit":
                        realized_profit,

                    "total_charge_grid_mwh":
                        total_charge_grid_mwh,

                    "total_discharge_grid_mwh":
                        total_discharge_grid_mwh,

                    "battery_discharge_mwh":
                        battery_discharge_mwh,

                    "equivalent_full_cycles":
                        equivalent_full_cycles,

                    "min_soc_mwh":
                        float(
                            np.min(
                                soc
                            )
                        ),

                    "max_soc_mwh":
                        float(
                            np.max(
                                soc
                            )
                        ),

                    "terminal_soc_mwh":
                        float(
                            soc[-1]
                        ),

                    "charge_hours":
                        int(
                            (
                                charge
                                >
                                FEASIBILITY_TOLERANCE
                            )
                            .sum()
                        ),

                    "discharge_hours":
                        int(
                            (
                                discharge
                                >
                                FEASIBILITY_TOLERANCE
                            )
                            .sum()
                        ),

                    "solver_status":
                        solution[
                            "solver_status"
                        ],
                }
            )

            for t in range(
                HOURS_PER_BLOCK
            ):

                hourly_records.append(
                    {
                        **metadata,

                        "model":
                            model_name,

                        "datetime_beginning_utc":
                            block_df[
                                "datetime_beginning_utc"
                            ].iloc[t],

                        "datetime_target_ept":
                            block_df[
                                "datetime_target_ept"
                            ].iloc[t],

                        "forecast_horizon_hour":
                            int(
                                block_df[
                                    "forecast_horizon_hour"
                                ].iloc[t]
                            ),

                        "decision_price":
                            float(
                                decision_prices[t]
                            ),

                        "actual_rt_lmp":
                            float(
                                actual_prices[t]
                            ),

                        "charge_mw":
                            float(
                                charge[t]
                            ),

                        "discharge_mw":
                            float(
                                discharge[t]
                            ),

                        "net_export_mw":
                            float(
                                discharge[t]
                                -
                                charge[t]
                            ),

                        "soc_end_mwh":
                            float(
                                soc[t]
                            ),

                        "charge_mode_binary":
                            int(
                                mode[t]
                            ),

                        "forecast_objective_hourly_pnl":
                            float(
                                forecast_hourly_objective_pnl[t]
                            ),

                        "realized_hourly_pnl":
                            float(
                                realized_hourly_pnl[t]
                            ),
                    }
                )

    daily_out = pd.DataFrame(
        daily_records
    )

    hourly_out = pd.DataFrame(
        hourly_records
    )

    expected_daily_rows = (
        EXPECTED_COMPLETE_BLOCKS
        *
        len(
            LOCKED_MODELS
        )
    )

    expected_hourly_rows = (
        expected_daily_rows
        *
        HOURS_PER_BLOCK
    )

    if (
        len(
            daily_out
        )
        !=
        expected_daily_rows
    ):

        raise RuntimeError(
            f"PNode {pnode_id}: "
            f"unexpected daily output row count."
        )

    if (
        len(
            hourly_out
        )
        !=
        expected_hourly_rows
    ):

        raise RuntimeError(
            f"PNode {pnode_id}: "
            f"unexpected hourly output row count."
        )

    # --------------------------------------------------------
    # Perfect-foresight internal consistency
    # --------------------------------------------------------

    pf = daily_out[
        daily_out[
            "model"
        ]
        ==
        "PerfectForesight"
    ]

    pf_gap = np.max(
        np.abs(
            pf[
                "forecast_objective_profit"
            ]
            -
            pf[
                "realized_profit"
            ]
        )
    )

    if (
        pf_gap
        >
        1e-5
    ):

        raise RuntimeError(
            f"PNode {pnode_id}: "
            f"PerfectForesight objective/realized "
            f"profit mismatch: {pf_gap}"
        )

    daily_out.to_parquet(
        daily_file,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    hourly_out.to_parquet(
        hourly_file,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    runtime_minutes = (
        time.time()
        -
        node_start
    ) / 60.0

    return {
        "pnode_id":
            int(
                pnode_id
            ),

        "status":
            "DONE",

        "daily_rows":
            len(
                daily_out
            ),

        "hourly_rows":
            len(
                hourly_out
            ),

        "runtime_minutes":
            runtime_minutes,

        "error":
            "",
    }


# ============================================================
# 12. FORMAL INPUT AUDIT
# ============================================================

def load_and_audit_input():

    if not PREDICTION_FILE.exists():

        raise FileNotFoundError(
            f"Missing consolidated prediction file:\n"
            f"{PREDICTION_FILE}\n\n"
            f"Run Step 34B first."
        )

    if not MODEL_LOCK_FILE.exists():

        raise FileNotFoundError(
            f"Missing model-lock file:\n"
            f"{MODEL_LOCK_FILE}\n\n"
            f"Run Step 34C first."
        )

    lock_df = pd.read_csv(
        MODEL_LOCK_FILE
    )

    locked_names = (
        lock_df[
            "model"
        ]
        .astype(str)
        .tolist()
    )

    if (
        locked_names
        !=
        LOCKED_MODELS
    ):

        raise ValueError(
            "Battery model-lock mismatch.\n"
            f"Expected: {LOCKED_MODELS}\n"
            f"Found:    {locked_names}"
        )

    print(
        "\nLoading formal 2026 prediction panel..."
    )

    df = pd.read_parquet(
        PREDICTION_FILE,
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

    # --------------------------------------------------------
    # COMPLETE 24-HOUR BLOCKS ONLY
    # --------------------------------------------------------

    df = df[
        df[
            "complete_24h_block"
        ]
        ==
        True
    ].copy()

    if (
        len(
            df
        )
        !=
        EXPECTED_TEST_ROWS
    ):

        raise ValueError(
            f"Formal battery sample has {len(df):,} rows; "
            f"expected {EXPECTED_TEST_ROWS:,}."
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
        EXPECTED_COMPLETE_BLOCKS
    ):

        raise ValueError(
            f"Expected {EXPECTED_COMPLETE_BLOCKS} "
            f"complete forecast blocks."
        )

    missing_price_cells = int(
        df[
            PRICE_COLUMNS
        ]
        .isna()
        .sum()
        .sum()
    )

    if (
        missing_price_cells
        !=
        0
    ):

        raise ValueError(
            f"Missing price cells: "
            f"{missing_price_cells}"
        )

    if not np.isfinite(
        df[
            PRICE_COLUMNS
        ]
        .to_numpy(
            dtype=float
        )
    ).all():

        raise ValueError(
            "Non-finite price values detected."
        )

    duplicate_rows = int(
        df.duplicated(
            subset=[
                "pnode_id",
                "datetime_beginning_utc",
            ]
        ).sum()
    )

    if (
        duplicate_rows
        !=
        0
    ):

        raise ValueError(
            f"Duplicate node-hours: "
            f"{duplicate_rows}"
        )

    block_sizes = (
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
        block_sizes
        ==
        HOURS_PER_BLOCK
    ).all():

        raise ValueError(
            "At least one node-block does not contain 24 hours."
        )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Nodes: "
        f"{df['pnode_id'].nunique():,}"
    )

    print(
        f"Complete 24h blocks: "
        f"{df['forecast_block_id'].nunique():,}"
    )

    print(
        f"Node-days: "
        f"{EXPECTED_NODE_DAYS:,}"
    )

    print(
        f"Dispatch strategies: "
        f"{len(LOCKED_MODELS)}"
    )

    print(
        f"Expected daily MILPs: "
        f"{EXPECTED_DAILY_CASES:,}"
    )

    return df


# ============================================================
# 13. PREFLIGHT
# ============================================================

def run_preflight(
    df,
):

    print(
        "\n========================================"
    )

    print(
        "STEP 35 PREFLIGHT"
    )

    print(
        "========================================"
    )

    first_node = (
        df[
            "pnode_id"
        ]
        .iloc[0]
    )

    node_df = df[
        df[
            "pnode_id"
        ]
        ==
        first_node
    ]

    first_block = (
        node_df[
            "forecast_block_id"
        ]
        .iloc[0]
    )

    block_df = (
        node_df[
            node_df[
                "forecast_block_id"
            ]
            ==
            first_block
        ]
        .sort_values(
            "forecast_horizon_hour"
        )
    )

    for model_name in LOCKED_MODELS:

        price_column = (
            FORECAST_COLUMN_MAP[
                model_name
            ]
        )

        prices = (
            block_df[
                price_column
            ]
            .to_numpy(
                dtype=float
            )
        )

        solution = solve_dispatch(
            prices
        )

        print(
            f"{model_name:24s} "
            f"objective="
            f"{solution['forecast_objective_profit']:,.2f}"
        )

    print(
        "\nPreflight PASS."
    )


# ============================================================
# 14. BATTERY SPECIFICATION OUTPUT
# ============================================================

def save_battery_specification():

    spec = pd.DataFrame(
        [
            {
                "parameter":
                    "energy_capacity_mwh",

                "value":
                    ENERGY_CAPACITY_MWH,

                "unit":
                    "MWh",
            },

            {
                "parameter":
                    "power_limit_mw",

                "value":
                    POWER_LIMIT_MW,

                "unit":
                    "MW",
            },

            {
                "parameter":
                    "duration_hours",

                "value":
                    (
                        ENERGY_CAPACITY_MWH
                        /
                        POWER_LIMIT_MW
                    ),

                "unit":
                    "hours",
            },

            {
                "parameter":
                    "round_trip_efficiency",

                "value":
                    ROUND_TRIP_EFFICIENCY,

                "unit":
                    "fraction",
            },

            {
                "parameter":
                    "charge_efficiency",

                "value":
                    ETA_CHARGE,

                "unit":
                    "fraction",
            },

            {
                "parameter":
                    "discharge_efficiency",

                "value":
                    ETA_DISCHARGE,

                "unit":
                    "fraction",
            },

            {
                "parameter":
                    "initial_soc_mwh",

                "value":
                    INITIAL_SOC_MWH,

                "unit":
                    "MWh",
            },

            {
                "parameter":
                    "terminal_soc_mwh",

                "value":
                    TERMINAL_SOC_MWH,

                "unit":
                    "MWh",
            },

            {
                "parameter":
                    "degradation_cost_per_mwh",

                "value":
                    DEGRADATION_COST_PER_MWH,

                "unit":
                    "$/MWh throughput",
            },

            {
                "parameter":
                    "interval_hours",

                "value":
                    INTERVAL_HOURS,

                "unit":
                    "hours",
            },
        ]
    )

    spec.to_csv(
        BATTERY_SPEC_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 15. RUN FORMAL NODE BATCH
# ============================================================

def run_formal_dispatch(
    df,
):

    print(
        "\n========================================"
    )

    print(
        "FORMAL 2026 BATTERY DISPATCH"
    )

    print(
        "========================================"
    )

    print(
        f"Workers: {MAX_WORKERS}"
    )

    all_node_ids = (
        df[
            "pnode_id"
        ]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    manifest_records = []

    pending = {}

    node_iterator = iter(
        all_node_ids
    )

    start_time = time.time()

    def submit_next(
        executor,
    ):

        try:

            node_id = next(
                node_iterator
            )

        except StopIteration:

            return False

        node_df = (
            df[
                df[
                    "pnode_id"
                ]
                ==
                node_id
            ]
            .copy()
        )

        future = executor.submit(
            process_one_node,
            node_id,
            node_df,
        )

        pending[
            future
        ] = node_id

        return True

    with ProcessPoolExecutor(
        max_workers=
            MAX_WORKERS
    ) as executor:

        for _ in range(
            min(
                MAX_IN_FLIGHT,
                len(
                    all_node_ids
                ),
            )
        ):

            if not submit_next(
                executor
            ):

                break

        completed_nodes = 0

        while pending:

            done, _ = wait(
                pending.keys(),
                return_when=
                    FIRST_COMPLETED,
            )

            for future in done:

                node_id = pending.pop(
                    future
                )

                try:

                    record = future.result()

                except Exception as exc:

                    record = {
                        "pnode_id":
                            int(
                                node_id
                            ),

                        "status":
                            "FAILED",

                        "daily_rows":
                            0,

                        "hourly_rows":
                            0,

                        "runtime_minutes":
                            np.nan,

                        "error":
                            (
                                f"{type(exc).__name__}: "
                                f"{exc}"
                            ),
                    }

                    manifest_records.append(
                        record
                    )

                    pd.DataFrame(
                        manifest_records
                    ).to_csv(
                        NODE_MANIFEST_FILE,
                        index=False,
                        encoding="utf-8-sig",
                    )

                    raise RuntimeError(
                        f"PNode {node_id} failed.\n"
                        f"{record['error']}"
                    ) from exc

                manifest_records.append(
                    record
                )

                completed_nodes += 1

                elapsed_minutes = (
                    time.time()
                    -
                    start_time
                ) / 60.0

                print(
                    f"[{completed_nodes:3d}/"
                    f"{len(all_node_ids):3d}] "
                    f"PNode {node_id} "
                    f"{record['status']} "
                    f"node_time="
                    f"{record['runtime_minutes']:.2f} min "
                    f"elapsed="
                    f"{elapsed_minutes:.2f} min"
                )

                pd.DataFrame(
                    manifest_records
                ).sort_values(
                    "pnode_id"
                ).to_csv(
                    NODE_MANIFEST_FILE,
                    index=False,
                    encoding="utf-8-sig",
                )

                submit_next(
                    executor
                )

    return pd.DataFrame(
        manifest_records
    )


# ============================================================
# 16. COMBINE DAILY OUTPUTS
# ============================================================

def combine_daily_outputs():

    daily_files = sorted(
        DAILY_NODE_DIR.glob(
            "pnode_*.parquet"
        )
    )

    if (
        len(
            daily_files
        )
        !=
        EXPECTED_NODES
    ):

        raise RuntimeError(
            f"Expected {EXPECTED_NODES} daily node files, "
            f"found {len(daily_files)}."
        )

    frames = []

    for file_path in daily_files:

        frames.append(
            pd.read_parquet(
                file_path,
                engine="pyarrow",
            )
        )

    daily = pd.concat(
        frames,
        ignore_index=True,
    )

    if (
        len(
            daily
        )
        !=
        EXPECTED_DAILY_CASES
    ):

        raise RuntimeError(
            f"Combined daily rows = {len(daily):,}; "
            f"expected {EXPECTED_DAILY_CASES:,}."
        )

    daily = (
        daily
        .sort_values(
            [
                "forecast_origin_utc",
                "pnode_id",
                "model",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    daily.to_parquet(
        DAILY_COMBINED_PARQUET,
        index=False,
        engine="pyarrow",
        compression="snappy",
    )

    daily.to_csv(
        DAILY_COMBINED_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    return daily


# ============================================================
# 17. FINAL AUDIT + SUMMARY
# ============================================================

def final_audit_and_summary(
    daily,
    manifest,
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
                        else "FAIL"
                    ),

                "detail":
                    detail,
            }
        )

    add_audit(
        "Node count",
        (
            daily[
                "pnode_id"
            ]
            .nunique()
            ==
            EXPECTED_NODES
        ),
        (
            f"{daily['pnode_id'].nunique()} "
            f"of {EXPECTED_NODES}"
        ),
    )

    add_audit(
        "Complete block count",
        (
            daily[
                "forecast_block_id"
            ]
            .nunique()
            ==
            EXPECTED_COMPLETE_BLOCKS
        ),
        (
            f"{daily['forecast_block_id'].nunique()} "
            f"of {EXPECTED_COMPLETE_BLOCKS}"
        ),
    )

    add_audit(
        "Locked strategy count",
        (
            daily[
                "model"
            ]
            .nunique()
            ==
            len(
                LOCKED_MODELS
            )
        ),
        (
            f"{daily['model'].nunique()} "
            f"of {len(LOCKED_MODELS)}"
        ),
    )

    add_audit(
        "Daily case count",
        (
            len(
                daily
            )
            ==
            EXPECTED_DAILY_CASES
        ),
        (
            f"{len(daily):,} "
            f"of {EXPECTED_DAILY_CASES:,}"
        ),
    )

    terminal_max_error = float(
        np.max(
            np.abs(
                daily[
                    "terminal_soc_mwh"
                ]
                -
                TERMINAL_SOC_MWH
            )
        )
    )

    add_audit(
        "Terminal SOC",
        (
            terminal_max_error
            <=
            FEASIBILITY_TOLERANCE
        ),
        (
            f"max error = "
            f"{terminal_max_error:.10f} MWh"
        ),
    )

    add_audit(
        "Minimum SOC",
        (
            daily[
                "min_soc_mwh"
            ]
            .min()
            >=
            MIN_SOC_MWH
            -
            FEASIBILITY_TOLERANCE
        ),
        (
            f"min = "
            f"{daily['min_soc_mwh'].min():.6f} MWh"
        ),
    )

    add_audit(
        "Maximum SOC",
        (
            daily[
                "max_soc_mwh"
            ]
            .max()
            <=
            MAX_SOC_MWH
            +
            FEASIBILITY_TOLERANCE
        ),
        (
            f"max = "
            f"{daily['max_soc_mwh'].max():.6f} MWh"
        ),
    )

    pf = daily[
        daily[
            "model"
        ]
        ==
        "PerfectForesight"
    ]

    pf_gap = float(
        np.max(
            np.abs(
                pf[
                    "forecast_objective_profit"
                ]
                -
                pf[
                    "realized_profit"
                ]
            )
        )
    )

    add_audit(
        "Perfect foresight objective equals realized profit",
        (
            pf_gap
            <=
            1e-5
        ),
        (
            f"max absolute difference = "
            f"${pf_gap:.8f}"
        ),
    )

    failed_nodes = (
        manifest[
            manifest[
                "status"
            ]
            ==
            "FAILED"
        ]
        if not manifest.empty
        else pd.DataFrame()
    )

    add_audit(
        "Node execution failures",
        failed_nodes.empty,
        (
            "0 failed nodes"
            if failed_nodes.empty
            else
            f"{len(failed_nodes)} failed nodes"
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
            "Final Step 35 audit failed. "
            "Inspect battery_dispatch_audit.csv."
        )

    model_summary = (
        daily
        .groupby(
            "model",
            as_index=False,
        )
        .agg(
            node_days=(
                "realized_profit",
                "size",
            ),

            mean_daily_realized_profit=(
                "realized_profit",
                "mean",
            ),

            median_daily_realized_profit=(
                "realized_profit",
                "median",
            ),

            total_realized_profit=(
                "realized_profit",
                "sum",
            ),

            mean_daily_forecast_objective_profit=(
                "forecast_objective_profit",
                "mean",
            ),

            total_charge_grid_mwh=(
                "total_charge_grid_mwh",
                "sum",
            ),

            total_discharge_grid_mwh=(
                "total_discharge_grid_mwh",
                "sum",
            ),

            mean_equivalent_full_cycles_per_day=(
                "equivalent_full_cycles",
                "mean",
            ),
        )
    )

    model_summary = (
        model_summary
        .sort_values(
            "total_realized_profit",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    model_summary.to_csv(
        MODEL_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    summary_text = f"""
STEP 35 — FORMAL BATTERY DISPATCH
=================================

Sample
------
Evaluation split: 2026 TEST
Scope: COMPLETE_24H_BLOCKS
Nodes: {EXPECTED_NODES}
Complete blocks: {EXPECTED_COMPLETE_BLOCKS}
Node-days: {EXPECTED_NODE_DAYS:,}
Strategies: {len(LOCKED_MODELS)}
Daily dispatch problems: {EXPECTED_DAILY_CASES:,}
Hourly dispatch rows: {EXPECTED_HOURLY_DISPATCH_ROWS:,}

Battery
-------
Energy capacity: {ENERGY_CAPACITY_MWH:.1f} MWh
Power limit: {POWER_LIMIT_MW:.1f} MW
Duration: {ENERGY_CAPACITY_MWH / POWER_LIMIT_MW:.1f} hours
Round-trip efficiency: {ROUND_TRIP_EFFICIENCY:.2%}
Charge efficiency: {ETA_CHARGE:.6f}
Discharge efficiency: {ETA_DISCHARGE:.6f}
Initial SOC: {INITIAL_SOC_MWH:.1f} MWh
Terminal SOC: {TERMINAL_SOC_MWH:.1f} MWh
Degradation cost: ${DEGRADATION_COST_PER_MWH:.2f}/MWh throughput

Optimization
------------
MILP
Binary charge/discharge exclusivity
Decision prices: model forecasts
Settlement prices: realized RT LMP
Price taker: yes
Daily SOC reset: yes

Locked strategies
-----------------
{chr(10).join(LOCKED_MODELS)}

Economic-value metrics
----------------------
Economic Regret and VCR are NOT finalized in Step 35.
They are computed in Step 36 from these realized dispatch profits.

Model profit summary
--------------------
{model_summary.round(4).to_string(index=False)}
""".strip()

    RUN_SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    return (
        audit_df,
        model_summary,
    )


# ============================================================
# 18. MAIN
# ============================================================

def main():

    run_start = time.time()

    print(
        "========================================"
    )

    print(
        "STEP 35 — FORMAL BATTERY DISPATCH"
    )

    print(
        "========================================"
    )

    print(
        f"Energy capacity: "
        f"{ENERGY_CAPACITY_MWH:.1f} MWh"
    )

    print(
        f"Power limit: "
        f"{POWER_LIMIT_MW:.1f} MW"
    )

    print(
        f"RTE: "
        f"{ROUND_TRIP_EFFICIENCY:.1%}"
    )

    print(
        f"Initial / terminal SOC: "
        f"{INITIAL_SOC_MWH:.1f} / "
        f"{TERMINAL_SOC_MWH:.1f} MWh"
    )

    save_battery_specification()

    df = load_and_audit_input()

    run_preflight(
        df
    )

    manifest = run_formal_dispatch(
        df
    )

    print(
        "\nCombining daily node outputs..."
    )

    daily = combine_daily_outputs()

    audit_df, model_summary = (
        final_audit_and_summary(
            daily,
            manifest,
        )
    )

    total_minutes = (
        time.time()
        -
        run_start
    ) / 60.0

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
        "REALIZED PROFIT SUMMARY"
    )

    print(
        "========================================"
    )

    print(
        model_summary
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        f"\nTotal runtime: "
        f"{total_minutes:.2f} min"
    )

    print(
        "\n========================================"
    )

    print(
        "STEP 35 — COMPLETE"
    )

    print(
        "NEXT: STEP 36 — ECONOMIC REGRET & VCR"
    )

    print(
        "========================================"
    )


if __name__ == "__main__":

    main()
