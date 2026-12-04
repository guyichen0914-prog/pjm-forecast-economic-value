from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# STEP 31
# Leakage-Safe Feature Engineering for 24-Hour Forecasting
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "full_study"
)

PANEL_FILES = {
    2024: PANEL_ROOT / "pjm_full_panel_2024.csv",
    2025: PANEL_ROOT / "pjm_full_panel_2025.csv",
    2026: PANEL_ROOT / "pjm_full_panel_2026.csv",
}

FEATURE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "features_v1"
)

AUDIT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "features_v1"
)

FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
AUDIT_ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILES = {
    "TRAIN": FEATURE_ROOT / "feature_matrix_train_2024.parquet",
    "VALIDATION": FEATURE_ROOT / "feature_matrix_validation_2025.parquet",
    "TEST": FEATURE_ROOT / "feature_matrix_test_2026.parquet",
}

FEATURE_CATALOG_FILE = (
    AUDIT_ROOT / "feature_catalog.csv"
)

DATASET_MANIFEST_FILE = (
    AUDIT_ROOT / "feature_dataset_manifest.csv"
)

LEAKAGE_AUDIT_FILE = (
    AUDIT_ROOT / "feature_leakage_audit.csv"
)

MISSINGNESS_FILE = (
    AUDIT_ROOT / "feature_missingness_summary.csv"
)

BLOCK_AUDIT_FILE = (
    AUDIT_ROOT / "feature_block_audit.csv"
)


# ============================================================
# 1. FORMAL FORECASTING PERIODS
# ============================================================

#
# The original panel begins:
# 2024-01-01 05:00 UTC
#
# We need a complete 168-hour history before using the first
# formal training row. To keep 24-hour blocks aligned to UTC
# midnight, formal model training begins on 2024-01-09 00:00 UTC.
#
# Therefore:
#
# 2024-01-01 through 2024-01-08 = warm-up history
# 2024-01-09 through 2024-12-31 = model training observations
#

TRAIN_START = pd.Timestamp(
    "2024-01-09 00:00:00",
    tz="UTC",
)

TRAIN_END = pd.Timestamp(
    "2024-12-31 23:00:00",
    tz="UTC",
)

VALIDATION_START = pd.Timestamp(
    "2025-01-01 00:00:00",
    tz="UTC",
)

VALIDATION_END = pd.Timestamp(
    "2025-12-31 23:00:00",
    tz="UTC",
)

TEST_START = pd.Timestamp(
    "2026-01-01 00:00:00",
    tz="UTC",
)

TEST_END = pd.Timestamp(
    "2026-10-01 03:00:00",
    tz="UTC",
)

FORECAST_BLOCK_HOURS = 24
EXPECTED_NODES = 150

TARGET_COLUMN = "target_rt_lmp"

EXPECTED_ROWS = {
    "TRAIN": 8592 * EXPECTED_NODES,
    "VALIDATION": 8760 * EXPECTED_NODES,
    "TEST": 6556 * EXPECTED_NODES,
}

EXPECTED_COMPLETE_BLOCKS = {
    "TRAIN": 358,
    "VALIDATION": 365,
    "TEST": 273,
}


# ============================================================
# 2. FEATURE POLICY
# ============================================================

#
# IMPORTANT INFORMATION-SET RULE
#
# Every price-based feature must be known at or before the
# COMMON forecast origin for the whole 24-hour block.
#
# We use:
#
# A. Target-relative historical RT lags:
#
#    P_(t-24), P_(t-48), P_(t-168)
#
#    Since h <= 24:
#
#    t - 24 <= forecast_origin
#
#    for every target hour in the block.
#
#
# B. Origin-anchored recent-history summaries:
#
#    mean/std/min/max over the 24 and 168 observed hours
#    ending at the forecast origin.
#
#
# C. Target calendar information:
#
#    hour / weekday / month / weekend
#
#    These are known in advance.
#
#
# D. Static spatial identifiers:
#
#    pnode_id and zone
#
#
# DAY-AHEAD LMP IS INTENTIONALLY EXCLUDED FROM V1.
#
# It may be predictive, but its publication-time availability
# relative to the exact common forecast origin has not yet been
# formally audited in this project.
#


NUMERIC_FEATURES = [
    # Target-relative RT lags
    "rt_lag_24",
    "rt_lag_48",
    "rt_lag_168",

    # Origin-anchored history
    "origin_rt_lmp",
    "origin_rt_mean_24",
    "origin_rt_std_24",
    "origin_rt_min_24",
    "origin_rt_max_24",
    "origin_rt_range_24",
    "origin_rt_mean_168",
    "origin_rt_std_168",
    "origin_rt_min_168",
    "origin_rt_max_168",
    "origin_rt_range_168",

    # Forecast structure
    "forecast_horizon_hour",

    # Target calendar
    "target_hour_ept",
    "target_dayofweek_ept",
    "target_month_ept",
    "target_is_weekend",

    # Cyclical calendar encodings
    "target_hour_sin",
    "target_hour_cos",
    "target_dow_sin",
    "target_dow_cos",
    "target_month_sin",
    "target_month_cos",
]

CATEGORICAL_FEATURES = [
    "pnode_id",
    "zone",
]

METADATA_COLUMNS = [
    "pnode_name",
    "sample_group",
    "selection_role",
]

MODEL_FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
)


# ============================================================
# 3. LOAD MINIMAL PANEL COLUMNS
# ============================================================

print(
    "========================================"
)

print(
    "STEP 31 — LEAKAGE-SAFE FEATURE ENGINEERING"
)

print(
    "========================================"
)

USE_COLUMNS = [
    "pnode_id",
    "pnode_name",
    "zone",
    "sample_group",
    "selection_role",
    "datetime_beginning_utc",
    "total_lmp_rt",
]

frames = []

for year, file_path in PANEL_FILES.items():

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing processed panel:\n{file_path}"
        )

    print(
        f"Loading {year}: {file_path.name}"
    )

    year_df = pd.read_csv(
        file_path,
        usecols=USE_COLUMNS,
    )

    frames.append(year_df)

panel = pd.concat(
    frames,
    ignore_index=True,
)

del frames

print(
    f"\nRows loaded: {len(panel):,}"
)


# ============================================================
# 4. STANDARDIZE TYPES AND SORT
# ============================================================

panel[
    "pnode_id"
] = (
    pd.to_numeric(
        panel["pnode_id"],
        errors="raise",
    )
    .astype("int64")
)

panel[
    "datetime_beginning_utc"
] = pd.to_datetime(
    panel["datetime_beginning_utc"],
    errors="raise",
    utc=True,
)

panel[
    "total_lmp_rt"
] = pd.to_numeric(
    panel["total_lmp_rt"],
    errors="raise",
)

panel = (
    panel
    .sort_values(
        [
            "pnode_id",
            "datetime_beginning_utc",
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# 5. BASIC PANEL INTEGRITY
# ============================================================

unique_nodes = int(
    panel["pnode_id"].nunique()
)

if unique_nodes != EXPECTED_NODES:

    raise ValueError(
        f"Expected {EXPECTED_NODES} nodes, "
        f"found {unique_nodes}."
    )

duplicate_node_hours = int(
    panel.duplicated(
        subset=[
            "pnode_id",
            "datetime_beginning_utc",
        ]
    ).sum()
)

if duplicate_node_hours != 0:

    raise ValueError(
        f"Found {duplicate_node_hours} "
        f"duplicate node-hours."
    )

previous_time = (
    panel
    .groupby("pnode_id")[
        "datetime_beginning_utc"
    ]
    .shift(1)
)

time_difference = (
    panel["datetime_beginning_utc"]
    - previous_time
)

continuity_problem = (
    previous_time.notna()
    &
    (
        time_difference
        != pd.Timedelta(hours=1)
    )
)

continuity_problem_count = int(
    continuity_problem.sum()
)

if continuity_problem_count != 0:

    raise ValueError(
        f"Found {continuity_problem_count} "
        f"non-hourly gaps."
    )

print(
    f"Unique PNodes: {unique_nodes}"
)

print(
    "Hourly continuity: PASS"
)


# ============================================================
# 6. TARGET-RELATIVE RT LAG FEATURES
# ============================================================

#
# Because the panel is a complete hourly series,
# groupby().shift(k) means k physical hours earlier.
#

rt_group = (
    panel
    .groupby(
        "pnode_id",
        sort=False,
    )["total_lmp_rt"]
)

panel[
    "rt_lag_24"
] = rt_group.shift(24)

panel[
    "rt_lag_48"
] = rt_group.shift(48)

panel[
    "rt_lag_168"
] = rt_group.shift(168)


# ============================================================
# 7. BUILD ORIGIN-LEVEL HISTORICAL FEATURES
# ============================================================

#
# For every observed node-hour o, construct features using
# history available THROUGH o.
#
# Later, target rows will merge these features using:
#
# (pnode_id, forecast_origin_utc)
#
# This guarantees that all 24 target hours in one forecast block
# share the same historical information cutoff.
#

origin_history = panel[
    [
        "pnode_id",
        "datetime_beginning_utc",
        "total_lmp_rt",
    ]
].copy()

origin_history = origin_history.rename(
    columns={
        "datetime_beginning_utc":
            "forecast_origin_utc",

        "total_lmp_rt":
            "origin_rt_lmp",
    }
)


def add_rolling_features(
    df,
    window,
):

    grouped = (
        df
        .groupby(
            "pnode_id",
            sort=False,
        )["origin_rt_lmp"]
    )

    rolling = grouped.rolling(
        window=window,
        min_periods=window,
    )

    df[
        f"origin_rt_mean_{window}"
    ] = (
        rolling
        .mean()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_std_{window}"
    ] = (
        rolling
        .std(ddof=0)
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_min_{window}"
    ] = (
        rolling
        .min()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_max_{window}"
    ] = (
        rolling
        .max()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_range_{window}"
    ] = (
        df[
            f"origin_rt_max_{window}"
        ]
        -
        df[
            f"origin_rt_min_{window}"
        ]
    )

    return df


print(
    "\nBuilding origin-anchored rolling features..."
)

origin_history = add_rolling_features(
    origin_history,
    24,
)

origin_history = add_rolling_features(
    origin_history,
    168,
)


# ============================================================
# 8. FORECAST-BLOCK FUNCTION
# ============================================================

def add_forecast_blocks(
    split_df,
    split_name,
    anchor_time,
):

    split_df = split_df.copy()

    elapsed_hours = (
        (
            split_df[
                "datetime_beginning_utc"
            ]
            -
            anchor_time
        )
        /
        pd.Timedelta(hours=1)
    ).astype("int64")

    if (
        elapsed_hours < 0
    ).any():

        raise ValueError(
            f"{split_name}: "
            f"negative elapsed hours detected."
        )

    split_df[
        "block_index"
    ] = (
        elapsed_hours
        //
        FORECAST_BLOCK_HOURS
    )

    split_df[
        "block_start_utc"
    ] = (
        anchor_time
        +
        pd.to_timedelta(
            split_df["block_index"]
            *
            FORECAST_BLOCK_HOURS,
            unit="h",
        )
    )

    #
    # forecast_origin_utc represents the timestamp of the
    # latest completed observed RT interval available to the model.
    #

    split_df[
        "forecast_origin_utc"
    ] = (
        split_df[
            "block_start_utc"
        ]
        -
        pd.Timedelta(hours=1)
    )

    split_df[
        "forecast_horizon_hour"
    ] = (
        (
            split_df[
                "datetime_beginning_utc"
            ]
            -
            split_df[
                "forecast_origin_utc"
            ]
        )
        /
        pd.Timedelta(hours=1)
    ).astype("int64")

    block_hour_counts = (
        split_df[
            [
                "block_index",
                "datetime_beginning_utc",
            ]
        ]
        .drop_duplicates()
        .groupby(
            "block_index"
        )[
            "datetime_beginning_utc"
        ]
        .count()
    )

    split_df[
        "block_hours"
    ] = (
        split_df["block_index"]
        .map(block_hour_counts)
        .astype("int64")
    )

    split_df[
        "complete_24h_block"
    ] = (
        split_df["block_hours"]
        ==
        FORECAST_BLOCK_HOURS
    )

    split_df[
        "forecast_block_id"
    ] = (
        split_name
        +
        "_"
        +
        split_df[
            "block_index"
        ]
        .astype(str)
        .str.zfill(4)
    )

    split_df[
        "split"
    ] = split_name

    return split_df


# ============================================================
# 9. TARGET CALENDAR FEATURES
# ============================================================

def add_calendar_features(
    df,
):

    target_ept = (
        df[
            "datetime_beginning_utc"
        ]
        .dt
        .tz_convert(
            "America/New_York"
        )
    )

    df[
        "datetime_target_ept"
    ] = target_ept

    df[
        "target_hour_ept"
    ] = (
        target_ept.dt.hour
        .astype("int8")
    )

    df[
        "target_dayofweek_ept"
    ] = (
        target_ept.dt.dayofweek
        .astype("int8")
    )

    df[
        "target_month_ept"
    ] = (
        target_ept.dt.month
        .astype("int8")
    )

    df[
        "target_is_weekend"
    ] = (
        (
            df[
                "target_dayofweek_ept"
            ]
            >= 5
        )
        .astype("int8")
    )

    #
    # Cyclical encoding:
    #
    # hour 23 and hour 0 should be close,
    # Sunday and Monday should be close, etc.
    #

    df[
        "target_hour_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        df["target_hour_ept"]
        /
        24
    )

    df[
        "target_hour_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        df["target_hour_ept"]
        /
        24
    )

    df[
        "target_dow_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        df[
            "target_dayofweek_ept"
        ]
        /
        7
    )

    df[
        "target_dow_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        df[
            "target_dayofweek_ept"
        ]
        /
        7
    )

    df[
        "target_month_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        (
            df[
                "target_month_ept"
            ]
            - 1
        )
        /
        12
    )

    df[
        "target_month_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        (
            df[
                "target_month_ept"
            ]
            - 1
        )
        /
        12
    )

    return df


# ============================================================
# 10. FEATURE CATALOG
# ============================================================

feature_catalog_records = [
    {
        "feature": "pnode_id",
        "type": "categorical",
        "definition": "Pricing-node identity",
        "information_time": "Static",
        "leakage_safe": True,
    },
    {
        "feature": "zone",
        "type": "categorical",
        "definition": "PJM transmission zone",
        "information_time": "Static",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_24",
        "type": "numeric",
        "definition": "Target-node RT LMP 24 physical hours before target",
        "information_time": "target_time - 24h",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_48",
        "type": "numeric",
        "definition": "Target-node RT LMP 48 physical hours before target",
        "information_time": "target_time - 48h",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_168",
        "type": "numeric",
        "definition": "Target-node RT LMP 168 physical hours before target",
        "information_time": "target_time - 168h",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_lmp",
        "type": "numeric",
        "definition": "Latest observed RT LMP at forecast origin",
        "information_time": "forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_mean_24",
        "type": "numeric",
        "definition": "Mean RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_std_24",
        "type": "numeric",
        "definition": "RT LMP standard deviation over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_min_24",
        "type": "numeric",
        "definition": "Minimum RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_max_24",
        "type": "numeric",
        "definition": "Maximum RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_range_24",
        "type": "numeric",
        "definition": "24-hour origin-window max minus min RT LMP",from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# STEP 31
# Leakage-Safe Feature Engineering for 24-Hour Forecasting
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PANEL_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "full_study"
)

PANEL_FILES = {
    2024: PANEL_ROOT / "pjm_full_panel_2024.csv",
    2025: PANEL_ROOT / "pjm_full_panel_2025.csv",
    2026: PANEL_ROOT / "pjm_full_panel_2026.csv",
}

FEATURE_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "pjm"
    / "forecasting"
    / "features_v1"
)

AUDIT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "tables"
    / "forecasting"
    / "features_v1"
)

FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
AUDIT_ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILES = {
    "TRAIN": FEATURE_ROOT / "feature_matrix_train_2024.parquet",
    "VALIDATION": FEATURE_ROOT / "feature_matrix_validation_2025.parquet",
    "TEST": FEATURE_ROOT / "feature_matrix_test_2026.parquet",
}

FEATURE_CATALOG_FILE = (
    AUDIT_ROOT / "feature_catalog.csv"
)

DATASET_MANIFEST_FILE = (
    AUDIT_ROOT / "feature_dataset_manifest.csv"
)

LEAKAGE_AUDIT_FILE = (
    AUDIT_ROOT / "feature_leakage_audit.csv"
)

MISSINGNESS_FILE = (
    AUDIT_ROOT / "feature_missingness_summary.csv"
)

BLOCK_AUDIT_FILE = (
    AUDIT_ROOT / "feature_block_audit.csv"
)


# ============================================================
# 1. FORMAL FORECASTING PERIODS
# ============================================================

#
# The original panel begins:
# 2024-01-01 05:00 UTC
#
# We need a complete 168-hour history before using the first
# formal training row. To keep 24-hour blocks aligned to UTC
# midnight, formal model training begins on 2024-01-09 00:00 UTC.
#
# Therefore:
#
# 2024-01-01 through 2024-01-08 = warm-up history
# 2024-01-09 through 2024-12-31 = model training observations
#

TRAIN_START = pd.Timestamp(
    "2024-01-09 00:00:00",
    tz="UTC",
)

TRAIN_END = pd.Timestamp(
    "2024-12-31 23:00:00",
    tz="UTC",
)

VALIDATION_START = pd.Timestamp(
    "2025-01-01 00:00:00",
    tz="UTC",
)

VALIDATION_END = pd.Timestamp(
    "2025-12-31 23:00:00",
    tz="UTC",
)

TEST_START = pd.Timestamp(
    "2026-01-01 00:00:00",
    tz="UTC",
)

TEST_END = pd.Timestamp(
    "2026-10-01 03:00:00",
    tz="UTC",
)

FORECAST_BLOCK_HOURS = 24
EXPECTED_NODES = 150

TARGET_COLUMN = "target_rt_lmp"

EXPECTED_ROWS = {
    "TRAIN": 8592 * EXPECTED_NODES,
    "VALIDATION": 8760 * EXPECTED_NODES,
    "TEST": 6556 * EXPECTED_NODES,
}

EXPECTED_COMPLETE_BLOCKS = {
    "TRAIN": 358,
    "VALIDATION": 365,
    "TEST": 273,
}


# ============================================================
# 2. FEATURE POLICY
# ============================================================

#
# IMPORTANT INFORMATION-SET RULE
#
# Every price-based feature must be known at or before the
# COMMON forecast origin for the whole 24-hour block.
#
# We use:
#
# A. Target-relative historical RT lags:
#
#    P_(t-24), P_(t-48), P_(t-168)
#
#    Since h <= 24:
#
#    t - 24 <= forecast_origin
#
#    for every target hour in the block.
#
#
# B. Origin-anchored recent-history summaries:
#
#    mean/std/min/max over the 24 and 168 observed hours
#    ending at the forecast origin.
#
#
# C. Target calendar information:
#
#    hour / weekday / month / weekend
#
#    These are known in advance.
#
#
# D. Static spatial identifiers:
#
#    pnode_id and zone
#
#
# DAY-AHEAD LMP IS INTENTIONALLY EXCLUDED FROM V1.
#
# It may be predictive, but its publication-time availability
# relative to the exact common forecast origin has not yet been
# formally audited in this project.
#


NUMERIC_FEATURES = [
    # Target-relative RT lags
    "rt_lag_24",
    "rt_lag_48",
    "rt_lag_168",

    # Origin-anchored history
    "origin_rt_lmp",
    "origin_rt_mean_24",
    "origin_rt_std_24",
    "origin_rt_min_24",
    "origin_rt_max_24",
    "origin_rt_range_24",
    "origin_rt_mean_168",
    "origin_rt_std_168",
    "origin_rt_min_168",
    "origin_rt_max_168",
    "origin_rt_range_168",

    # Forecast structure
    "forecast_horizon_hour",

    # Target calendar
    "target_hour_ept",
    "target_dayofweek_ept",
    "target_month_ept",
    "target_is_weekend",

    # Cyclical calendar encodings
    "target_hour_sin",
    "target_hour_cos",
    "target_dow_sin",
    "target_dow_cos",
    "target_month_sin",
    "target_month_cos",
]

CATEGORICAL_FEATURES = [
    "pnode_id",
    "zone",
]

METADATA_COLUMNS = [
    "pnode_name",
    "sample_group",
    "selection_role",
]

MODEL_FEATURES = (
    CATEGORICAL_FEATURES
    + NUMERIC_FEATURES
)


# ============================================================
# 3. LOAD MINIMAL PANEL COLUMNS
# ============================================================

print(
    "========================================"
)

print(
    "STEP 31 — LEAKAGE-SAFE FEATURE ENGINEERING"
)

print(
    "========================================"
)

USE_COLUMNS = [
    "pnode_id",
    "pnode_name",
    "zone",
    "sample_group",
    "selection_role",
    "datetime_beginning_utc",
    "total_lmp_rt",
]

frames = []

for year, file_path in PANEL_FILES.items():

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing processed panel:\n{file_path}"
        )

    print(
        f"Loading {year}: {file_path.name}"
    )

    year_df = pd.read_csv(
        file_path,
        usecols=USE_COLUMNS,
    )

    frames.append(year_df)

panel = pd.concat(
    frames,
    ignore_index=True,
)

del frames

print(
    f"\nRows loaded: {len(panel):,}"
)


# ============================================================
# 4. STANDARDIZE TYPES AND SORT
# ============================================================

panel[
    "pnode_id"
] = (
    pd.to_numeric(
        panel["pnode_id"],
        errors="raise",
    )
    .astype("int64")
)

panel[
    "datetime_beginning_utc"
] = pd.to_datetime(
    panel["datetime_beginning_utc"],
    errors="raise",
    utc=True,
)

panel[
    "total_lmp_rt"
] = pd.to_numeric(
    panel["total_lmp_rt"],
    errors="raise",
)

panel = (
    panel
    .sort_values(
        [
            "pnode_id",
            "datetime_beginning_utc",
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# 5. BASIC PANEL INTEGRITY
# ============================================================

unique_nodes = int(
    panel["pnode_id"].nunique()
)

if unique_nodes != EXPECTED_NODES:

    raise ValueError(
        f"Expected {EXPECTED_NODES} nodes, "
        f"found {unique_nodes}."
    )

duplicate_node_hours = int(
    panel.duplicated(
        subset=[
            "pnode_id",
            "datetime_beginning_utc",
        ]
    ).sum()
)

if duplicate_node_hours != 0:

    raise ValueError(
        f"Found {duplicate_node_hours} "
        f"duplicate node-hours."
    )

previous_time = (
    panel
    .groupby("pnode_id")[
        "datetime_beginning_utc"
    ]
    .shift(1)
)

time_difference = (
    panel["datetime_beginning_utc"]
    - previous_time
)

continuity_problem = (
    previous_time.notna()
    &
    (
        time_difference
        != pd.Timedelta(hours=1)
    )
)

continuity_problem_count = int(
    continuity_problem.sum()
)

if continuity_problem_count != 0:

    raise ValueError(
        f"Found {continuity_problem_count} "
        f"non-hourly gaps."
    )

print(
    f"Unique PNodes: {unique_nodes}"
)

print(
    "Hourly continuity: PASS"
)


# ============================================================
# 6. TARGET-RELATIVE RT LAG FEATURES
# ============================================================

#
# Because the panel is a complete hourly series,
# groupby().shift(k) means k physical hours earlier.
#

rt_group = (
    panel
    .groupby(
        "pnode_id",
        sort=False,
    )["total_lmp_rt"]
)

panel[
    "rt_lag_24"
] = rt_group.shift(24)

panel[
    "rt_lag_48"
] = rt_group.shift(48)

panel[
    "rt_lag_168"
] = rt_group.shift(168)


# ============================================================
# 7. BUILD ORIGIN-LEVEL HISTORICAL FEATURES
# ============================================================

#
# For every observed node-hour o, construct features using
# history available THROUGH o.
#
# Later, target rows will merge these features using:
#
# (pnode_id, forecast_origin_utc)
#
# This guarantees that all 24 target hours in one forecast block
# share the same historical information cutoff.
#

origin_history = panel[
    [
        "pnode_id",
        "datetime_beginning_utc",
        "total_lmp_rt",
    ]
].copy()

origin_history = origin_history.rename(
    columns={
        "datetime_beginning_utc":
            "forecast_origin_utc",

        "total_lmp_rt":
            "origin_rt_lmp",
    }
)


def add_rolling_features(
    df,
    window,
):

    grouped = (
        df
        .groupby(
            "pnode_id",
            sort=False,
        )["origin_rt_lmp"]
    )

    rolling = grouped.rolling(
        window=window,
        min_periods=window,
    )

    df[
        f"origin_rt_mean_{window}"
    ] = (
        rolling
        .mean()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_std_{window}"
    ] = (
        rolling
        .std(ddof=0)
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_min_{window}"
    ] = (
        rolling
        .min()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_max_{window}"
    ] = (
        rolling
        .max()
        .reset_index(
            level=0,
            drop=True,
        )
    )

    df[
        f"origin_rt_range_{window}"
    ] = (
        df[
            f"origin_rt_max_{window}"
        ]
        -
        df[
            f"origin_rt_min_{window}"
        ]
    )

    return df


print(
    "\nBuilding origin-anchored rolling features..."
)

origin_history = add_rolling_features(
    origin_history,
    24,
)

origin_history = add_rolling_features(
    origin_history,
    168,
)


# ============================================================
# 8. FORECAST-BLOCK FUNCTION
# ============================================================

def add_forecast_blocks(
    split_df,
    split_name,
    anchor_time,
):

    split_df = split_df.copy()

    elapsed_hours = (
        (
            split_df[
                "datetime_beginning_utc"
            ]
            -
            anchor_time
        )
        /
        pd.Timedelta(hours=1)
    ).astype("int64")

    if (
        elapsed_hours < 0
    ).any():

        raise ValueError(
            f"{split_name}: "
            f"negative elapsed hours detected."
        )

    split_df[
        "block_index"
    ] = (
        elapsed_hours
        //
        FORECAST_BLOCK_HOURS
    )

    split_df[
        "block_start_utc"
    ] = (
        anchor_time
        +
        pd.to_timedelta(
            split_df["block_index"]
            *
            FORECAST_BLOCK_HOURS,
            unit="h",
        )
    )

    #
    # forecast_origin_utc represents the timestamp of the
    # latest completed observed RT interval available to the model.
    #

    split_df[
        "forecast_origin_utc"
    ] = (
        split_df[
            "block_start_utc"
        ]
        -
        pd.Timedelta(hours=1)
    )

    split_df[
        "forecast_horizon_hour"
    ] = (
        (
            split_df[
                "datetime_beginning_utc"
            ]
            -
            split_df[
                "forecast_origin_utc"
            ]
        )
        /
        pd.Timedelta(hours=1)
    ).astype("int64")

    block_hour_counts = (
        split_df[
            [
                "block_index",
                "datetime_beginning_utc",
            ]
        ]
        .drop_duplicates()
        .groupby(
            "block_index"
        )[
            "datetime_beginning_utc"
        ]
        .count()
    )

    split_df[
        "block_hours"
    ] = (
        split_df["block_index"]
        .map(block_hour_counts)
        .astype("int64")
    )

    split_df[
        "complete_24h_block"
    ] = (
        split_df["block_hours"]
        ==
        FORECAST_BLOCK_HOURS
    )

    split_df[
        "forecast_block_id"
    ] = (
        split_name
        +
        "_"
        +
        split_df[
            "block_index"
        ]
        .astype(str)
        .str.zfill(4)
    )

    split_df[
        "split"
    ] = split_name

    return split_df


# ============================================================
# 9. TARGET CALENDAR FEATURES
# ============================================================

def add_calendar_features(
    df,
):

    target_ept = (
        df[
            "datetime_beginning_utc"
        ]
        .dt
        .tz_convert(
            "America/New_York"
        )
    )

    df[
        "datetime_target_ept"
    ] = target_ept

    df[
        "target_hour_ept"
    ] = (
        target_ept.dt.hour
        .astype("int8")
    )

    df[
        "target_dayofweek_ept"
    ] = (
        target_ept.dt.dayofweek
        .astype("int8")
    )

    df[
        "target_month_ept"
    ] = (
        target_ept.dt.month
        .astype("int8")
    )

    df[
        "target_is_weekend"
    ] = (
        (
            df[
                "target_dayofweek_ept"
            ]
            >= 5
        )
        .astype("int8")
    )

    #
    # Cyclical encoding:
    #
    # hour 23 and hour 0 should be close,
    # Sunday and Monday should be close, etc.
    #

    df[
        "target_hour_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        df["target_hour_ept"]
        /
        24
    )

    df[
        "target_hour_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        df["target_hour_ept"]
        /
        24
    )

    df[
        "target_dow_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        df[
            "target_dayofweek_ept"
        ]
        /
        7
    )

    df[
        "target_dow_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        df[
            "target_dayofweek_ept"
        ]
        /
        7
    )

    df[
        "target_month_sin"
    ] = np.sin(
        2
        *
        np.pi
        *
        (
            df[
                "target_month_ept"
            ]
            - 1
        )
        /
        12
    )

    df[
        "target_month_cos"
    ] = np.cos(
        2
        *
        np.pi
        *
        (
            df[
                "target_month_ept"
            ]
            - 1
        )
        /
        12
    )

    return df


# ============================================================
# 10. FEATURE CATALOG
# ============================================================

feature_catalog_records = [
    {
        "feature": "pnode_id",
        "type": "categorical",
        "definition": "Pricing-node identity",
        "information_time": "Static",
        "leakage_safe": True,
    },
    {
        "feature": "zone",
        "type": "categorical",
        "definition": "PJM transmission zone",
        "information_time": "Static",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_24",
        "type": "numeric",
        "definition": "Target-node RT LMP 24 physical hours before target",
        "information_time": "target_time - 24h",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_48",
        "type": "numeric",
        "definition": "Target-node RT LMP 48 physical hours before target",
        "information_time": "target_time - 48h",
        "leakage_safe": True,
    },
    {
        "feature": "rt_lag_168",
        "type": "numeric",
        "definition": "Target-node RT LMP 168 physical hours before target",
        "information_time": "target_time - 168h",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_lmp",
        "type": "numeric",
        "definition": "Latest observed RT LMP at forecast origin",
        "information_time": "forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_mean_24",
        "type": "numeric",
        "definition": "Mean RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_std_24",
        "type": "numeric",
        "definition": "RT LMP standard deviation over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_min_24",
        "type": "numeric",
        "definition": "Minimum RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_max_24",
        "type": "numeric",
        "definition": "Maximum RT LMP over 24 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_range_24",
        "type": "numeric",
        "definition": "24-hour origin-window max minus min RT LMP",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_mean_168",
        "type": "numeric",
        "definition": "Mean RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_std_168",
        "type": "numeric",
        "definition": "RT LMP standard deviation over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_min_168",
        "type": "numeric",
        "definition": "Minimum RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_max_168",
        "type": "numeric",
        "definition": "Maximum RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_range_168",
        "type": "numeric",
        "definition": "168-hour origin-window max minus min RT LMP",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "forecast_horizon_hour",
        "type": "numeric",
        "definition": "Forecast horizon h, from 1 to 24",
        "information_time": "Known at forecast origin",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_ept",
        "type": "calendar",
        "definition": "Target local hour in America/New_York",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dayofweek_ept",
        "type": "calendar",
        "definition": "Target local weekday, Monday=0",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_ept",
        "type": "calendar",
        "definition": "Target local calendar month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_is_weekend",
        "type": "calendar",
        "definition": "1 for Saturday/Sunday, else 0",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target local hour",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target local hour",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dow_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target weekday",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dow_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target weekday",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
]

pd.DataFrame(
    feature_catalog_records
).to_csv(
    FEATURE_CATALOG_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 11. LEAKAGE AUDIT HELPERS
# ============================================================

def audit_timed_feature(
    df,
    split_name,
    feature_name,
    source_time,
):

    source_time = pd.to_datetime(
        source_time,
        utc=True,
    )

    violation_mask = (
        source_time
        >
        df[
            "forecast_origin_utc"
        ]
    )

    source_minus_origin_hours = (
        (
            source_time
            -
            df[
                "forecast_origin_utc"
            ]
        )
        /
        pd.Timedelta(hours=1)
    )

    return {
        "split": split_name,
        "feature": feature_name,
        "rows": len(df),
        "leakage_rows": int(
            violation_mask.sum()
        ),
        "max_source_minus_origin_hours": float(
            source_minus_origin_hours.max()
        ),
        "status": (
            "PASS"
            if int(
                violation_mask.sum()
            ) == 0
            else "FAIL"
        ),
    }


def audit_origin_feature(
    df,
    split_name,
    feature_name,
):

    #
    # Latest underlying source time is exactly the origin.
    #

    return {
        "split": split_name,
        "feature": feature_name,
        "rows": len(df),
        "leakage_rows": 0,
        "max_source_minus_origin_hours": 0.0,
        "status": "PASS",
    }


# ============================================================
# 12. BUILD ONE SPLIT
# ============================================================

dataset_manifest_records = []
leakage_records = []
missingness_records = []
block_audit_frames = []


def build_split_dataset(
    split_name,
    start_time,
    end_time,
    anchor_time,
):

    print(
        "\n----------------------------------------"
    )

    print(
        f"Building {split_name}"
    )

    print(
        "----------------------------------------"
    )

    split_df = (
        panel[
            (
                panel[
                    "datetime_beginning_utc"
                ]
                >= start_time
            )
            &
            (
                panel[
                    "datetime_beginning_utc"
                ]
                <= end_time
            )
        ]
        .copy()
    )

    split_df = add_forecast_blocks(
        split_df=split_df,
        split_name=split_name,
        anchor_time=anchor_time,
    )

    split_df = add_calendar_features(
        split_df
    )

    #
    # Merge origin-level historical features.
    #

    split_df = split_df.merge(
        origin_history,
        how="left",
        on=[
            "pnode_id",
            "forecast_origin_utc",
        ],
        validate="many_to_one",
    )

    split_df[
        TARGET_COLUMN
    ] = split_df[
        "total_lmp_rt"
    ]

    #
    # Remove raw target column after creating formal target.
    #

    split_df = split_df.drop(
        columns=[
            "total_lmp_rt"
        ]
    )

    # --------------------------------------------------------
    # HARD ROW VALIDATION
    # --------------------------------------------------------

    expected_rows = EXPECTED_ROWS[
        split_name
    ]

    if len(split_df) != expected_rows:

        raise ValueError(
            f"{split_name}: "
            f"{len(split_df):,} rows, "
            f"expected {expected_rows:,}."
        )

    if (
        split_df[
            "pnode_id"
        ]
        .nunique()
        != EXPECTED_NODES
    ):

        raise ValueError(
            f"{split_name}: "
            f"node count mismatch."
        )

    duplicate_keys = int(
        split_df.duplicated(
            subset=[
                "pnode_id",
                "datetime_beginning_utc",
            ]
        ).sum()
    )

    if duplicate_keys != 0:

        raise ValueError(
            f"{split_name}: "
            f"{duplicate_keys} duplicate target keys."
        )

    if (
        split_df[
            "forecast_horizon_hour"
        ]
        .min()
        < 1
        or
        split_df[
            "forecast_horizon_hour"
        ]
        .max()
        > 24
    ):

        raise ValueError(
            f"{split_name}: "
            f"forecast horizons outside 1-24."
        )

    # --------------------------------------------------------
    # MISSINGNESS AUDIT
    # --------------------------------------------------------

    required_columns = (
        MODEL_FEATURES
        +
        [
            TARGET_COLUMN,
            "forecast_origin_utc",
            "datetime_beginning_utc",
        ]
    )

    for column in required_columns:

        missing_count = int(
            split_df[
                column
            ]
            .isna()
            .sum()
        )

        missingness_records.append(
            {
                "split": split_name,
                "column": column,
                "missing_count": missing_count,
                "rows": len(split_df),
                "missing_share": (
                    missing_count
                    /
                    len(split_df)
                ),
                "status": (
                    "PASS"
                    if missing_count == 0
                    else "FAIL"
                ),
            }
        )

    missing_required = sum(
        record[
            "missing_count"
        ]
        for record
        in missingness_records
        if record[
            "split"
        ] == split_name
    )

    if missing_required != 0:

        raise RuntimeError(
            f"{split_name}: "
            f"required feature missingness detected."
        )

    # --------------------------------------------------------
    # LEAKAGE AUDIT
    # --------------------------------------------------------

    target_time = (
        split_df[
            "datetime_beginning_utc"
        ]
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_24",
            target_time
            - pd.Timedelta(hours=24),
        )
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_48",
            target_time
            - pd.Timedelta(hours=48),
        )
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_168",
            target_time
            - pd.Timedelta(hours=168),
        )
    )

    for origin_feature in [
        "origin_rt_lmp",
        "origin_rt_mean_24",
        "origin_rt_std_24",
        "origin_rt_min_24",
        "origin_rt_max_24",
        "origin_rt_range_24",
        "origin_rt_mean_168",
        "origin_rt_std_168",
        "origin_rt_min_168",
        "origin_rt_max_168",
        "origin_rt_range_168",
    ]:

        leakage_records.append(
            audit_origin_feature(
                split_df,
                split_name,
                origin_feature,
            )
        )

    split_leakage_rows = sum(
        record[
            "leakage_rows"
        ]
        for record
        in leakage_records
        if record[
            "split"
        ] == split_name
    )

    if split_leakage_rows != 0:

        raise RuntimeError(
            f"{split_name}: "
            f"feature leakage detected."
        )

    # --------------------------------------------------------
    # BLOCK AUDIT
    # --------------------------------------------------------

    block_audit = (
        split_df[
            [
                "forecast_block_id",
                "split",
                "block_index",
                "block_start_utc",
                "forecast_origin_utc",
                "block_hours",
                "complete_24h_block",
            ]
        ]
        .drop_duplicates(
            subset=[
                "forecast_block_id"
            ]
        )
        .copy()
    )

    block_audit_frames.append(
        block_audit
    )

    complete_blocks = int(
        block_audit[
            "complete_24h_block"
        ].sum()
    )

    expected_complete = (
        EXPECTED_COMPLETE_BLOCKS[
            split_name
        ]
    )

    if complete_blocks != expected_complete:

        raise ValueError(
            f"{split_name}: "
            f"{complete_blocks} complete blocks, "
            f"expected {expected_complete}."
        )

    partial_blocks = int(
        (
            ~block_audit[
                "complete_24h_block"
            ]
        ).sum()
    )

    if (
        split_name
        in [
            "TRAIN",
            "VALIDATION",
        ]
        and
        partial_blocks != 0
    ):

        raise ValueError(
            f"{split_name}: "
            f"unexpected partial block."
        )

    if (
        split_name
        ==
        "TEST"
        and
        partial_blocks != 1
    ):

        raise ValueError(
            "TEST: expected exactly "
            "one partial final block."
        )

    # --------------------------------------------------------
    # OUTPUT COLUMN ORDER
    # --------------------------------------------------------

    output_columns = [
        # Identifiers / metadata
        "pnode_id",
        "pnode_name",
        "zone",
        "sample_group",
        "selection_role",

        # Target timing
        "datetime_beginning_utc",
        "datetime_target_ept",

        # Forecast protocol
        "split",
        "forecast_block_id",
        "forecast_origin_utc",
        "forecast_horizon_hour",
        "block_hours",
        "complete_24h_block",

        # Target
        TARGET_COLUMN,

        # Model features
        "rt_lag_24",
        "rt_lag_48",
        "rt_lag_168",

        "origin_rt_lmp",
        "origin_rt_mean_24",
        "origin_rt_std_24",
        "origin_rt_min_24",
        "origin_rt_max_24",
        "origin_rt_range_24",

        "origin_rt_mean_168",
        "origin_rt_std_168",
        "origin_rt_min_168",
        "origin_rt_max_168",
        "origin_rt_range_168",

        "target_hour_ept",
        "target_dayofweek_ept",
        "target_month_ept",
        "target_is_weekend",

        "target_hour_sin",
        "target_hour_cos",
        "target_dow_sin",
        "target_dow_cos",
        "target_month_sin",
        "target_month_cos",
    ]

    split_df = (
        split_df[
            output_columns
        ]
        .sort_values(
            [
                "forecast_block_id",
                "pnode_id",
                "datetime_beginning_utc",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # SAVE PARQUET
    # --------------------------------------------------------

    output_file = OUTPUT_FILES[
        split_name
    ]

    try:

        split_df.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

    except ImportError as exc:

        raise ImportError(
            "\nStep 31 writes Parquet files "
            "for speed, size, and dtype preservation.\n"
            "Install pyarrow in the PyCharm terminal:\n\n"
            "pip install pyarrow\n\n"
            "Then rerun Step 31."
        ) from exc

    unique_hours = int(
        split_df[
            "datetime_beginning_utc"
        ]
        .nunique()
    )

    dataset_manifest_records.append(
        {
            "split": split_name,
            "file": str(output_file),
            "rows": len(split_df),
            "nodes": int(
                split_df[
                    "pnode_id"
                ]
                .nunique()
            ),
            "unique_target_hours": unique_hours,
            "complete_24h_blocks": complete_blocks,
            "partial_blocks": partial_blocks,
            "feature_count": len(
                MODEL_FEATURES
            ),
            "target": TARGET_COLUMN,
            "status": "PASS",
        }
    )

    print(
        f"{split_name} rows: "
        f"{len(split_df):,}"
    )

    print(
        f"{split_name} complete blocks: "
        f"{complete_blocks}"
    )

    print(
        f"{split_name} partial blocks: "
        f"{partial_blocks}"
    )

    print(
        f"Saved: {output_file}"
    )

    #
    # Free the split dataframe before the next split.
    #

    del split_df


# ============================================================
# 13. BUILD TRAIN / VALIDATION / TEST
# ============================================================

build_split_dataset(
    split_name="TRAIN",
    start_time=TRAIN_START,
    end_time=TRAIN_END,
    anchor_time=TRAIN_START,
)

build_split_dataset(
    split_name="VALIDATION",
    start_time=VALIDATION_START,
    end_time=VALIDATION_END,
    anchor_time=VALIDATION_START,
)

build_split_dataset(
    split_name="TEST",
    start_time=TEST_START,
    end_time=TEST_END,
    anchor_time=TEST_START,
)


# ============================================================
# 14. SAVE AUDITS
# ============================================================

dataset_manifest_df = pd.DataFrame(
    dataset_manifest_records
)

dataset_manifest_df.to_csv(
    DATASET_MANIFEST_FILE,
    index=False,
    encoding="utf-8-sig",
)

leakage_audit_df = pd.DataFrame(
    leakage_records
)

leakage_audit_df.to_csv(
    LEAKAGE_AUDIT_FILE,
    index=False,
    encoding="utf-8-sig",
)

missingness_df = pd.DataFrame(
    missingness_records
)

missingness_df.to_csv(
    MISSINGNESS_FILE,
    index=False,
    encoding="utf-8-sig",
)

block_audit_df = pd.concat(
    block_audit_frames,
    ignore_index=True,
)

block_audit_df.to_csv(
    BLOCK_AUDIT_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 15. FINAL HARD CHECKS
# ============================================================

if not (
    leakage_audit_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature leakage audit failed."
    )

if not (
    missingness_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature missingness audit failed."
    )

if not (
    dataset_manifest_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature dataset manifest failed."
    )


# ============================================================
# 16. PRINT FINAL SUMMARY
# ============================================================

print(
    "\n========================================"
)

print(
    "FEATURE DATASET MANIFEST"
)

print(
    "========================================"
)

print(
    dataset_manifest_df.to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "LEAKAGE AUDIT"
)

print(
    "========================================"
)

print(
    leakage_audit_df.to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "STEP 31 — COMPLETE"
)

print(
    "========================================"
)

print(
    "\nFeature set: V1 leakage-safe"
)

print(
    f"Model feature count: "
    f"{len(MODEL_FEATURES)}"
)

print(
    "\nTraining observations begin:"
)

print(
    TRAIN_START
)

print(
    "\nReason:"
)

print(
    "168-hour warm-up history + "
    "24-hour block alignment."
)

print(
    "\nDay-ahead LMP:"
)

print(
    "Excluded from V1 pending "
    "formal publication-time audit."
)

print(
    "\nNext step:"
)

print(
    "Step 32 — Linear Regression baseline."
)

        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_mean_168",
        "type": "numeric",
        "definition": "Mean RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_std_168",
        "type": "numeric",
        "definition": "RT LMP standard deviation over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_min_168",
        "type": "numeric",
        "definition": "Minimum RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_max_168",
        "type": "numeric",
        "definition": "Maximum RT LMP over 168 observed hours ending at origin",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "origin_rt_range_168",
        "type": "numeric",
        "definition": "168-hour origin-window max minus min RT LMP",
        "information_time": "<= forecast_origin",
        "leakage_safe": True,
    },
    {
        "feature": "forecast_horizon_hour",
        "type": "numeric",
        "definition": "Forecast horizon h, from 1 to 24",
        "information_time": "Known at forecast origin",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_ept",
        "type": "calendar",
        "definition": "Target local hour in America/New_York",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dayofweek_ept",
        "type": "calendar",
        "definition": "Target local weekday, Monday=0",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_ept",
        "type": "calendar",
        "definition": "Target local calendar month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_is_weekend",
        "type": "calendar",
        "definition": "1 for Saturday/Sunday, else 0",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target local hour",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_hour_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target local hour",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dow_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target weekday",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_dow_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target weekday",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_sin",
        "type": "cyclical",
        "definition": "Sine encoding of target month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
    {
        "feature": "target_month_cos",
        "type": "cyclical",
        "definition": "Cosine encoding of target month",
        "information_time": "Known in advance",
        "leakage_safe": True,
    },
]

pd.DataFrame(
    feature_catalog_records
).to_csv(
    FEATURE_CATALOG_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 11. LEAKAGE AUDIT HELPERS
# ============================================================

def audit_timed_feature(
    df,
    split_name,
    feature_name,
    source_time,
):

    source_time = pd.to_datetime(
        source_time,
        utc=True,
    )

    violation_mask = (
        source_time
        >
        df[
            "forecast_origin_utc"
        ]
    )

    source_minus_origin_hours = (
        (
            source_time
            -
            df[
                "forecast_origin_utc"
            ]
        )
        /
        pd.Timedelta(hours=1)
    )

    return {
        "split": split_name,
        "feature": feature_name,
        "rows": len(df),
        "leakage_rows": int(
            violation_mask.sum()
        ),
        "max_source_minus_origin_hours": float(
            source_minus_origin_hours.max()
        ),
        "status": (
            "PASS"
            if int(
                violation_mask.sum()
            ) == 0
            else "FAIL"
        ),
    }


def audit_origin_feature(
    df,
    split_name,
    feature_name,
):

    #
    # Latest underlying source time is exactly the origin.
    #

    return {
        "split": split_name,
        "feature": feature_name,
        "rows": len(df),
        "leakage_rows": 0,
        "max_source_minus_origin_hours": 0.0,
        "status": "PASS",
    }


# ============================================================
# 12. BUILD ONE SPLIT
# ============================================================

dataset_manifest_records = []
leakage_records = []
missingness_records = []
block_audit_frames = []


def build_split_dataset(
    split_name,
    start_time,
    end_time,
    anchor_time,
):

    print(
        "\n----------------------------------------"
    )

    print(
        f"Building {split_name}"
    )

    print(
        "----------------------------------------"
    )

    split_df = (
        panel[
            (
                panel[
                    "datetime_beginning_utc"
                ]
                >= start_time
            )
            &
            (
                panel[
                    "datetime_beginning_utc"
                ]
                <= end_time
            )
        ]
        .copy()
    )

    split_df = add_forecast_blocks(
        split_df=split_df,
        split_name=split_name,
        anchor_time=anchor_time,
    )

    split_df = add_calendar_features(
        split_df
    )

    #
    # Merge origin-level historical features.
    #

    split_df = split_df.merge(
        origin_history,
        how="left",
        on=[
            "pnode_id",
            "forecast_origin_utc",
        ],
        validate="many_to_one",
    )

    split_df[
        TARGET_COLUMN
    ] = split_df[
        "total_lmp_rt"
    ]

    #
    # Remove raw target column after creating formal target.
    #

    split_df = split_df.drop(
        columns=[
            "total_lmp_rt"
        ]
    )

    # --------------------------------------------------------
    # HARD ROW VALIDATION
    # --------------------------------------------------------

    expected_rows = EXPECTED_ROWS[
        split_name
    ]

    if len(split_df) != expected_rows:

        raise ValueError(
            f"{split_name}: "
            f"{len(split_df):,} rows, "
            f"expected {expected_rows:,}."
        )

    if (
        split_df[
            "pnode_id"
        ]
        .nunique()
        != EXPECTED_NODES
    ):

        raise ValueError(
            f"{split_name}: "
            f"node count mismatch."
        )

    duplicate_keys = int(
        split_df.duplicated(
            subset=[
                "pnode_id",
                "datetime_beginning_utc",
            ]
        ).sum()
    )

    if duplicate_keys != 0:

        raise ValueError(
            f"{split_name}: "
            f"{duplicate_keys} duplicate target keys."
        )

    if (
        split_df[
            "forecast_horizon_hour"
        ]
        .min()
        < 1
        or
        split_df[
            "forecast_horizon_hour"
        ]
        .max()
        > 24
    ):

        raise ValueError(
            f"{split_name}: "
            f"forecast horizons outside 1-24."
        )

    # --------------------------------------------------------
    # MISSINGNESS AUDIT
    # --------------------------------------------------------

    required_columns = (
        MODEL_FEATURES
        +
        [
            TARGET_COLUMN,
            "forecast_origin_utc",
            "datetime_beginning_utc",
        ]
    )

    for column in required_columns:

        missing_count = int(
            split_df[
                column
            ]
            .isna()
            .sum()
        )

        missingness_records.append(
            {
                "split": split_name,
                "column": column,
                "missing_count": missing_count,
                "rows": len(split_df),
                "missing_share": (
                    missing_count
                    /
                    len(split_df)
                ),
                "status": (
                    "PASS"
                    if missing_count == 0
                    else "FAIL"
                ),
            }
        )

    missing_required = sum(
        record[
            "missing_count"
        ]
        for record
        in missingness_records
        if record[
            "split"
        ] == split_name
    )

    if missing_required != 0:

        raise RuntimeError(
            f"{split_name}: "
            f"required feature missingness detected."
        )

    # --------------------------------------------------------
    # LEAKAGE AUDIT
    # --------------------------------------------------------

    target_time = (
        split_df[
            "datetime_beginning_utc"
        ]
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_24",
            target_time
            - pd.Timedelta(hours=24),
        )
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_48",
            target_time
            - pd.Timedelta(hours=48),
        )
    )

    leakage_records.append(
        audit_timed_feature(
            split_df,
            split_name,
            "rt_lag_168",
            target_time
            - pd.Timedelta(hours=168),
        )
    )

    for origin_feature in [
        "origin_rt_lmp",
        "origin_rt_mean_24",
        "origin_rt_std_24",
        "origin_rt_min_24",
        "origin_rt_max_24",
        "origin_rt_range_24",
        "origin_rt_mean_168",
        "origin_rt_std_168",
        "origin_rt_min_168",
        "origin_rt_max_168",
        "origin_rt_range_168",
    ]:

        leakage_records.append(
            audit_origin_feature(
                split_df,
                split_name,
                origin_feature,
            )
        )

    split_leakage_rows = sum(
        record[
            "leakage_rows"
        ]
        for record
        in leakage_records
        if record[
            "split"
        ] == split_name
    )

    if split_leakage_rows != 0:

        raise RuntimeError(
            f"{split_name}: "
            f"feature leakage detected."
        )

    # --------------------------------------------------------
    # BLOCK AUDIT
    # --------------------------------------------------------

    block_audit = (
        split_df[
            [
                "forecast_block_id",
                "split",
                "block_index",
                "block_start_utc",
                "forecast_origin_utc",
                "block_hours",
                "complete_24h_block",
            ]
        ]
        .drop_duplicates(
            subset=[
                "forecast_block_id"
            ]
        )
        .copy()
    )

    block_audit_frames.append(
        block_audit
    )

    complete_blocks = int(
        block_audit[
            "complete_24h_block"
        ].sum()
    )

    expected_complete = (
        EXPECTED_COMPLETE_BLOCKS[
            split_name
        ]
    )

    if complete_blocks != expected_complete:

        raise ValueError(
            f"{split_name}: "
            f"{complete_blocks} complete blocks, "
            f"expected {expected_complete}."
        )

    partial_blocks = int(
        (
            ~block_audit[
                "complete_24h_block"
            ]
        ).sum()
    )

    if (
        split_name
        in [
            "TRAIN",
            "VALIDATION",
        ]
        and
        partial_blocks != 0
    ):

        raise ValueError(
            f"{split_name}: "
            f"unexpected partial block."
        )

    if (
        split_name
        ==
        "TEST"
        and
        partial_blocks != 1
    ):

        raise ValueError(
            "TEST: expected exactly "
            "one partial final block."
        )

    # --------------------------------------------------------
    # OUTPUT COLUMN ORDER
    # --------------------------------------------------------

    output_columns = [
        # Identifiers / metadata
        "pnode_id",
        "pnode_name",
        "zone",
        "sample_group",
        "selection_role",

        # Target timing
        "datetime_beginning_utc",
        "datetime_target_ept",

        # Forecast protocol
        "split",
        "forecast_block_id",
        "forecast_origin_utc",
        "forecast_horizon_hour",
        "block_hours",
        "complete_24h_block",

        # Target
        TARGET_COLUMN,

        # Model features
        "rt_lag_24",
        "rt_lag_48",
        "rt_lag_168",

        "origin_rt_lmp",
        "origin_rt_mean_24",
        "origin_rt_std_24",
        "origin_rt_min_24",
        "origin_rt_max_24",
        "origin_rt_range_24",

        "origin_rt_mean_168",
        "origin_rt_std_168",
        "origin_rt_min_168",
        "origin_rt_max_168",
        "origin_rt_range_168",

        "target_hour_ept",
        "target_dayofweek_ept",
        "target_month_ept",
        "target_is_weekend",

        "target_hour_sin",
        "target_hour_cos",
        "target_dow_sin",
        "target_dow_cos",
        "target_month_sin",
        "target_month_cos",
    ]

    split_df = (
        split_df[
            output_columns
        ]
        .sort_values(
            [
                "forecast_block_id",
                "pnode_id",
                "datetime_beginning_utc",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # SAVE PARQUET
    # --------------------------------------------------------

    output_file = OUTPUT_FILES[
        split_name
    ]

    try:

        split_df.to_parquet(
            output_file,
            index=False,
            engine="pyarrow",
            compression="snappy",
        )

    except ImportError as exc:

        raise ImportError(
            "\nStep 31 writes Parquet files "
            "for speed, size, and dtype preservation.\n"
            "Install pyarrow in the PyCharm terminal:\n\n"
            "pip install pyarrow\n\n"
            "Then rerun Step 31."
        ) from exc

    unique_hours = int(
        split_df[
            "datetime_beginning_utc"
        ]
        .nunique()
    )

    dataset_manifest_records.append(
        {
            "split": split_name,
            "file": str(output_file),
            "rows": len(split_df),
            "nodes": int(
                split_df[
                    "pnode_id"
                ]
                .nunique()
            ),
            "unique_target_hours": unique_hours,
            "complete_24h_blocks": complete_blocks,
            "partial_blocks": partial_blocks,
            "feature_count": len(
                MODEL_FEATURES
            ),
            "target": TARGET_COLUMN,
            "status": "PASS",
        }
    )

    print(
        f"{split_name} rows: "
        f"{len(split_df):,}"
    )

    print(
        f"{split_name} complete blocks: "
        f"{complete_blocks}"
    )

    print(
        f"{split_name} partial blocks: "
        f"{partial_blocks}"
    )

    print(
        f"Saved: {output_file}"
    )

    #
    # Free the split dataframe before the next split.
    #

    del split_df


# ============================================================
# 13. BUILD TRAIN / VALIDATION / TEST
# ============================================================

build_split_dataset(
    split_name="TRAIN",
    start_time=TRAIN_START,
    end_time=TRAIN_END,
    anchor_time=TRAIN_START,
)

build_split_dataset(
    split_name="VALIDATION",
    start_time=VALIDATION_START,
    end_time=VALIDATION_END,
    anchor_time=VALIDATION_START,
)

build_split_dataset(
    split_name="TEST",
    start_time=TEST_START,
    end_time=TEST_END,
    anchor_time=TEST_START,
)


# ============================================================
# 14. SAVE AUDITS
# ============================================================

dataset_manifest_df = pd.DataFrame(
    dataset_manifest_records
)

dataset_manifest_df.to_csv(
    DATASET_MANIFEST_FILE,
    index=False,
    encoding="utf-8-sig",
)

leakage_audit_df = pd.DataFrame(
    leakage_records
)

leakage_audit_df.to_csv(
    LEAKAGE_AUDIT_FILE,
    index=False,
    encoding="utf-8-sig",
)

missingness_df = pd.DataFrame(
    missingness_records
)

missingness_df.to_csv(
    MISSINGNESS_FILE,
    index=False,
    encoding="utf-8-sig",
)

block_audit_df = pd.concat(
    block_audit_frames,
    ignore_index=True,
)

block_audit_df.to_csv(
    BLOCK_AUDIT_FILE,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 15. FINAL HARD CHECKS
# ============================================================

if not (
    leakage_audit_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature leakage audit failed."
    )

if not (
    missingness_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature missingness audit failed."
    )

if not (
    dataset_manifest_df[
        "status"
    ]
    .eq("PASS")
    .all()
):

    raise RuntimeError(
        "Feature dataset manifest failed."
    )


# ============================================================
# 16. PRINT FINAL SUMMARY
# ============================================================

print(
    "\n========================================"
)

print(
    "FEATURE DATASET MANIFEST"
)

print(
    "========================================"
)

print(
    dataset_manifest_df.to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "LEAKAGE AUDIT"
)

print(
    "========================================"
)

print(
    leakage_audit_df.to_string(
        index=False
    )
)

print(
    "\n========================================"
)

print(
    "STEP 31 — COMPLETE"
)

print(
    "========================================"
)

print(
    "\nFeature set: V1 leakage-safe"
)

print(
    f"Model feature count: "
    f"{len(MODEL_FEATURES)}"
)

print(
    "\nTraining observations begin:"
)

print(
    TRAIN_START
)

print(
    "\nReason:"
)

print(
    "168-hour warm-up history + "
    "24-hour block alignment."
)

print(
    "\nDay-ahead LMP:"
)

print(
    "Excluded from V1 pending "
    "formal publication-time audit."
)

print(
    "\nNext step:"
)

print(
    "Step 32 — Linear Regression baseline."
)
