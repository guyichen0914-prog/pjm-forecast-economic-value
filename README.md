# Economic Value of Electricity Price Forecasts in PJM

How much is a more accurate electricity price forecast worth to a battery operator? This project compares forecast error with the simulated value of dispatch decisions across **150 PJM pricing nodes**. The historical panel contains **3,614,250 node-hours**, with **40,950 node-days** available for the battery backtest.

**XGBoost had the lowest test MAE. Random Forest produced the highest simulated battery-arbitrage profit**, capturing 52.4% of the perfect-foresight benchmark, generating 16.8% more simulated profit than Seasonal24, and finishing first at 128 of 150 nodes.

| Strategy | Test MAE ($/MWh) | Test RMSE ($/MWh) | Perfect-foresight value captured |
| --- | ---: | ---: | ---: |
| Random Forest | 35.69 | 116.42 | 52.38% |
| LightGBM | 34.64 | 122.40 | 49.44% |
| XGBoost | 34.51 | 120.93 | 49.37% |
| OLS | 37.56 | 115.63 | 49.07% |
| Seasonal24 | 42.03 | 136.08 | 44.84% |

The backtest evaluates each model with an identical 100 MWh / 25 MW battery at each node. The dispatch optimization uses forecast prices to schedule charging and discharging, then values that schedule at observed real-time prices. Perfect foresight uses the observed prices at both stages under the same modeled constraints. Aggregate value captured is total simulated strategy profit divided by total perfect-foresight profit across the sample.

## Study design

- **2024 training → 2025 validation → 2026 holdout.** Model selection used 2025 validation MAE. Forecasting models were locked before dispatch evaluation on the 2026 holdout.
- **Common operating conditions.** Each forecast strategy is evaluated over 273 complete 24-hour blocks at the same 150 nodes. Comparing models over those same node-days keeps the forecast and dispatch results aligned.
- **Decision metrics.** The evaluation measures simulated profit, economic regret relative to perfect foresight and value captured. OLS leads on test RMSE, which further illustrates how the ranking changes with the metric.

## Code and results

| Stage | Files |
| --- | --- |
| Build features from the historical panel | [Step 31](scripts/31_build_leakage_safe_feature_matrix.py) |
| Fit OLS, XGBoost, LightGBM and Random Forest | [Step 32](scripts/32_linear_regression_baseline.py), [Step 33](scripts/33_xgboost_forecasting.py), [Step 34A](scripts/34A_lightgbm_forecasting_updated.py), [Step 34B](scripts/34B_random_forest_forecasting.py) |
| Compare models and lock the evaluation set | [Step 34C](scripts/34C_forecast_model_comparison_and_lock_fixed.py) |
| Optimize and settle battery schedules | [Step 35](scripts/35_run_formal_battery_dispatch.py) |
| Measure regret and value captured | [Step 36](scripts/36_economic_regret_and_vcr.py) |

Results are available in the [forecast accuracy and economic value comparison](reports/forecast_accuracy_vs_economic_value.csv), [economic results](reports/economic_value_overall.csv) and [node-level win counts](reports/economic_value_model_node_win_summary.csv). The [panel integrity audit](reports/pjm_full_panel_integrity_summary.csv), [feature leakage audit](reports/feature_leakage_audit.csv) and [forecasting protocol](reports/forecasting_protocol.csv) document the sample and evaluation checks.

## Reproduction and scope

This package includes the pipeline from feature engineering through economic evaluation and the saved summary results. A full rerun requires the three prepared historical panel files under `data/processed/pjm/full_study/` and the original supporting inputs referenced in the scripts. Raw data, fitted model binaries and intermediate prediction files are outside this package. With the original input tree in place, install the Python dependencies from `requirements.txt` and run the scripts in the sequence above. The summary CSVs can be reviewed independently of the raw inputs.

The dollar results are simulated returns for standardized storage probes evaluated independently at each node. The study estimates price-taking dispatch value under its chosen battery constraints and sample.
