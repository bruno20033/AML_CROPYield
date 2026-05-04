# Numbers for prose — audit trail

All numbers cited in the rewritten Results prose come from the
CSVs under `paper_tables/`. Source trails below.

## in-distribution (2000--2020)
- n_admin_year_predictions = **51,676** (dm_by_slice.csv `n_obs`)
- Maize:
  - TimesFM_simple            n=26,802  nRMSE=18.76%  MAPE=17.49%  MAE=1.226 t/ha  R²=0.552
  - AverageYieldModel         n=26,802  nRMSE=21.83%  MAPE=20.46%  MAE=1.576 t/ha  R²=0.393
  - SklearnRidgeYieldOnly     n=26,802  nRMSE=20.67%  MAPE=20.11%  MAE=1.377 t/ha  R²=0.456
  - SklearnRFYieldOnly        n=26,802  nRMSE=20.08%  MAPE=19.59%  MAE=1.336 t/ha  R²=0.487
  - XGBoostYieldOnly          n=26,802  nRMSE=20.23%  MAPE=19.70%  MAE=1.345 t/ha  R²=0.479
- Wheat:
  - TimesFM_simple            n=24,874  nRMSE=15.75%  MAPE=15.34%  MAE=0.591 t/ha  R²=0.865
  - AverageYieldModel         n=24,874  nRMSE=18.80%  MAPE=16.99%  MAE=0.733 t/ha  R²=0.808
  - SklearnRidgeYieldOnly     n=24,874  nRMSE=17.24%  MAPE=17.56%  MAE=0.642 t/ha  R²=0.838
  - SklearnRFYieldOnly        n=24,874  nRMSE=17.43%  MAPE=17.89%  MAE=0.653 t/ha  R²=0.835
  - XGBoostYieldOnly          n=24,874  nRMSE=17.68%  MAPE=18.18%  MAE=0.666 t/ha  R²=0.830

## data-release OOD (2021--2023)
- n_admin_year_predictions = **9,125** (dm_by_slice.csv `n_obs`)
- Maize:
  - TimesFM_simple            n= 5,524  nRMSE=16.49%  MAPE=16.15%  MAE=1.239 t/ha  R²=0.619
  - AverageYieldModel         n= 5,524  nRMSE=21.05%  MAPE=19.69%  MAE=1.770 t/ha  R²=0.379
  - SklearnRidgeYieldOnly     n= 5,524  nRMSE=16.72%  MAPE=17.23%  MAE=1.249 t/ha  R²=0.608
  - SklearnRFYieldOnly        n= 5,524  nRMSE=16.53%  MAPE=16.63%  MAE=1.237 t/ha  R²=0.617
  - XGBoostYieldOnly          n= 5,524  nRMSE=16.90%  MAPE=17.05%  MAE=1.270 t/ha  R²=0.600
- Wheat:
  - TimesFM_simple            n= 3,601  nRMSE=18.70%  MAPE=18.77%  MAE=0.667 t/ha  R²=0.765
  - AverageYieldModel         n= 3,601  nRMSE=20.89%  MAPE=20.19%  MAE=0.784 t/ha  R²=0.707
  - SklearnRidgeYieldOnly     n= 3,601  nRMSE=19.74%  MAPE=20.40%  MAE=0.681 t/ha  R²=0.738
  - SklearnRFYieldOnly        n= 3,601  nRMSE=19.84%  MAPE=20.82%  MAE=0.698 t/ha  R²=0.736
  - XGBoostYieldOnly          n= 3,601  nRMSE=20.02%  MAPE=20.95%  MAE=0.706 t/ha  R²=0.731

## strict post-cutoff OOD (2024)
- n_admin_year_predictions = **1,380** (dm_by_slice.csv `n_obs`)
- Maize:
  - TimesFM_simple            n= 1,302  nRMSE=18.85%  MAPE=20.07%  MAE=1.387 t/ha  R²=0.603
  - AverageYieldModel         n= 1,302  nRMSE=21.18%  MAPE=20.99%  MAE=1.775 t/ha  R²=0.499
  - SklearnRidgeYieldOnly     n= 1,302  nRMSE=19.62%  MAPE=21.47%  MAE=1.407 t/ha  R²=0.570
  - SklearnRFYieldOnly        n= 1,302  nRMSE=19.72%  MAPE=21.45%  MAE=1.425 t/ha  R²=0.566
  - XGBoostYieldOnly          n= 1,302  nRMSE=19.75%  MAPE=21.39%  MAE=1.413 t/ha  R²=0.565
- Wheat:
  - TimesFM_simple            n=    78  nRMSE=17.33%  MAPE=15.89%  MAE=0.687 t/ha  R²=0.729
  - AverageYieldModel         n=    78  nRMSE=26.68%  MAPE=23.40%  MAE=1.222 t/ha  R²=0.358
  - SklearnRidgeYieldOnly     n=    78  nRMSE=17.68%  MAPE=15.27%  MAE=0.728 t/ha  R²=0.718
  - SklearnRFYieldOnly        n=    78  nRMSE=18.63%  MAPE=16.72%  MAE=0.766 t/ha  R²=0.687
  - XGBoostYieldOnly          n=    78  nRMSE=19.30%  MAPE=18.17%  MAE=0.816 t/ha  R²=0.664

## Table C — DM win rates
- vs Baseline (AverageYieldModel): total=9/9, p<0.05=9/9
- vs ML (Ridge, RF, XGBoost): total=27/27, p<0.05=22/27
- Total: total=36/36, p<0.05=31/36

