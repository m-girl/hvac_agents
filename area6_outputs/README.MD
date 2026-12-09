# Area 6 - Data, Models and Evaluation (Mary Ann Mastri)

ITAI 2376 Deep Learning, Houston Community College, Group 2, section 14562
Team: Mary Ann Mastri, Luiz Paludo, Cesar Antonio Noriega Martinez
Main project repo: https://github.com/Luizpaludo/hvac-agents

An independent check of the anomaly detectors on the LBNL FDD single-duct AHU
dataset (DOI 10.25984/1881324).

## Run order (Google Colab)
1. area6_step1_data_check.ipynb - load 21 files, data dictionary, validation, fault visibility
2. area6_step2_isolation_forest.ipynb - occupied-hours 60-min windows, Isolation Forest, threshold tuning
3. area6_step3_autoencoder.ipynb - PyTorch autoencoder 30-64-32-8-32-64-30 (input size = number of features), comparison

## Method
- Occupied hours only (SYS_CTL), 60-minute windows, mean and std of each signal and residual
- Train on normal data (even weeks); tune thresholds on non-duplicate faulty files
- Held-out test files: coi_bias_2, oa_bias_2, coi_leakage_025, coi_stuck_050, damper_stuck_025
- 6 duplicate files (oa_bias x4 identical, coi_leakage x4 identical) kept out of tuning
- sp_err feature dropped: SA_SP is in Pa in the fault-free file but inWC in fault files

## Outputs (saved to Google Drive: MyDrive/hvac_data/area6_outputs)
data_dictionary.csv, file_inventory_and_visibility.csv, step2_window_features.csv,
step2_metrics.csv, step2_per_file_recall.csv, step2_threshold_grid.csv, step2_iforest.joblib,
step3_comparison.csv, step3_per_file_recall.csv, step3_threshold_grid.csv,
step3_learning_curve.png, step3_autoencoder.pt

## Limits
Data are simulated; no ground-truth fault column (file labels only); energy baseline in the main repo uses synthetic data.
