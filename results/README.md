# Results provenance

Original CSVs transcribe the saved notebook outputs. The reproduced subdirectory contains the new five-family run using the original selected hyperparameters, not a fresh tuning sweep. XGBoost was not available in the execution environment, so it was skipped. The original notebook retains its XGBoost results. Differences in grouped CV are documented in the README. Bootstrap intervals are newly computed from patient-level resampling.
