# Early Water Quality Signals Reveal the Temporal Structure of Effluent Predictability in Wastewater Treatment Plants

Analysis code and aggregate reference results for the 7000-record manuscript and Supporting Information. The repository does not contain monitoring records, individual predictions, GPS-X project files, hourly forcing, or model weights. The archived tables allow the reporting selections and published values to be checked without plant data. Recomputing the results requires authorized access to the inputs described in [METHODS.md](METHODS.md).

## Install and verify

Use Python 3.12 in a clean environment. The dependency file records the versions used for release checks. Select the appropriate PyTorch build for your hardware. Recurrent training can vary numerically across platforms and PyTorch builds.

```sh
python -m pip install -r requirements.txt
python forecast.py verify
python -m unittest discover
```

The first command after installation reconstructs the 24 bars and four display selections of Figure 1 from the 96 archived configuration summaries. The verification does not fit models or require plant data.

Do not upload the `runs/` directory, input workbooks, or Python caches. The directory is for locally generated outputs only. The default reporting command checks both generated panel CSV files for non-ASCII source labels before writing them.

Figure 2 is a diagnostic ablation: it compares matched Huber models with and without access to anoxic-zone measurements. The same development data and procedure were used in both arms. Ranking, predictor selection and hyperparameter tuning used development data only; the test period was used to evaluate the fitted models. The retrospective choice of the comparison shown in Figure 1 is a separate reporting step, documented in METHODS.md.

## Recompute with authorized inputs

The examples assume inputs are supplied privately. Keep all generated outputs inside `runs/` or otherwise outside the tracked repository; several commands write row-level predictions and intermediate data.

```sh
python forecast.py fit --task plant_a_tn_12h --input inputs/plant_a.xlsx --family Huber --arm restricted_target_history --mode direct --output runs/with_anoxic
python forecast.py fit --task plant_a_tn_12h --input inputs/plant_a.xlsx --family Huber --arm restricted_target_history --mode direct --withhold-anoxic --output runs/without_anoxic
python forecast.py fit --task plant_a_tn_12h --input inputs/plant_a.xlsx --family Huber --arm restricted_target_history --mode direct --fixed-deletion --output runs/fixed_deletion
```

The first example refits the archived configuration. The second removes all anoxic-derived channels before repeating ranking and selection. The third removes just the fitted model's anoxic predictors and refits without reselection. For the second example, replace `--withhold-anoxic` with `--archived-pool` to repeat elimination from the exact historical candidate pool, or with `--refit-without-anoxic` to refit the archived reselected predictor set and hyperparameters. The release check found that changing XGBoost versions can change the ranking; a fresh search is not a guarantee of the same selected configuration.

For Figure 1, choose the task, family, input arm and response mode. Add `--search` to rerun the cell's development search rather than refitting its archived configuration. Historical search strength is not uniform across all recurrent cells. The release checks do not rerun all 96 training paths.

```sh
python gpsx_exports.py calibration --export inputs/gpsx_export.xlsx --observed inputs/calibration_monitoring.xlsx --output runs/calibration.json
python gpsx_exports.py cross --export inputs/gpsx_export.xlsx --forcing inputs/cross_stage_forcing.xlsx --output runs/cross_input.csv
python cross_stage.py --observed inputs/plant_a.xlsx --simulation runs/cross_input.csv --output runs/cross_stage
python gpsx_exports.py s3 --export inputs/gpsx_export.xlsx --forcing inputs/simulation_forecast_forcing.xlsx --output runs/s3_input.csv
python simulation_scod.py runs/s3_input.csv runs/s3_scod
python simulation_tn.py runs/s3_input.csv runs/s3_tn
```

This release provides the numerical analyses, not the manuscript's Word layout or publication artwork. Figure 4 and Figure S4 are separate GPS-X experiments; the export analysis scripts do not rerun the simulator. See [METHODS.md](METHODS.md) for their evidence scope and configuration provenance.

The example workbook and worksheet names are neutral conventions, not original archive names. Rename worksheets in local copies to match the documented defaults or pass their local names with `--export-sheet` and `--sheet`. The two forcing inputs serve different analyses and should not be interchanged.
