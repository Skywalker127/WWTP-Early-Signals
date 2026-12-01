# Inputs, provenance and scope

## Input contract

| Input | Expected format and scope |
| --- | --- |
| Plant A forecasting and stage analysis | Final processed workbook, first sheet; retain source column headers for code lookup. Forecast tasks remove missing targets and use the first 7000 eligible records. Stage analysis uses the 7000-row common monitoring window in workbook order. |
| Plant B forecasting | Final processed workbook, first sheet; sort and deduplicate by `date_time` before selection, as in the archived run. The historic key `SS` is a source column identifier only and should not be interpreted as effluent suspended solids. |
| Calibration comparison | `calibration_monitoring.xlsx`, default worksheet `calibration_observations`. Compare the corresponding blocks at Excel rows 123 through 7122. See the calibration reference JSON for seasonal row blocks and check statistics. |
| GPS-X dynamic export | `gpsx_export.xlsx`, default worksheet `dynamic_output`. Skip the units row and use recorded output order, with data rows indexed from simulation hour 0. The analysis window is hours 120 through 7119 inclusive. |
| Cross-stage forcing | `cross_stage_forcing.xlsx`, default worksheet `hourly_forcing`. COD and TKN are joined to the export at integer hours after converting forcing time `t` from days. |
| Figure S3 forcing | `simulation_forecast_forcing.xlsx`, default worksheet `hourly_forcing`. Use the separately verified companion forcing for this analysis (nominal internal recycle 2×). The channel list in `reference/simulation_channels.json` is ordered. |

The input workbooks are not interchangeable. In particular, the calibration monitoring workbook is not the final forecasting workbook. The operational SCOD series for plant A already accounts for the estimated 4.8 mg COD/L particulate contribution; do not subtract it again. Table S1 and `reference/table_s1_changes.json` report the same 28 channels with recoverable numerical differences between matched retained versions, not missingness or confirmed anomaly rates. Records were matched by source sequence IDs and original timestamps for plant A and identical timestamps for plant B. The fixed SCOD conversion was applied before comparison and was not counted as a modification. Biological-inlet ammonia reconstruction was reported separately in Text S5.

## Figure 1 and Figure 2

| Task key | Plant and target | Horizon (h) | First test origin | Last test origin |
| --- | --- | ---: | ---: | ---: |
| plant_a_scod_8h | A, SCOD | 8 | 5600 | 6987 |
| plant_a_tn_12h | A, TN | 12 | 5600 | 6987 |
| plant_b_tn_4h | B, TN | 4 | 5239 | 6548 |
| plant_b_cod_12h | B, COD | 12 | 5234 | 6542 |

Indices are zero-based. Persistence is the observed target at the forecast origin. Predictor ranking, ablation reselection, hyperparameter tuning and recurrent checkpoint selection used only development data.

The study used test-period persistence to define comparable task difficulty retrospectively. For reporting only, Figure 1a displays the highest test R² within each task and model family across input arms and response modes. Figure 1b displays the smallest phase offset among configurations within 0.02 R² of the task maximum, with ties resolved by higher R². These rules determined which fitted configurations were displayed, not how they were trained. Figure 2 is a diagnostic ablation of the displayed Huber configuration. Both arms used the same development folds and search procedure, with all anoxic-zone predictors withheld before reranking in one arm.

The effective grid uses the archived internal-validation refit results and substitutes the two explicitly retuned restricted-history plant B COD recurrent cells. `protocol_full_sequence` identifies these two entries. Feature ranking uses only the first fold training prefix, with a 0.70/0.30 blend of XGBoost and absolute Pearson ranks. The initial pool contains 25 predictors. The restricted arm removes the current target and short or point history representations. Delta forecasts still add the current target when reconstructing concentrations.

Backward elimination uses development folds weighted 0.35 and 0.65 and penalizes their R² standard deviation. The 0.015 validation tolerance is distinct from the 0.02 reporting band. The final recurrent epoch is chosen on the last 20% of the pretest block, followed by refitting the entire pretest block. The operational final ensemble uses seeds 42, 43 and 44. The displayed Figure 2 comparison uses direct Huber regression and a matched all-anoxic reselection, with the fixed-deletion check reported separately.

Each complete 168-hour segment is searched over integer shifts from −24 to +24 h. The shift maximizing Pearson r is selected before taking its absolute value. Absolute shifts are averaged over complete blocks; they do not measure event-level warning time. The signed output from the code uses a positive sign for delayed predictions. Old internal grid code used the opposite sign convention before taking the absolute value.

## GPS-X and supplementary analysis

The retained GPS-X 8.01 model uses Mantis 3. The reactor volumes are 436, 1344 and 3966 m³ for anaerobic, anoxic and aerobic units. The aerobic volume fractions are 0.32, 0.18 and 0.50. See the manuscript SI for the remaining model settings, inferred influent fractions and forcing statistics. These scripts start from a GPS-X export; they do not recreate the proprietary dynamic model, rerun manual calibration, or claim independent validation. For nitrogen stage analysis, `snh57` is the simulated ammonia nitrogen state used to represent anoxic TN, consistent with the SI explanation.

- **Figure 3** reports calibration-window MAPE and seasonal medians, IQRs and counts. It is not an independent dynamic validation.
- **Figure 4** is an earlier steady-state OAT configuration. Each input was varied at the 5th, 25th, 50th, 75th and 95th percentiles, with the others at their medians and model parameters fixed. Responses over the interquartile range provided the central ranking. Recomputing that figure requires the original configuration and the exact perturbation response export. This release does not substitute a dynamic-export sensitivity analysis.
- **Figure 5, Tables S5/S7/S11 and Figure S1** use raw hourly lagged correlations, the EWMA/difference checks and the linear versus quadratic fits. Maximum Pearson r is searched over 0 to 36 h. A monitored peak below 0.20 uses the simulated peak delay as a display reference. Trend comparisons do not provide causal identification. The polynomial R² values describe the fit in the displayed standardized range and are not forecast R².
- **Figure S3** uses two development folds with boundaries 4200, 5600 and 6300; the remaining records define the final test region. SCOD evaluates 15 configurations; the selected model used one layer, 64 units, 8-hour lookback and 11 refit epochs. TN chooses a common lookback across the two development arms; the displayed no-anoxic model used one layer, 48 units, 24-hour lookback and 15 refit epochs, averaged across three seeds. Both targets use an 8-hour horizon. Figure S3 ranks are model-specific, with six permutation repeats and SHAP using the last 80 training sequences and the first 160 test sequences.
- **Figure S4** is a separate GPS-X input disturbance, not an estimate of HRT or a substitute for the Figure 5 lag analysis. It is documented in the SI.

Aggregate references are supplied for auditing; raw operational data access is subject to the data owner's permission. No redistribution license is asserted for the source workbooks, GPS-X project, or third-party datasets.
