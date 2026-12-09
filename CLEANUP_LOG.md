# Cleanup log (Phase 2)

Branch: `cleanup/final-solution`. Tag `pre-cleanup` is the pre-move snapshot.
Backup: `C:\Users\iulii\Documents\Pet Projects\wind_energy_prediction\pre-cleanup-backup-2026-12-09\`.

Git rename detection may pair identical JSON files incorrectly in `git status`.
On-disk `run_name` fields in each experiment `evaluation.json` were checked and match the folder.

## Moved (git mv / recorded as rename)

| Original path | New path |
| --- | --- |
| `output/A/availability_correction_hist.png` | `experiments/E01_two_stage_lightgbm/A/availability_correction_hist.png` |
| `output/A/evaluation.json` | `experiments/E01_two_stage_lightgbm/A/evaluation.json` |
| `output/A/split_report.json` | `experiments/E01_two_stage_lightgbm/A/split_report.json` |
| `output/A/stage1_calibration_test.png` | `experiments/E01_two_stage_lightgbm/A/stage1_calibration_test.png` |
| `output/A/stage1_residual_by_ws_test.png` | `experiments/E01_two_stage_lightgbm/A/stage1_residual_by_ws_test.png` |
| `output/B/availability_correction_hist.png` | `experiments/E01_two_stage_lightgbm/B/availability_correction_hist.png` |
| `output/B/evaluation.json` | `experiments/E01_two_stage_lightgbm/B/evaluation.json` |
| `output/B/split_report.json` | `experiments/E01_two_stage_lightgbm/B/split_report.json` |
| `output/B/stage1_calibration_test.png` | `experiments/E01_two_stage_lightgbm/B/stage1_calibration_test.png` |
| `output/B/stage1_residual_by_ws_test.png` | `experiments/E01_two_stage_lightgbm/B/stage1_residual_by_ws_test.png` |
| `output/C/availability_correction_hist.png` | `experiments/E01_two_stage_lightgbm/C/availability_correction_hist.png` |
| `output/C/evaluation.json` | `experiments/E01_two_stage_lightgbm/C/evaluation.json` |
| `output/C/split_report.json` | `experiments/E01_two_stage_lightgbm/C/split_report.json` |
| `output/C/stage1_calibration_test.png` | `experiments/E01_two_stage_lightgbm/C/stage1_calibration_test.png` |
| `output/C/stage1_residual_by_ws_test.png` | `experiments/E01_two_stage_lightgbm/C/stage1_residual_by_ws_test.png` |
| `output/D/availability_correction_hist.png` | `experiments/E01_two_stage_lightgbm/D/availability_correction_hist.png` |
| `output/D/evaluation.json` | `experiments/E01_two_stage_lightgbm/D/evaluation.json` |
| `output/D/split_report.json` | `experiments/E01_two_stage_lightgbm/D/split_report.json` |
| `output/D/stage1_calibration_test.png` | `experiments/E01_two_stage_lightgbm/D/stage1_calibration_test.png` |
| `output/D/stage1_residual_by_ws_test.png` | `experiments/E01_two_stage_lightgbm/D/stage1_residual_by_ws_test.png` |
| `output/availability_correction_before_after.png` | `experiments/E01_two_stage_lightgbm/availability_correction_before_after.png` |
| `output/cap_ratio_comparison.json` | `experiments/E01_two_stage_lightgbm/cap_ratio_comparison.json` |
| `output/rated_power_and_ratio_fix.md` | `experiments/E01_two_stage_lightgbm/rated_power_and_ratio_fix.md` |
| `src/run_cap_ratio_experiments.py` | `experiments/E01_two_stage_lightgbm/run_cap_ratio_experiments.py` |
| `output/catboost_D/availability_correction_before_after.png` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/availability_correction_before_after.png` |
| `output/catboost_D/availability_correction_hist.png` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/availability_correction_hist.png` |
| `output/catboost_D/evaluation.json` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/evaluation.json` |
| `output/catboost_D/split_report.json` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/split_report.json` |
| `output/catboost_D/stage1_calibration_test.png` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/stage1_calibration_test.png` |
| `output/catboost_D/stage1_residual_by_ws_test.png` | `experiments/E02_E03_catboost_rmse_monotone/catboost_D/stage1_residual_by_ws_test.png` |
| `output/catboost_variant_d.md` | `experiments/E02_E03_catboost_rmse_monotone/catboost_variant_d.md` |
| `output/pipeline/availability_correction_hist.png` | `experiments/E04_catboost_quantile_stage1/pipeline/availability_correction_hist.png` |
| `output/pipeline/evaluation.json` | `experiments/E04_catboost_quantile_stage1/pipeline/evaluation.json` |
| `output/baseline_rmse_s1_quantile_s2/split_report.json` | `experiments/E04_catboost_quantile_stage1/pipeline/split_report.json` |
| `output/pipeline/stage1_calibration_test.png` | `experiments/E04_catboost_quantile_stage1/pipeline/stage1_calibration_test.png` |
| `output/pipeline/stage1_residual_by_ws_test.png` | `experiments/E04_catboost_quantile_stage1/pipeline/stage1_residual_by_ws_test.png` |
| `output/rmse_s1_quantile_s2/availability_correction_hist.png` | `experiments/E05_rmse_s1_quantile_s2/rmse_s1_quantile_s2/availability_correction_hist.png` |
| `output/rmse_s1_quantile_s2/evaluation.json` | `experiments/E05_rmse_s1_quantile_s2/rmse_s1_quantile_s2/evaluation.json` |
| `output/derate_classifier/split_report.json` | `experiments/E05_rmse_s1_quantile_s2/rmse_s1_quantile_s2/split_report.json` |
| `output/rmse_s1_quantile_s2/stage1_calibration_test.png` | `experiments/E05_rmse_s1_quantile_s2/rmse_s1_quantile_s2/stage1_calibration_test.png` |
| `output/rmse_s1_quantile_s2/stage1_residual_by_ws_test.png` | `experiments/E05_rmse_s1_quantile_s2/rmse_s1_quantile_s2/stage1_residual_by_ws_test.png` |
| `output/rmse_stage1_quantile_stage2.md` | `experiments/E05_rmse_s1_quantile_s2/rmse_stage1_quantile_stage2.md` |
| `output/baseline_rmse_s1_quantile_s2/availability_correction_hist.png` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/availability_correction_hist.png` |
| `output/baseline_rmse_s1_quantile_s2/evaluation.json` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/evaluation.json` |
| `output/baseline_rmse_s1_quantile_s2/inference_config.json` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/inference_config.json` |
| `output/baseline_rmse_s1_quantile_s2/model_report_stage2.json` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/model_report_stage2.json` |
| `output/gated_correction/split_report.json` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/split_report.json` |
| `output/baseline_rmse_s1_quantile_s2/stage1_calibration_test.png` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/stage1_calibration_test.png` |
| `output/baseline_rmse_s1_quantile_s2/stage1_residual_by_ws_test.png` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/stage1_residual_by_ws_test.png` |
| `output/baseline_rmse_s1_quantile_s2/stage1_residual_report.json` | `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/stage1_residual_report.json` |
| `output/four_step_improvement.md` | `experiments/E07_stop_derate_classifier/four_step_improvement.md` |
| `output/four_step_state.json` | `experiments/E07_stop_derate_classifier/four_step_state.json` |
| `output/part2_outage_prob/availability_correction_hist.png` | `experiments/E07_stop_derate_classifier/part2_outage_prob/availability_correction_hist.png` |
| `output/part2_outage_prob/evaluation.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/evaluation.json` |
| `output/part2_outage_prob/inference_config.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/inference_config.json` |
| `output/part2_outage_prob/model_report_stage2.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/model_report_stage2.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/prep/outage_classifier_report.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/outage_classifier_report.json` |
| `output/multiclass_outage_classifier/split_report.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/split_report.json` |
| `output/part2_outage_prob/stage1_calibration_test.png` | `experiments/E07_stop_derate_classifier/part2_outage_prob/stage1_calibration_test.png` |
| `output/part2_outage_prob/stage1_residual_by_ws_test.png` | `experiments/E07_stop_derate_classifier/part2_outage_prob/stage1_residual_by_ws_test.png` |
| `output/part1_rejected_restored_baseline/stage1_residual_report.json` | `experiments/E07_stop_derate_classifier/part2_outage_prob/stage1_residual_report.json` |
| `output/production_none/availability_correction_hist.png` | `experiments/E07_stop_derate_classifier/production_none/availability_correction_hist.png` |
| `output/derate_classifier/production_snapshot/results/evaluation.json` | `experiments/E07_stop_derate_classifier/production_none/evaluation.json` |
| `output/derate_classifier/production_snapshot/models/inference_config.json` | `experiments/E07_stop_derate_classifier/production_none/inference_config.json` |
| `output/derate_classifier/production_snapshot/prep/model_report_stage2.json` | `experiments/E07_stop_derate_classifier/production_none/model_report_stage2.json` |
| `output/part2_outage_prob/outage_classifier_report.json` | `experiments/E07_stop_derate_classifier/production_none/outage_classifier_report.json` |
| `output/part1_rejected_restored_baseline/split_report.json` | `experiments/E07_stop_derate_classifier/production_none/split_report.json` |
| `output/production_none/stage1_calibration_test.png` | `experiments/E07_stop_derate_classifier/production_none/stage1_calibration_test.png` |
| `output/production_none/stage1_residual_by_ws_test.png` | `experiments/E07_stop_derate_classifier/production_none/stage1_residual_by_ws_test.png` |
| `output/part1_s1_residual/stage1_residual_report.json` | `experiments/E07_stop_derate_classifier/production_none/stage1_residual_report.json` |
| `src/calibrate_stage1.py` | `experiments/E08_stage1_residual_calibration/calibrate_stage1.py` |
| `output/part1_rejected_restored_baseline/availability_correction_hist.png` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/availability_correction_hist.png` |
| `output/part1_rejected_restored_baseline/evaluation.json` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/evaluation.json` |
| `output/part1_rejected_restored_baseline/inference_config.json` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/inference_config.json` |
| `output/part1_rejected_restored_baseline/model_report_stage2.json` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/model_report_stage2.json` |
| `output/part2_outage_prob/split_report.json` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/split_report.json` |
| `output/part1_rejected_restored_baseline/stage1_calibration_test.png` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/stage1_calibration_test.png` |
| `output/part1_rejected_restored_baseline/stage1_residual_by_ws_test.png` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/stage1_residual_by_ws_test.png` |
| `output/part2_outage_prob/stage1_residual_report.json` | `experiments/E08_stage1_residual_calibration/part1_rejected_restored_baseline/stage1_residual_report.json` |
| `output/part1_s1_residual/availability_correction_hist.png` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/availability_correction_hist.png` |
| `output/part1_s1_residual/evaluation.json` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/evaluation.json` |
| `output/part1_s1_residual/inference_config.json` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/inference_config.json` |
| `output/part1_s1_residual/model_report_stage2.json` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/model_report_stage2.json` |
| `output/part1_s1_residual/split_report.json` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/split_report.json` |
| `output/part1_s1_residual/stage1_calibration_test.png` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/stage1_calibration_test.png` |
| `output/part1_s1_residual/stage1_residual_by_ws_test.png` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/stage1_residual_by_ws_test.png` |
| `output/part4_neso_full/stage1_residual_report.json` | `experiments/E08_stage1_residual_calibration/part1_s1_residual/stage1_residual_report.json` |
| `src/run_four_step_improvements.py` | `experiments/E08_stage1_residual_calibration/run_four_step_improvements.py` |
| `src/add_neso_demand.py` | `experiments/E09_neso_demand_features/add_neso_demand.py` |
| `output/neso_demand_merge_report.md` | `experiments/E09_neso_demand_features/neso_demand_merge_report.md` |
| `output/part4_neso_full/availability_correction_hist.png` | `experiments/E09_neso_demand_features/part4_neso_full/availability_correction_hist.png` |
| `output/part4_neso_full/evaluation.json` | `experiments/E09_neso_demand_features/part4_neso_full/evaluation.json` |
| `output/part4_neso_full/inference_config.json` | `experiments/E09_neso_demand_features/part4_neso_full/inference_config.json` |
| `output/part4_neso_full/model_report_stage2.json` | `experiments/E09_neso_demand_features/part4_neso_full/model_report_stage2.json` |
| `output/part4_neso_full/outage_classifier_report.json` | `experiments/E09_neso_demand_features/part4_neso_full/outage_classifier_report.json` |
| `output/part4_neso_full/split_report.json` | `experiments/E09_neso_demand_features/part4_neso_full/split_report.json` |
| `output/part4_neso_full/stage1_calibration_test.png` | `experiments/E09_neso_demand_features/part4_neso_full/stage1_calibration_test.png` |
| `output/part4_neso_full/stage1_residual_by_ws_test.png` | `experiments/E09_neso_demand_features/part4_neso_full/stage1_residual_by_ws_test.png` |
| `output/part4_neso_none/stage1_residual_report.json` | `experiments/E09_neso_demand_features/part4_neso_full/stage1_residual_report.json` |
| `output/part4_neso_none/availability_correction_hist.png` | `experiments/E09_neso_demand_features/part4_neso_none/availability_correction_hist.png` |
| `output/part4_neso_none/evaluation.json` | `experiments/E09_neso_demand_features/part4_neso_none/evaluation.json` |
| `output/part4_neso_none/inference_config.json` | `experiments/E09_neso_demand_features/part4_neso_none/inference_config.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/prep/model_report_stage2.json` | `experiments/E09_neso_demand_features/part4_neso_none/model_report_stage2.json` |
| `output/part4_neso_none/outage_classifier_report.json` | `experiments/E09_neso_demand_features/part4_neso_none/outage_classifier_report.json` |
| `output/part4_neso_none/split_report.json` | `experiments/E09_neso_demand_features/part4_neso_none/split_report.json` |
| `output/part4_neso_none/stage1_calibration_test.png` | `experiments/E09_neso_demand_features/part4_neso_none/stage1_calibration_test.png` |
| `output/part4_neso_none/stage1_residual_by_ws_test.png` | `experiments/E09_neso_demand_features/part4_neso_none/stage1_residual_by_ws_test.png` |
| `output/part4_neso_small/stage1_residual_report.json` | `experiments/E09_neso_demand_features/part4_neso_none/stage1_residual_report.json` |
| `output/part4_neso_small/availability_correction_hist.png` | `experiments/E09_neso_demand_features/part4_neso_small/availability_correction_hist.png` |
| `output/part4_neso_small/evaluation.json` | `experiments/E09_neso_demand_features/part4_neso_small/evaluation.json` |
| `output/part4_neso_small/inference_config.json` | `experiments/E09_neso_demand_features/part4_neso_small/inference_config.json` |
| `output/part4_neso_small/model_report_stage2.json` | `experiments/E09_neso_demand_features/part4_neso_small/model_report_stage2.json` |
| `output/part4_neso_small/outage_classifier_report.json` | `experiments/E09_neso_demand_features/part4_neso_small/outage_classifier_report.json` |
| `output/part4_neso_small/split_report.json` | `experiments/E09_neso_demand_features/part4_neso_small/split_report.json` |
| `output/part4_neso_small/stage1_calibration_test.png` | `experiments/E09_neso_demand_features/part4_neso_small/stage1_calibration_test.png` |
| `output/part4_neso_small/stage1_residual_by_ws_test.png` | `experiments/E09_neso_demand_features/part4_neso_small/stage1_residual_by_ws_test.png` |
| `output/production_none/stage1_residual_report.json` | `experiments/E09_neso_demand_features/part4_neso_small/stage1_residual_report.json` |
| `output/gated_correction/availability_correction_hist.png` | `experiments/E10_gated_stop_derate_correction/gated_correction/availability_correction_hist.png` |
| `output/gated_correction/decision.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/decision.json` |
| `output/gated_correction/evaluation.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/evaluation.json` |
| `output/gated_correction/features.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/features.json` |
| `models/gated_blend.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/gated_blend.json` |
| `output/gated_correction/gated_stage2_report.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/gated_stage2_report.json` |
| `output/gated_correction/gated_stop_derate_correction.md` | `experiments/E10_gated_stop_derate_correction/gated_correction/gated_stop_derate_correction.md` |
| `output/gated_correction/inference_config.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/inference_config.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/results/evaluation.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/production_snapshot/evaluation.json` |
| `output/gated_correction/production_snapshot/inference_config.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/production_snapshot/inference_config.json` |
| `output/gated_correction/production_snapshot/production_none_evaluation.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/production_snapshot/production_none_evaluation.json` |
| `output/gated_correction/production_snapshot/production_slices.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/production_snapshot/production_slices.json` |
| `output/pipeline/split_report.json` | `experiments/E10_gated_stop_derate_correction/gated_correction/split_report.json` |
| `output/gated_correction/stage1_calibration_test.png` | `experiments/E10_gated_stop_derate_correction/gated_correction/stage1_calibration_test.png` |
| `output/gated_correction/stage1_residual_by_ws_test.png` | `experiments/E10_gated_stop_derate_correction/gated_correction/stage1_residual_by_ws_test.png` |
| `output/gated_correction/stage2_correction_distribution_test.png` | `experiments/E10_gated_stop_derate_correction/gated_correction/stage2_correction_distribution_test.png` |
| `output/gated_correction/stopped_derated_mae_by_event.png` | `experiments/E10_gated_stop_derate_correction/gated_correction/stopped_derated_mae_by_event.png` |
| `src/gated_stage2.py` | `experiments/E10_gated_stop_derate_correction/gated_stage2.py` |
| `output/gated_stop_derate_correction.md` | `experiments/E10_gated_stop_derate_correction/gated_stop_derate_correction.md` |
| `src/run_gated_correction.py` | `experiments/E10_gated_stop_derate_correction/run_gated_correction.py` |
| `src/run_stage1_sample_weighting.py` | `experiments/E11_stage1_sample_weighting/run_stage1_sample_weighting.py` |
| `output/stage1_sample_weighting.md` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting.md` |
| `output/stage1_sample_weighting/availability_correction_hist.png` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/availability_correction_hist.png` |
| `output/stage1_sample_weighting/decision.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/decision.json` |
| `output/stage1_sample_weighting/evaluation.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/evaluation.json` |
| `output/stage1_sample_weighting/features.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/features.json` |
| `output/stage1_sample_weighting/inference_config.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/inference_config.json` |
| `output/stage1_sample_weighting/model_report_stage1.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/model_report_stage1.json` |
| `output/stage1_sample_weighting/model_report_stage2.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/model_report_stage2.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/inference_config.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/production_snapshot/models/inference_config.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/prep/model_report_stage1.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/production_snapshot/prep/model_report_stage1.json` |
| `output/multiclass_outage_classifier/production_snapshot/prep/model_report_stage2.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/production_snapshot/prep/model_report_stage2.json` |
| `output/derate_classifier/production_snapshot/production_none_inference.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/production_snapshot/production_none_inference.json` |
| `output/gated_correction/production_snapshot/evaluation.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/production_snapshot/results/evaluation.json` |
| `output/stage1_sample_weighting/split_report.json` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/split_report.json` |
| `output/stage1_sample_weighting/stage1_calibration_test.png` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/stage1_calibration_test.png` |
| `output/stage1_sample_weighting/stage1_residual_by_ws_test.png` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/stage1_residual_by_ws_test.png` |
| `output/stage1_sample_weighting/stage1_sample_weighting.md` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/stage1_sample_weighting.md` |
| `output/stage1_sample_weighting/stage2_correction_distribution_test.png` | `experiments/E11_stage1_sample_weighting/stage1_sample_weighting/stage2_correction_distribution_test.png` |
| `output/derate_classifier.md` | `experiments/E12_derate_classifier/derate_classifier.md` |
| `src/derate_classifier.py` | `experiments/E12_derate_classifier/derate_classifier.py` |
| `output/derate_classifier/availability_correction_hist.png` | `experiments/E12_derate_classifier/derate_classifier/availability_correction_hist.png` |
| `output/derate_classifier/comparison.json` | `experiments/E12_derate_classifier/derate_classifier/comparison.json` |
| `output/derate_classifier/decision.json` | `experiments/E12_derate_classifier/derate_classifier/decision.json` |
| `output/derate_classifier/derate_classifier.md` | `experiments/E12_derate_classifier/derate_classifier/derate_classifier.md` |
| `output/derate_classifier/derate_classifier_report.json` | `experiments/E12_derate_classifier/derate_classifier/derate_classifier_report.json` |
| `output/derate_classifier/evaluation.json` | `experiments/E12_derate_classifier/derate_classifier/evaluation.json` |
| `output/derate_classifier/features.json` | `experiments/E12_derate_classifier/derate_classifier/features.json` |
| `output/derate_classifier/inference_config.json` | `experiments/E12_derate_classifier/derate_classifier/inference_config.json` |
| `output/derate_classifier/model_report_stage2.json` | `experiments/E12_derate_classifier/derate_classifier/model_report_stage2.json` |
| `output/multiclass_outage_classifier/production_snapshot/models/inference_config.json` | `experiments/E12_derate_classifier/derate_classifier/production_snapshot/models/inference_config.json` |
| `output/part4_neso_none/model_report_stage2.json` | `experiments/E12_derate_classifier/derate_classifier/production_snapshot/prep/model_report_stage2.json` |
| `output/multiclass_outage_classifier/production_snapshot/production_none_inference.json` | `experiments/E12_derate_classifier/derate_classifier/production_snapshot/production_none_inference.json` |
| `output/derate_classifier/production_snapshot/production_slices.json` | `experiments/E12_derate_classifier/derate_classifier/production_snapshot/production_slices.json` |
| `output/multiclass_outage_classifier/production_snapshot/results/evaluation.json` | `experiments/E12_derate_classifier/derate_classifier/production_snapshot/results/evaluation.json` |
| `output/production_none/split_report.json` | `experiments/E12_derate_classifier/derate_classifier/split_report.json` |
| `output/derate_classifier/stage1_calibration_test.png` | `experiments/E12_derate_classifier/derate_classifier/stage1_calibration_test.png` |
| `output/derate_classifier/stage1_residual_by_ws_test.png` | `experiments/E12_derate_classifier/derate_classifier/stage1_residual_by_ws_test.png` |
| `output/derate_classifier/stage2_correction_distribution_test.png` | `experiments/E12_derate_classifier/derate_classifier/stage2_correction_distribution_test.png` |
| `output_derate_classifier.md` | `experiments/E12_derate_classifier/output_derate_classifier.md` |
| `src/run_derate_classifier.py` | `experiments/E12_derate_classifier/run_derate_classifier.py` |
| `output/multiclass_outage_classifier.md` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier.md` |
| `src/multiclass_outage_classifier.py` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier.py` |
| `output/multiclass_outage_classifier/availability_correction_hist.png` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/availability_correction_hist.png` |
| `output/multiclass_outage_classifier/comparison.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/comparison.json` |
| `output/multiclass_outage_classifier/decision.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/decision.json` |
| `output/multiclass_outage_classifier/evaluation.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/evaluation.json` |
| `output/multiclass_outage_classifier/features.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/features.json` |
| `output/multiclass_outage_classifier/inference_config.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/inference_config.json` |
| `output/multiclass_outage_classifier/model_report_stage2.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/model_report_stage2.json` |
| `output/multiclass_outage_classifier/multiclass_outage_classifier.md` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/multiclass_outage_classifier.md` |
| `output/multiclass_outage_classifier/multiclass_outage_classifier_report.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/multiclass_outage_classifier_report.json` |
| `output/production_none/inference_config.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/production_snapshot/models/inference_config.json` |
| `output/production_none/model_report_stage2.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/production_snapshot/prep/model_report_stage2.json` |
| `output/stage1_sample_weighting/production_snapshot/production_none_inference.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/production_snapshot/production_none_inference.json` |
| `output/multiclass_outage_classifier/production_snapshot/production_slices.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/production_snapshot/production_slices.json` |
| `output/production_none/evaluation.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/production_snapshot/results/evaluation.json` |
| `output/rmse_s1_quantile_s2/split_report.json` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/split_report.json` |
| `output/multiclass_outage_classifier/stage1_calibration_test.png` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/stage1_calibration_test.png` |
| `output/multiclass_outage_classifier/stage1_residual_by_ws_test.png` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/stage1_residual_by_ws_test.png` |
| `output/multiclass_outage_classifier/stage2_correction_distribution_test.png` | `experiments/E13_multiclass_original_split/multiclass_outage_classifier/stage2_correction_distribution_test.png` |
| `src/run_multiclass_outage_classifier.py` | `experiments/E13_multiclass_original_split/run_multiclass_outage_classifier.py` |
| `output/expanded_binary_baseline/availability_correction_hist.png` | `experiments/E14_expanded_training_window/expanded_binary_baseline/availability_correction_hist.png` |
| `output/expanded_binary_baseline/evaluation.json` | `experiments/E14_expanded_training_window/expanded_binary_baseline/evaluation.json` |
| `output/expanded_binary_baseline/split_report.json` | `experiments/E14_expanded_training_window/expanded_binary_baseline/split_report.json` |
| `output/expanded_binary_baseline/stage1_calibration_test.png` | `experiments/E14_expanded_training_window/expanded_binary_baseline/stage1_calibration_test.png` |
| `output/expanded_binary_baseline/stage1_residual_by_ws_test.png` | `experiments/E14_expanded_training_window/expanded_binary_baseline/stage1_residual_by_ws_test.png` |
| `output/expanded_binary_baseline/stage2_correction_distribution_test.png` | `experiments/E14_expanded_training_window/expanded_binary_baseline/stage2_correction_distribution_test.png` |
| `output/expanded_split_multiclass.md` | `experiments/E14_expanded_training_window/expanded_split_multiclass.md` |
| `output/expanded_split_multiclass/comparison.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/comparison.json` |
| `output/expanded_split_multiclass/decision.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/decision.json` |
| `output/expanded_split_multiclass/expanded_baseline/models/inference_config.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/models/inference_config.json` |
| `output/expanded_split_multiclass/expanded_baseline/prep/feature_report_stage1.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/prep/feature_report_stage1.json` |
| `output/expanded_split_multiclass/expanded_baseline/prep/model_report_stage1.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/prep/model_report_stage1.json` |
| `output/expanded_split_multiclass/expanded_baseline/prep/model_report_stage2.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/prep/model_report_stage2.json` |
| `output/expanded_split_multiclass/expanded_baseline/prep/outage_classifier_report.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/prep/outage_classifier_report.json` |
| `output/expanded_split_multiclass/expanded_baseline/results/evaluation.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/results/evaluation.json` |
| `output/expanded_split_multiclass/expanded_baseline/summary.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_baseline/summary.json` |
| `output/expanded_split_multiclass/expanded_split_multiclass.md` | `experiments/E14_expanded_training_window/expanded_split_multiclass/expanded_split_multiclass.md` |
| `output/stage1_sample_weighting/production_snapshot/models/inference_config.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/models/inference_config.json` |
| `output/expanded_split_multiclass/old_restricted_snapshot/prep/feature_report_stage1.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/prep/feature_report_stage1.json` |
| `output/stage1_sample_weighting/production_snapshot/prep/model_report_stage1.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/prep/model_report_stage1.json` |
| `output/stage1_sample_weighting/production_snapshot/prep/model_report_stage2.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/prep/model_report_stage2.json` |
| `output/production_none/outage_classifier_report.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/prep/outage_classifier_report.json` |
| `output/stage1_sample_weighting/production_snapshot/results/evaluation.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/old_restricted_snapshot/results/evaluation.json` |
| `output/expanded_split_multiclass/split_counts.json` | `experiments/E14_expanded_training_window/expanded_split_multiclass/split_counts.json` |
| `output_multiclass_outage_classifier.md` | `experiments/E14_expanded_training_window/output_multiclass_outage_classifier.md` |
| `output/expanded_multiclass/availability_correction_hist.png` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/availability_correction_hist.png` |
| `output/expanded_multiclass/evaluation.json` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/evaluation.json` |
| `output/expanded_multiclass/split_report.json` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/split_report.json` |
| `output/expanded_multiclass/stage1_calibration_test.png` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/stage1_calibration_test.png` |
| `output/expanded_multiclass/stage1_residual_by_ws_test.png` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/stage1_residual_by_ws_test.png` |
| `output/expanded_multiclass/stage2_correction_distribution_test.png` | `experiments/E15_multiclass_expanded_split/expanded_multiclass/stage2_correction_distribution_test.png` |
| `output/expanded_split_multiclass/multiclass/models/inference_config.json` | `experiments/E15_multiclass_expanded_split/multiclass/models/inference_config.json` |
| `output/expanded_split_multiclass/multiclass/multiclass_outage_classifier_report.json` | `experiments/E15_multiclass_expanded_split/multiclass/multiclass_outage_classifier_report.json` |
| `output/expanded_split_multiclass/multiclass/prep/feature_report_stage1.json` | `experiments/E15_multiclass_expanded_split/multiclass/prep/feature_report_stage1.json` |
| `output/expanded_split_multiclass/multiclass/prep/model_report_stage1.json` | `experiments/E15_multiclass_expanded_split/multiclass/prep/model_report_stage1.json` |
| `output/expanded_split_multiclass/multiclass/prep/model_report_stage2.json` | `experiments/E15_multiclass_expanded_split/multiclass/prep/model_report_stage2.json` |
| `output/expanded_split_multiclass/multiclass/prep/outage_classifier_report.json` | `experiments/E15_multiclass_expanded_split/multiclass/prep/outage_classifier_report.json` |
| `output/expanded_split_multiclass/multiclass/results/evaluation.json` | `experiments/E15_multiclass_expanded_split/multiclass/results/evaluation.json` |
| `src/run_expanded_split_multiclass.py` | `experiments/E15_multiclass_expanded_split/run_expanded_split_multiclass.py` |

_238 files_

## Deleted from git (rejected binaries, `_init_.py`)

| Original path | New path |
| --- | --- |
| `models/derate_clf.cbm` | deleted |
| `models/derate_clf.joblib` | deleted |
| `models/multiclass_outage_clf.cbm` | deleted |
| `models/multiclass_outage_clf.joblib` | deleted |
| `models/outage_clf.cbm` | deleted |
| `models/outage_clf.joblib` | deleted |
| `models/outage_clf_gated.joblib` | deleted |
| `models/stage1_model.cbm` | deleted |
| `models/stage1_model.joblib` | deleted |
| `models/stage1_model_weighted.cbm` | deleted |
| `models/stage1_model_weighted.joblib` | deleted |
| `models/stage2_abnormal.cbm` | deleted |
| `models/stage2_abnormal.joblib` | deleted |
| `models/stage2_abnormal_gated.cbm` | deleted |
| `models/stage2_abnormal_gated.joblib` | deleted |
| `models/stage2_model.cbm` | deleted |
| `models/stage2_model.joblib` | deleted |
| `models/stage2_model_weighted.cbm` | deleted |
| `models/stage2_model_weighted.joblib` | deleted |
| `models/stage2_normal.cbm` | deleted |
| `models/stage2_normal.joblib` | deleted |
| `models/stage2_normal_gated.cbm` | deleted |
| `models/stage2_normal_gated.joblib` | deleted |
| `output/baseline_rmse_s1_quantile_s2/stage1_residual.joblib` | deleted |
| `output/baseline_rmse_s1_quantile_s2/stage2_model.joblib` | deleted |
| `output/derate_classifier/derate_clf.cbm` | deleted |
| `output/derate_classifier/derate_clf.joblib` | deleted |
| `output/derate_classifier/production_snapshot/models/stage2_model.cbm` | deleted |
| `output/derate_classifier/production_snapshot/models/stage2_model.joblib` | deleted |
| `output/derate_classifier/stage2_model.cbm` | deleted |
| `output/derate_classifier/stage2_model.joblib` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/outage_clf.cbm` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/outage_clf.joblib` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/stage1_model.cbm` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/stage1_model.joblib` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/stage2_model.cbm` | deleted |
| `output/expanded_split_multiclass/expanded_baseline/models/stage2_model.joblib` | deleted |
| `output/expanded_split_multiclass/multiclass/models/outage_clf.cbm` | deleted |
| `output/expanded_split_multiclass/multiclass/models/outage_clf.joblib` | deleted |
| `output/expanded_split_multiclass/multiclass/models/stage1_model.cbm` | deleted |
| `output/expanded_split_multiclass/multiclass/models/stage1_model.joblib` | deleted |
| `output/expanded_split_multiclass/multiclass/models/stage2_model.cbm` | deleted |
| `output/expanded_split_multiclass/multiclass/models/stage2_model.joblib` | deleted |
| `output/expanded_split_multiclass/multiclass/multiclass_outage_clf.cbm` | deleted |
| `output/expanded_split_multiclass/multiclass/multiclass_outage_clf.joblib` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/outage_clf.cbm` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/outage_clf.joblib` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/stage1_model.cbm` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/stage1_model.joblib` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/stage2_model.cbm` | deleted |
| `output/expanded_split_multiclass/old_restricted_snapshot/models/stage2_model.joblib` | deleted |
| `output/gated_correction/gated_blend.json` | deleted |
| `output/gated_correction/outage_clf.joblib` | deleted |
| `output/gated_correction/production_snapshot/outage_clf.joblib` | deleted |
| `output/gated_correction/production_snapshot/stage2_model.cbm` | deleted |
| `output/gated_correction/production_snapshot/stage2_model.joblib` | deleted |
| `output/gated_correction/stage2_abnormal.cbm` | deleted |
| `output/gated_correction/stage2_abnormal.joblib` | deleted |
| `output/gated_correction/stage2_normal.cbm` | deleted |
| `output/gated_correction/stage2_normal.joblib` | deleted |
| `output/multiclass_outage_classifier/multiclass_outage_clf.cbm` | deleted |
| `output/multiclass_outage_classifier/multiclass_outage_clf.joblib` | deleted |
| `output/multiclass_outage_classifier/production_snapshot/models/stage2_model.cbm` | deleted |
| `output/multiclass_outage_classifier/production_snapshot/models/stage2_model.joblib` | deleted |
| `output/multiclass_outage_classifier/stage2_model.cbm` | deleted |
| `output/multiclass_outage_classifier/stage2_model.joblib` | deleted |
| `output/part1_rejected_restored_baseline/stage2_model.joblib` | deleted |
| `output/part1_s1_residual/stage1_residual.joblib` | deleted |
| `output/part1_s1_residual/stage2_model.joblib` | deleted |
| `output/part2_outage_prob/outage_clf.joblib` | deleted |
| `output/part2_outage_prob/stage2_model.joblib` | deleted |
| `output/part4_neso_full/outage_clf.joblib` | deleted |
| `output/part4_neso_full/stage2_model.joblib` | deleted |
| `output/part4_neso_none/outage_clf.joblib` | deleted |
| `output/part4_neso_none/stage2_model.joblib` | deleted |
| `output/part4_neso_small/outage_clf.joblib` | deleted |
| `output/part4_neso_small/stage2_model.joblib` | deleted |
| `output/production_none/outage_clf.joblib` | deleted |
| `output/production_none/stage2_model.joblib` | deleted |
| `output/stage1_sample_weighting/production_snapshot/models/stage1_model.cbm` | deleted |
| `output/stage1_sample_weighting/production_snapshot/models/stage1_model.joblib` | deleted |
| `output/stage1_sample_weighting/production_snapshot/models/stage2_model.cbm` | deleted |
| `output/stage1_sample_weighting/production_snapshot/models/stage2_model.joblib` | deleted |
| `output/stage1_sample_weighting/stage1_model.cbm` | deleted |
| `output/stage1_sample_weighting/stage1_model.joblib` | deleted |
| `output/stage1_sample_weighting/stage2_model.cbm` | deleted |
| `output/stage1_sample_weighting/stage2_model.joblib` | deleted |
| `src/_init_.py` | deleted |

_88 paths_

## Deleted from disk only (gitignored / untracked)

| Original path | New path |
| --- | --- |
| `data/prep/p_derated_next.parquet` | deleted |
| `data/prep/p_multiclass_outage_next.parquet` | deleted |
| `data/prep/power_available_calibrated.parquet` | deleted |
| `data/prep/power_available_uncalibrated.parquet` | deleted |
| `data/prep/derate_classifier_report.json` | deleted |
| `data/prep/multiclass_outage_classifier_report.json` | deleted |
| `data/prep/gated_stage2_report.json` | deleted |
| `data/prep/stage1_residual_report.json` | deleted |
| `data/prep/_cache/` | deleted |
| `logs/` | deleted |
| `mlflow_artifacts/` | deleted |
| `mlruns/` | deleted |
| `src/__pycache__/` | deleted |
| `output/**/*.joblib` | deleted |
| `output/**/*.cbm` | deleted |
| `output/**/*.parquet` | deleted |

`mlflow.db` could not be deleted (file lock from another process). It remains gitignored.

## Untracked from git but kept on disk (`git rm --cached`)

| Path | Note |
| --- | --- |
| `models/stage1_model.joblib` | production binary, still on disk |
| `models/stage1_model.cbm` | production binary, still on disk |
| `models/stage2_model.joblib` | production binary, still on disk |
| `models/stage2_model.cbm` | production binary, still on disk |
| `models/outage_clf.joblib` | production binary, still on disk |
| `models/outage_clf.cbm` | production binary, still on disk |

## Phase 3 verification (2026-12-09)

Command (`.venv_cleanup`, Python 3.11.9):

```
python -m src.main --skip-preprocessing --skip-features-stage1 --skip-split-stage1 --skip-model-stage1 --run-name expanded_binary_baseline
```

Stage 1 OOF was reused. Stage 2 features (no NESO; 2,839,104 rows), splits (2,207,520 / 315,360 / 52,704), classifier, stage 2 model, predict, and eval were rebuilt.

Classifier: `best_iteration=1657`, threshold `0.80`, val PR-AUC `0.8973`, F1 `0.7714`.
Stage 2: Quantile α=0.5 depth 6, 43 features including `p_stopped_or_derated_next`, `best_iteration=1826`.

`src/` has no remaining imports of `add_neso_demand`, `calibrate_stage1`, `gated_stage2`, `derate_classifier`, `multiclass_outage_classifier`, or `run_stage1_sample_weighting`. `features_stage2.parquet` has 93 columns and no NESO / demand / `p_derated` names.

| Metric | Expected | After cleanup | Δ |
| --- | ---: | ---: | ---: |
| Test delivered MAE | 34.68 | 34.6821 | 0.0021 |
| Test skill | 0.647 | 0.6475 | 0.0005 |
| Test stage 1 MAE | 42.32 | 42.321 | 0.001 |
| Test stage 1 bias | +5.56 | +5.5634 | 0.0034 |
| Test stopped-only MAE | 50.91 | 50.9121 | 0.0021 |
| Test derated-only MAE | 585.42 | 585.4181 | 0.0019 |
| Val delivered MAE | 37.64 | 37.6413 | 0.0013 |

Delivered MAE Δ is below the 0.1 kW flag. Full stage-1 OOF + SHAP notebook was not re-run. Nothing committed or pushed.
