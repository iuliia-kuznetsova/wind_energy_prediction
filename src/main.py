'''
    Main orchestrator for the Kelmarsh wind-energy pipeline.

    Steps:
    1. Create the project directories
    2. Preprocess and merge every year in data/raw
    3. Engineer stage 1 features
    4. Split stage 1 into train, validation and test
    5. Model stage 1 and impute available power
    6. Engineer stage 2 features from that prediction
    7. Split stage 2 into train, validation and test
    8. Train the stop/derate classifier and attach p_stopped_or_derated_next
    9. Model stage 2
    10. Predict validation and test
    11. Evaluate the predictions

    Usage:
        python -m src.main
        python -m src.main --skip-preprocessing --skip-features-stage1 --skip-split-stage1 --skip-model-stage1 --skip-features-stage2 --skip-split-stage2 --skip-outage-classifier --skip-model-stage2 --skip-prediction --skip-evaluating
'''

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RATIO_MAX, configure_run
from src.data_preprocessing import (
    DEFAULT_EXCLUDE_TEST,
    DEFAULT_EXCLUDE_TRAIN,
    DEFAULT_EXCLUDE_YEARS,
    run as run_preprocessing,
    turbine_id_list,
)
from src.data_splitting_stage1 import run as run_split_stage1
from src.data_splitting_stage2 import run as run_split_stage2
from src.evaluating import run as run_evaluating
from src.features_engineering_stage1 import run as run_features_stage1, year_list
from src.features_engineering_stage2 import run as run_features_stage2
from src.logging_setup import setup_logging
from src.mlflow_tracking import pipeline_run
from src.modelling_stage1 import publish_power_available
from src.modelling_stage1 import run as run_model_stage1
from src.modelling_stage2 import run as run_model_stage2
from src.outage_classifier import run as run_outage_clf
from src.prediction import run as run_prediction

logger = setup_logging('main')

RAW_DATA_DIR = ROOT / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT / 'data' / 'prep'
MODELS_DIR = ROOT / 'models'
RESULTS_DIR = ROOT / 'results'
LOGS_DIR = ROOT / 'logs'


def parse_args(argv: list | None = None) -> argparse.Namespace:
    '''Parse command line arguments.'''
    parser = argparse.ArgumentParser(description='Kelmarsh wind-energy data pipeline')
    parser.add_argument('--rebuild', action='store_true', help='Reread the raw SCADA CSVs')
    parser.add_argument('--skip-preprocessing', action='store_true')
    parser.add_argument('--skip-features-stage1', action='store_true')
    parser.add_argument('--skip-split-stage1', action='store_true')
    parser.add_argument('--skip-model-stage1', action='store_true')
    parser.add_argument('--skip-features-stage2', action='store_true')
    parser.add_argument('--skip-split-stage2', action='store_true')
    parser.add_argument('--skip-outage-classifier', action='store_true')
    parser.add_argument('--skip-model-stage2', action='store_true')
    parser.add_argument('--skip-prediction', action='store_true')
    parser.add_argument('--skip-evaluating', action='store_true')
    parser.add_argument(
        '--exclude-years',
        type=year_list,
        default=DEFAULT_EXCLUDE_YEARS,
        metavar='YEARS',
        help='Years left out of the state curve and out of the written splits. Default: none (keep 2016-2022).',
    )
    parser.add_argument(
        '--exclude-train',
        type=turbine_id_list,
        default=DEFAULT_EXCLUDE_TRAIN,
        metavar='IDS',
        help='Turbines left out of training and validation. Default: none (all six turbines).',
    )
    parser.add_argument(
        '--exclude-test',
        type=turbine_id_list,
        default=DEFAULT_EXCLUDE_TEST,
        metavar='IDS',
        help='Turbines left out of the test files. Default: 1,3,4,5,6.',
    )
    parser.add_argument(
        '--stage1-cap',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Clip stage 1 predictions at TECH_MAX_KW (default: on). Use --no-stage1-cap to disable.',
    )
    parser.add_argument(
        '--ratio-max',
        type=float,
        default=RATIO_MAX,
        help='Upper clip for availability_correction. Default: 1.25.',
    )
    parser.add_argument('--run-name', default='pipeline', help='MLflow run name and output/ subfolder.')
    return parser.parse_args() if argv is None else parser.parse_args(argv)


def _step(name: str, code: int) -> None:
    if code != 0:
        sys.exit(code)
    logger.info('%s DONE', name)


def _run_model_steps_body(args: argparse.Namespace) -> None:
    '''Stage 1 model, stage 2 features and model, prediction, and evaluation.'''
    if args.skip_model_stage1:
        logger.info('STEP 5: Skipping stage 1 modelling; reapplying the current prediction cap')
        publish_power_available()
        logger.info('STEP 5 DONE')
    else:
        logger.info('STEP 5: Modelling on stage 1')
        _step('STEP 5', run_model_stage1())

    if args.skip_features_stage2:
        logger.info('STEP 6: Skipping feature engineering for stage 2')
        logger.info('STEP 6 DONE')
    else:
        logger.info('STEP 6: Feature engineering for stage 2')
        _step('STEP 6', run_features_stage2())

    if args.skip_split_stage2:
        logger.info('STEP 7: Skipping stage 2 split')
        logger.info('STEP 7 DONE')
    else:
        logger.info('STEP 7: Splitting stage 2 into train, validation, test')
        _step('STEP 7', run_split_stage2(
            exclude_years=args.exclude_years,
            exclude_train=args.exclude_train,
            exclude_test=args.exclude_test,
        ))

    if args.skip_outage_classifier:
        logger.info('STEP 8: Skipping stop/derate classifier')
        logger.info('STEP 8 DONE')
    else:
        logger.info('STEP 8: Stop/derate classifier (p_stopped_or_derated_next)')
        _step('STEP 8', run_outage_clf())

    if args.skip_model_stage2:
        logger.info('STEP 9: Skipping stage 2 modelling')
        logger.info('STEP 9 DONE')
    else:
        logger.info('STEP 9: Modelling on stage 2')
        _step('STEP 9', run_model_stage2())

    if args.skip_prediction:
        logger.info('STEP 10: Skipping prediction')
        logger.info('STEP 10 DONE')
    else:
        logger.info('STEP 10: Prediction')
        _step('STEP 10', run_prediction())

    if args.skip_evaluating:
        logger.info('STEP 11: Skipping evaluating')
        logger.info('STEP 11 DONE')
    else:
        logger.info('STEP 11: Evaluating')
        _step('STEP 11', run_evaluating())


def _run_model_steps(args: argparse.Namespace) -> None:
    '''Same steps, inside one MLflow run.'''
    with pipeline_run({
        "exclude_years": args.exclude_years,
        "exclude_train": args.exclude_train,
        "exclude_test": args.exclude_test,
        "apply_stage1_cap": args.stage1_cap,
        "ratio_max": args.ratio_max,
        "run_name": args.run_name,
    }, run_name=args.run_name):
        _run_model_steps_body(args)


def run_full_pipeline(args: argparse.Namespace) -> None:
    '''Run the two-stage pipeline.'''

    logger.info('STEP 1: Setting up directories')
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        logger.info('Directory ready: %s', directory)
    logger.info('STEP 1 DONE')

    if args.skip_preprocessing:
        logger.info('STEP 2: Skipping preprocessing')
        logger.info('STEP 2 DONE')
    else:
        logger.info('STEP 2: Data preprocessing')
        _step('STEP 2', run_preprocessing(rebuild=args.rebuild))

    if args.skip_features_stage1:
        logger.info('STEP 3: Skipping feature engineering for stage 1')
        logger.info('STEP 3 DONE')
    else:
        logger.info('STEP 3: Feature engineering for stage 1')
        _step('STEP 3', run_features_stage1(exclude_years=args.exclude_years))

    if args.skip_split_stage1:
        logger.info('STEP 4: Skipping stage 1 split')
        logger.info('STEP 4 DONE')
    else:
        logger.info('STEP 4: Splitting stage 1 into train, validation, test')
        _step('STEP 4', run_split_stage1(
            exclude_years=args.exclude_years,
            exclude_train=args.exclude_train,
            exclude_test=args.exclude_test,
        ))

    track = not (args.skip_model_stage1 and args.skip_model_stage2 and args.skip_evaluating)
    if track:
        _run_model_steps(args)
    else:
        _run_model_steps_body(args)
    logger.info('Data pipeline completed')


def main() -> None:
    '''Main entry point.'''
    args = parse_args()
    configure_run(apply_stage1_cap=args.stage1_cap, ratio_max=args.ratio_max, run_name=args.run_name)
    logger.info('Wind power data pipeline')
    logger.info('Arguments: %s', vars(args))
    run_full_pipeline(args)


if __name__ == '__main__':
    main()
