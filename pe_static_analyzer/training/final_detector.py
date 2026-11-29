"""Train and evaluate the published regularized no-header LightGBM."""
import json
from pathlib import Path
from time import monotonic

import lmdb

from pe_static_analyzer.features.schema import build_feature_schema
from pe_static_analyzer.gold.panel import ExternalPanel
from pe_static_analyzer.settings import ACTIVE_EXPERIMENT, FINAL_MODEL_NAME
from pe_static_analyzer.sorel.data import load_selected_indices, load_split
from pe_static_analyzer.training.boosting import (
    FINAL_L1, FINAL_L2, LIGHTGBM_TREES, STOPPING_PATIENCE, BoostingModel,
)

MATRICES = Path("outputs/matrices")
VALIDATION_BLOCK_SIZE = 10_000


def load_stopping_set(manifest, env, indices):
    # First block is for calibration, second for comparing variants, third for stopping.
    return load_split(manifest, env, indices, VALIDATION_BLOCK_SIZE, offset=2 * VALIDATION_BLOCK_SIZE)


def train_final_detector(work, report):
    schema = build_feature_schema()
    indices = [i for i in load_selected_indices(Path("outputs/features/selected_features.json"))
               if schema[i].group != "header"]
    stem = work / FINAL_MODEL_NAME
    out = report / FINAL_MODEL_NAME
    valid_manifest = MATRICES / "sorel_validation_manifest.csv"
    with lmdb.open("datasets/sorel20m/ember_features", readonly=True, lock=False) as env:
        features, rows = load_split(work / "stratified.csv", env, indices)
        stop_x, stop_rows = load_stopping_set(valid_manifest, env, indices)
        model = BoostingModel.lightgbm(reg_alpha=FINAL_L1, reg_lambda=FINAL_L2)
        start = monotonic()
        model.train(features, rows.label, stopping_set=(stop_x, stop_rows.label), patience=STOPPING_PATIENCE)
        seconds = monotonic() - start
        del features, stop_x
        model.save(stem)
        stem.with_suffix(".indices.json").write_text(json.dumps(indices))
        calibration = load_split(valid_manifest, env, indices, VALIDATION_BLOCK_SIZE)
        test = load_split(MATRICES / "sorel_test_manifest.csv", env, indices, 20_000)

    history = model.estimator.evals_result_["valid_0"]["average_precision"]
    training = dict(reg_alpha=FINAL_L1, reg_lambda=FINAL_L2, max_trees=LIGHTGBM_TREES,
                    stopping_metric="average_precision", patience=STOPPING_PATIENCE,
                    stopping_rows=len(stop_rows), rounds_run=len(history), trees=model.estimator.best_iteration_)
    model.validate_on_sorel(test, calibration, indices, out, len(rows), seconds)
    (out / "training.json").write_text(json.dumps(training, indent=2) + "\n")
    if (work / "gold_panel/gold_features.parquet").is_file():
        model.validate_on_external(ExternalPanel.load(work / "gold_panel", indices), indices, out / "gold")
    print(stem, training, flush=True)


if __name__ == "__main__":
    train_final_detector(ACTIVE_EXPERIMENT.work, ACTIVE_EXPERIMENT.report)
