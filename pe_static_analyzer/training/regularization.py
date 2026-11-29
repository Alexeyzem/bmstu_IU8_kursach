"""Compare leaf penalties and early stopping on the published no-header detector."""
import hashlib
import json
from pathlib import Path
from time import monotonic

import lmdb
import numpy as np

from pe_static_analyzer.core.metrics import binary_classification_metrics
from pe_static_analyzer.gold.panel import ExternalPanel
from pe_static_analyzer.settings import BASELINE, DEFAULT_MODEL
from pe_static_analyzer.sorel.data import load_split
from pe_static_analyzer.training.boosting import LIGHTGBM_TREES, STOPPING_PATIENCE, BoostingModel
from pe_static_analyzer.training.final_detector import VALIDATION_BLOCK_SIZE, load_stopping_set

OUT = BASELINE.work / "regularization"
MATRICES = Path("outputs/matrices")
PENALTIES = {"control": (0, 0), "l1": (1, 0), "l2": (0, 1), "l1_l2": (1, 1)}
PUBLISHED_VARIANT = "l1_l2_es"


def evaluate_split(name, matrix, rows, runs):
    predictions = rows[["sha256", "label"]].copy()
    for key, record in runs.items():
        model = BoostingModel.load(OUT / f"{key}.txt")
        scores = model.scores(matrix)
        record[name] = binary_classification_metrics(rows.label.to_numpy(), scores)
        predictions[key] = scores
    predictions.to_csv(OUT / f"{name}_scores.csv", index=False)


def fit_variants(train, stop, validation, index_file):
    train_x, train_rows = train
    stop_x, stop_rows = stop
    valid_x, valid_rows = validation
    reference = BoostingModel.load(DEFAULT_MODEL).scores(valid_x)
    runs = {}
    for name, (alpha, lambda_) in PENALTIES.items():
        for use_stop in (False, True):
            key = f"{name}_es" if use_stop else name
            model = BoostingModel.lightgbm(reg_alpha=alpha, reg_lambda=lambda_)
            options = {"stopping_set": (stop_x, stop_rows.label), "patience": STOPPING_PATIENCE} if use_stop else {}
            started = monotonic()
            model.train(train_x, train_rows.label, **options)
            elapsed = monotonic() - started
            model.save(OUT / key)
            (OUT / f"{key}.indices.json").write_bytes(index_file.read_bytes())

            saved = BoostingModel.load(OUT / f"{key}.txt")
            scores = saved.scores(valid_x)
            if key == PUBLISHED_VARIANT:
                np.testing.assert_allclose(scores, reference, rtol=1e-10, atol=1e-14)
            trees = saved.estimator.num_trees()
            rounds = len(model.estimator.evals_result_["valid_0"]["average_precision"]) if use_stop else trees
            metrics = binary_classification_metrics(valid_rows.label.to_numpy(), scores)
            runs[key] = dict(l1=alpha, l2=lambda_, early_stopping=use_stop, trees=trees,
                             rounds_run=rounds, fit_seconds=elapsed, validation=metrics)
            print(f"{key}: {trees} trees, {rounds} rounds, validation AP {metrics['pr_auc']:.8f}", flush=True)
    return runs


def evaluate_full_gold(*, extract=True):
    """Score the saved models on the same full gold matrix after validation selection."""
    from pe_static_analyzer.gold.extraction import GoldExtractionSettings, GoldFeatureExtractionJob

    summary_path = OUT / "results.json"
    summary = json.loads(summary_path.read_text())
    folder = OUT / "full_gold"
    settings = GoldExtractionSettings(output_dir=folder, sample_timeout=90, allow_malware_zip=True)
    if extract:
        GoldFeatureExtractionJob(settings).run()
    indices = json.loads(DEFAULT_MODEL.with_suffix(".indices.json").read_text())
    gold = ExternalPanel.load(folder, indices)
    evaluate_split("full_gold", gold.features, gold.rows, summary["runs"])
    summary.update(full_gold_requested=gold.requested, full_gold_scored=len(gold.rows))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    index_file = DEFAULT_MODEL.with_suffix(".indices.json")
    indices = json.loads(index_file.read_text())
    train_manifest = BASELINE.work / "stratified.csv"
    valid_manifest = MATRICES / "sorel_validation_manifest.csv"
    with lmdb.open("datasets/sorel20m/ember_features", readonly=True, lock=False) as env:
        train = load_split(train_manifest, env, indices)
        validation = load_split(valid_manifest, env, indices, VALIDATION_BLOCK_SIZE, offset=VALIDATION_BLOCK_SIZE)
        stop = load_stopping_set(valid_manifest, env, indices)
        train_count = len(train[1])
        if train_count != BASELINE.size or len(indices) != 2155:
            raise ValueError("Expected the 100k training cohort and the published 2155 no-header features.")
        if set(validation[1].sha256).intersection(stop[1].sha256):
            raise ValueError("Stopping and selection cohorts overlap.")
        runs = fit_variants(train, stop, validation, index_file)
        del train

        def rank(key):
            return runs[key]["validation"]["pr_auc"], -runs[key]["trees"]

        winner = max(runs, key=rank)
        challenger = max((key for key in runs if key != "control"), key=rank)
        test_x, test_rows = load_split(MATRICES / "sorel_test_manifest.csv", env, indices, 20_000)
    evaluate_split("test", test_x, test_rows, runs)
    panel = ExternalPanel.load(BASELINE.work / "gold_panel", indices)
    evaluate_split("gold_panel", panel.features, panel.rows, runs)
    summary = dict(winner=winner, challenger=challenger, published_variant=PUBLISHED_VARIANT,
                   selection="validation AP, then fewer trees",
                   max_trees=LIGHTGBM_TREES, patience=STOPPING_PATIENCE, threshold=0.5, train=train_count,
                   stopping_rows=len(stop[1]), selection_rows=len(validation[1]), test_rows=len(test_rows),
                   hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in [train_manifest, index_file, DEFAULT_MODEL]}, runs=runs)
    summary["published_model_sha256"] = summary["hashes"][str(DEFAULT_MODEL)]
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Validation AP winner: {winner}. Published detector: {PUBLISHED_VARIANT}.", flush=True)


if __name__ == "__main__":
    run()
