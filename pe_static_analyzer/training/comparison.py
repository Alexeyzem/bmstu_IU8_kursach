"""Train boosters on the experiment manifests and evaluate them on fixed splits."""
from pathlib import Path
from time import monotonic

import lmdb

from pe_static_analyzer.gold.panel import ExternalPanel
from pe_static_analyzer.settings import ACTIVE_EXPERIMENT
from pe_static_analyzer.sorel.data import load_selected_indices, load_split
from pe_static_analyzer.training.boosting import (
    COMPARISON_TREES,
    FULL_FEATURE_MODEL_NAME,
    BoostingModel,
)
from pe_static_analyzer.training.final_detector import train_final_detector


def train_and_evaluate(model, stem, train, test, validation, indices, report, panel):
    features, rows = train
    start = monotonic()
    model.train(features, rows.label)
    elapsed = monotonic() - start
    model.save(stem)
    metrics = model.validate_on_sorel(test, validation, indices, report, len(rows), elapsed)
    if panel is not None:
        model.validate_on_external(panel, indices, report / "gold")
    print(stem.name, metrics, flush=True)


def compare_boosters(work, report):
    indices = load_selected_indices(Path("outputs/features/selected_features.json"))
    folder = work / "gold_panel"
    panel = ExternalPanel.load(folder, indices) if folder.exists() else None
    if panel is None:
        print(f"External evaluation deferred until features are available in {folder}.")
    matrices = Path("outputs/matrices")
    with lmdb.open("datasets/sorel20m/ember_features", readonly=True, lock=False) as env:
        test = load_split(matrices / "sorel_test_manifest.csv", env, indices, 20000)
        validation = load_split(matrices / "sorel_validation_manifest.csv", env, indices, 10000)
        for split in ("stratified", "random"):
            train = load_split(work / f"{split}.csv", env, indices)
            models = {f"{split}_lightgbm": BoostingModel.lightgbm(trees=COMPARISON_TREES)}
            if split == "stratified":
                models["stratified_catboost"] = BoostingModel.catboost()
                models[FULL_FEATURE_MODEL_NAME] = BoostingModel.lightgbm()

            for name, model in models.items():
                train_and_evaluate(model, work / name, train, test, validation, indices, report / name, panel)
            del train
    train_final_detector(work, report)


if __name__ == "__main__":
    compare_boosters(ACTIVE_EXPERIMENT.work, ACTIVE_EXPERIMENT.report)
