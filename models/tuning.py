# Hyperparameter tuning and final evaluation shared by the neural network taggers

import json
import math
import random
import statistics
import time
from dataclasses import dataclass

import pandas as pd
import torch

from metrics import Metrics
from neural_tagger import DEFAULT_SEED


@dataclass
class LogUniform:
    """Range sampled evenly across orders of magnitude"""
    low: float
    high: float

    def sample(self, rng: random.Random):
        return 10 ** rng.uniform(math.log10(self.low), math.log10(self.high))


@dataclass
class Stage:
    configs: int
    folds: list[int]
    epochs: int
    fraction: float


# Each stage continues with the best configs of the previous one, with more compute spent on each
STAGES = [Stage(configs=60, folds=[0], epochs=6, fraction=0.5),
          Stage(configs=12, folds=[1, 2], epochs=10, fraction=0.5), # different folds for less biased selection
          Stage(configs=3, folds=[0, 1, 2, 3, 4], epochs=15, fraction=1.0)]

# Early stopping after this many epochs without improvement
PATIENCE = 3

SHARED_SPACE = {"learning_rate": LogUniform(3 * 10**-4, 2 * 10**-2),
                "dropout_p": [0.1, 0.2, 0.3, 0.4, 0.5],
                "weight_decay": [0.0, 0.01],
                "batch_size": [64, 128]}

LSTM_SPACE = SHARED_SPACE | {"embedding_dim": [50, 100, 200],
                             "hidden_dim": [128, 256, 512],
                             "lstm_layers": [1, 2]}

TRANSFORMER_SPACE = SHARED_SPACE | {"num_blocks": [2, 4, 6],
                                    "embedding_dim": [64, 128, 256], # has to be divisible by num_heads
                                    "num_heads": [2, 4],
                                    "ff_dim": [128, 256, 512]}


def _mean_std(values: list[float]):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _run_config(tagger_class, dataset: pd.DataFrame, config: dict, stage: Stage, seed: int) -> dict:
    f1s, accuracies, best_epochs, error = [], [], [], None
    start = time.time()
    for fold in stage.folds:
        try:
            result = tagger_class(dataset, fold, seed=seed, **config).fit(dataset, stage.epochs, fold=fold, patience=PATIENCE, verbose=False)
        except torch.OutOfMemoryError:
            error = "out of memory" # too large for the GPU, shouldn't end the whole search
            torch.cuda.empty_cache()
            break
        if result["best_epoch"] is None:
            error = "diverged"
            break
        f1s.append(result["macro_f1"])
        accuracies.append(result["accuracy"])
        best_epochs.append(result["best_epoch"])
    if error is not None:
        f1s, accuracies = [0.0], [0.0]
    f1, f1_std = _mean_std(f1s)
    accuracy, accuracy_std = _mean_std(accuracies)
    return {"params": config, "macro_f1": f1, "macro_f1_std": f1_std, "accuracy": accuracy, "accuracy_std": accuracy_std,
            "best_epochs": best_epochs, "error": error, "seconds": time.time() - start}


def tune(tagger_class, dataset: pd.DataFrame, space: dict, stages: list[Stage] = STAGES, seed: int = DEFAULT_SEED, log_file: str | None = None) -> dict:
    """Staged random search ranked on macro-F1, then accuracy. All runs use the same seed so that only hyperparameters differ.
    Returns the best params, the median best epoch of the last stage for final training and all results (also saved to log_file).
    NOTE: scores are of each run's best epoch, so they're slightly optimistic. The test set is never used."""
    rng = random.Random(seed)
    candidates = [{name: values.sample(rng) if isinstance(values, LogUniform) else rng.choice(values) for name, values in space.items()}
                  for _ in range(stages[0].configs)]
    train_set = dataset[dataset["subset"].eq("train")]
    results = []
    for number, stage in enumerate(stages, 1):
        candidates = candidates[:stage.configs]
        print(f"Tuning Log: Stage {number}/{len(stages)} - {len(candidates)} configs, folds {stage.folds}, {stage.epochs} epochs, {stage.fraction:.0%} of data")
        stage_set = train_set.sample(frac=stage.fraction, random_state=seed) if stage.fraction < 1.0 else train_set
        stage_results = []
        for i, config in enumerate(candidates, 1):
            result = _run_config(tagger_class, stage_set, config, stage, seed)
            stage_results.append(result)
            print(f"Tuning Log: [{i}/{len(candidates)}] macro-F1 {result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f}, "
                  f"{result['seconds']:.0f}s{', ' + result['error'] if result['error'] else ''} - {config}")
            if log_file is not None:
                with open(log_file, "w") as file:
                    json.dump(results + [stage_results], file, indent=2)
        stage_results.sort(key=lambda x: (x["macro_f1"], x["accuracy"]), reverse=True)
        results.append(stage_results)
        candidates = [x["params"] for x in stage_results if x["error"] is None]
        if len(candidates) == 0:
            raise RuntimeError(f"Every config failed in stage {number}")
    best = results[-1][0]
    epochs = round(statistics.median(best["best_epochs"]))
    print(f"Tuning Log: Best config {best['params']} - macro-F1 {best['macro_f1']:.4f} (std {best['macro_f1_std']:.4f}), {epochs} epochs")
    return {"params": best["params"], "epochs": epochs, "stages": results}


def evaluate_final(tagger_class, dataset: pd.DataFrame, params: dict, epochs: int, seeds: list[int]) -> dict:
    """Trains on the whole train set and scores on the test set once per seed, reporting the mean (never the best seed).
    Only to be run once everything about the models is decided."""
    accuracies, f1s, tag_scores, models = [], [], [], []
    for seed in seeds:
        model = tagger_class(dataset, seed=seed, **params)
        model.fit(dataset, epochs, verbose=False)
        metrics = Metrics(model, dataset)
        accuracies.append(metrics.get_test_accuracy(quiet=True)[0])
        f1, scores = metrics.get_test_macro_f1(quiet=True)
        f1s.append(f1)
        tag_scores.append(scores)
        models.append(model)
        print(f"Final Log: seed {seed} - accuracy {accuracies[-1]:.4f}, macro-F1 {f1s[-1]:.4f}")
    summary = {"accuracy": _mean_std(accuracies), "macro_f1": _mean_std(f1s),
               # per-tag F1 averaged over seeds (same tags for every seed, as they come from the test set)
               "tag_scores": {tag: statistics.mean(x[tag] for x in tag_scores) for tag in tag_scores[0]}}
    print(f"Final Log: accuracy {summary['accuracy'][0]:.4f} (std {summary['accuracy'][1]:.4f}), "
          f"macro-F1 {summary['macro_f1'][0]:.4f} (std {summary['macro_f1'][1]:.4f})")
    return summary | {"models": models}
