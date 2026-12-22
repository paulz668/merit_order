"""Hyperparameter search for the DNN with Optuna (decision D-018).

The search space is the paper's (2020 epftoolbox `_dnn_hyperopt.py`, two hidden layers):
batch normalisation, dropout, learning rate, a seed, neurons per layer, activation, weight
initialiser, an optional L1 penalty, input and output scaling, and one on/off switch per input
group (the paper's feature selection).

As in the paper, a trial is scored by the MAE in prices on the validation days, and those days
are the same for every trial (`SPLIT_SEED`), so trials are compared on equal terms. They are
also the days early stopping watches, as in the paper's code, so the best score is slightly
optimistic; it ranks trials and is not reported as an accuracy.

Samplers: "tpe" (Tree-structured Parzen Estimator, the algorithm the paper used via hyperopt)
or "gp" (Gaussian-process Bayesian optimisation). Pruner "hyperband" stops trials whose
validation MAE after a given number of epochs is poor compared with other trials at the same
epoch (Optuna's version of Hyperband); "none" trains every trial to its end.
"""

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import optuna

from merit_order.models.dnn import ACTIVATIONS, DNN, INITIALISERS, SCALINGS, DNNHyperparams

SPLIT_SEED = 7  # the paper fixes the validation days during the search with seed 7
FALLBACK_GROUP = "price_d1"


def params_from_trial(trial: optuna.trial.BaseTrial, groups: dict[str, np.ndarray]) -> DNNHyperparams:
    use_l1 = trial.suggest_categorical("reg", ["none", "l1"]) == "l1"
    l1 = trial.suggest_float("lambdal1", 1e-5, 1.0, log=True) if use_l1 else 0.0
    switched_on = tuple(g for g in groups if trial.suggest_categorical(f"in_{g}", [False, True]))
    if not switched_on:
        # The paper's space allows a network without any input, which cannot be trained.
        # Such a draw gets yesterday's prices (or the first group) instead.
        switched_on = (FALLBACK_GROUP if FALLBACK_GROUP in groups else next(iter(groups)),)
    return DNNHyperparams(
        neurons_1=trial.suggest_int("neurons1", 50, 500),
        neurons_2=trial.suggest_int("neurons2", 25, 400),
        activation=trial.suggest_categorical("activation", list(ACTIVATIONS)),
        dropout=trial.suggest_float("dropout", 0.0, 1.0),
        batch_norm=trial.suggest_categorical("batch_normalization", [False, True]),
        learning_rate=trial.suggest_float("lr", 5e-4, 0.1, log=True),
        l1=l1,
        init=trial.suggest_categorical("init", list(INITIALISERS)),
        scale_x=trial.suggest_categorical("scaleX", list(SCALINGS)),
        scale_y=trial.suggest_categorical("scaleY", list(SCALINGS)),
        input_groups=switched_on,
        seed=trial.suggest_int("seed", 1, 1000),
    )


def _sampler(name: str, seed: int) -> optuna.samplers.BaseSampler:
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if name == "gp":
        return optuna.samplers.GPSampler(seed=seed)
    raise ValueError(f"unknown sampler {name!r}")


def _pruner(name: str, max_epochs: int) -> optuna.pruners.BasePruner:
    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner(min_resource=1, max_resource=max_epochs, reduction_factor=3)
    raise ValueError(f"unknown pruner {name!r}")


def tune_dnn(
    X: np.ndarray,
    Y: np.ndarray,
    groups: dict[str, np.ndarray],
    n_trials: int,
    seed: int,
    sampler: str = "tpe",
    pruner: str = "none",
    max_epochs: int = 1000,
    out: Path | None = None,
) -> tuple[DNNHyperparams, float, optuna.Study]:
    """Search on (X, Y) only; returns the best hyperparameters, wall-clock seconds and the study."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=_sampler(sampler, seed), pruner=_pruner(pruner, max_epochs))

    def objective(trial: optuna.Trial) -> float:
        def report(epoch: int, val_mae: float) -> None:
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        model = DNN(params_from_trial(trial, groups), groups, None, max_epochs=max_epochs,
                    split_seed=SPLIT_SEED, on_epoch=report)
        model.fit(X, Y)
        return model.validation_mae()

    start = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    seconds = time.perf_counter() - start
    best = params_from_trial(optuna.trial.FixedTrial(study.best_params), groups)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "params": asdict(best),
            "best_validation_mae": study.best_value,
            "seconds": seconds,
            "n_trials": n_trials,
            "sampler": sampler,
            "pruner": pruner,
            "seed": seed,
            "split_seed": SPLIT_SEED,
            "max_epochs": max_epochs,
        }
        out.write_text(json.dumps(record, indent=2))
    return best, seconds, study
