"""Tests for the DNN hyperparameter search (Optuna, decision D-018)."""

import json

import numpy as np
import optuna
import pytest

from merit_order.models.dnn import ACTIVATIONS, INITIALISERS, SCALINGS, DNNHyperparams, feature_groups
from merit_order.models.dnn_tuning import SPLIT_SEED, params_from_trial, tune_dnn

N = 24
NAMES = [f"a_d1_s{s}" for s in range(N)] + [f"b_d1_s{s}" for s in range(N)] + [f"weekday_{i}" for i in range(7)]
GROUPS = feature_groups(NAMES)


def data(n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(n_days, N)), rng.normal(size=(n_days, N))
    return np.hstack([a, b, np.eye(7)[np.arange(n_days) % 7]]), 2 * a + 30


def test_search_space_matches_the_paper():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(50):
        p = params_from_trial(study.ask(), GROUPS)
        assert isinstance(p, DNNHyperparams)
        assert 50 <= p.neurons_1 <= 500 and 25 <= p.neurons_2 <= 400
        assert 0 <= p.dropout <= 1 and 5e-4 <= p.learning_rate <= 0.1
        assert p.l1 == 0 or 1e-5 <= p.l1 <= 1
        assert p.activation in ACTIVATIONS and p.init in INITIALISERS
        assert p.scale_x in SCALINGS and p.scale_y in SCALINGS
        assert set(p.input_groups) <= set(GROUPS) and 1 <= p.seed <= 1000


def test_a_trial_with_no_inputs_is_never_proposed():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(200):
        assert params_from_trial(study.ask(), GROUPS).input_groups


def test_tuning_returns_best_params_time_and_saves_them(tmp_path):
    X, Y = data()
    params, seconds, study = tune_dnn(
        X, Y, GROUPS, n_trials=3, seed=0, max_epochs=5, out=tmp_path / "best.json"
    )
    assert isinstance(params, DNNHyperparams) and seconds > 0
    assert len(study.trials) == 3
    assert params == params_from_trial(optuna.trial.FixedTrial(study.best_params), GROUPS)
    saved = json.loads((tmp_path / "best.json").read_text())
    assert saved["params"]["seed"] == params.seed and saved["seconds"] == pytest.approx(seconds)
    assert saved["split_seed"] == SPLIT_SEED


def test_same_seed_gives_the_same_search():
    X, Y = data()
    a = tune_dnn(X, Y, GROUPS, n_trials=2, seed=5, max_epochs=3)[2]
    b = tune_dnn(X, Y, GROUPS, n_trials=2, seed=5, max_epochs=3)[2]
    assert [t.params for t in a.trials] == [t.params for t in b.trials]
    assert [t.value for t in a.trials] == pytest.approx([t.value for t in b.trials])


def test_hyperband_records_progress_and_can_stop_trials():
    X, Y = data()
    study = tune_dnn(X, Y, GROUPS, n_trials=12, seed=0, max_epochs=27, pruner="hyperband")[2]
    assert all(t.intermediate_values for t in study.trials)
    assert any(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)


def test_a_cpu_budget_ends_the_search_and_is_recorded(tmp_path):
    # Compute parity (D-018): every search gets the same CPU seconds, not the same trial count.
    X, Y = data()
    params, seconds, study = tune_dnn(
        X, Y, GROUPS, n_trials=None, cpu_budget_seconds=3.0, seed=0, max_epochs=5, out=tmp_path / "best.json"
    )
    saved = json.loads((tmp_path / "best.json").read_text())
    used = [t.user_attrs["cpu_seconds"] for t in study.trials]
    # The budget is checked between trials: every trial but the last ends inside the budget,
    # and the search stops right after the first trial that reaches it.
    assert all(u < 3.0 for u in used[:-1]) and used[-1] >= 3.0
    assert saved["cpu_seconds"] >= used[-1]
    assert saved["cpu_budget_seconds"] == 3.0 and saved["n_trials"] == len(study.trials)
    assert saved["n_pruned"] == 0


def test_the_search_needs_a_trial_count_or_a_budget():
    X, Y = data()
    with pytest.raises(ValueError):
        tune_dnn(X, Y, GROUPS, n_trials=None, seed=0, max_epochs=3)
