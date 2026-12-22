"""Reading the paper's stored hyperparameter searches safely (decision D-018)."""

import os
import pickle
import sys
import types

import pytest

from merit_order.models.dnn_paper import best_trial, load_trials, paper_params


def _fake_hyperopt_pickle(trials: list[dict]) -> bytes:
    """A pickle shaped like hyperopt's Trials, made without hyperopt installed."""
    base = types.ModuleType("hyperopt.base")

    class Trials:
        pass

    Trials.__module__, Trials.__qualname__ = "hyperopt.base", "Trials"
    base.Trials = Trials
    sys.modules["hyperopt"], sys.modules["hyperopt.base"] = types.ModuleType("hyperopt"), base
    try:
        t = Trials()
        t._dynamic_trials = trials
        return pickle.dumps(t)
    finally:
        del sys.modules["hyperopt"], sys.modules["hyperopt.base"]


def trial(loss, status="ok", **vals):
    return {"result": {"loss": loss, "status": status}, "misc": {"vals": {k: [v] for k, v in vals.items()}}}


def test_reads_trials_and_picks_the_lowest_loss(tmp_path):
    path = tmp_path / "trials"
    path.write_bytes(_fake_hyperopt_pickle([trial(5.0, lr=0.01), trial(3.0, lr=0.02), trial(1.0, "fail", lr=0.03)]))
    trials = load_trials(path)
    assert len(trials) == 3
    assert best_trial(trials)["misc"]["vals"]["lr"] == [0.02]  # failed trials don't count


def test_refuses_a_pickle_that_would_run_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo hacked",))

    path = tmp_path / "evil"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        load_trials(path)


def test_paper_params_decode_choice_indices_as_the_paper_code_does():
    vals = {
        "activation": 4, "init": 1, "scaleX": 5, "scaleY": 3, "reg": 1, "lambdal1": 0.001,
        "batch_normalization": 1, "dropout": 0.2, "lr": 0.003, "seed": 17.0,
        "neurons1": 300.0, "neurons2": 40.0, "In: Price D-1": 1, "In: Price D-7": 0,
    }
    p = paper_params(trial(1.0, **vals))
    assert p["activation"] == "LeakyReLU" and p["init"] == "lecun_uniform"
    assert p["scaleX"] == "Invariant" and p["scaleY"] == "Std" and p["reg"] == "l1"
    assert p["batch_normalization"] is True and p["In: Price D-1"] is True and p["In: Price D-7"] is False
    assert p["seed"] == 17 and p["neurons1"] == 300
