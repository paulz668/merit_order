"""Tests for the DNN (Lago et al. 2021), rebuilt in Keras 3 (decision D-018)."""

from dataclasses import replace

import numpy as np
import pytest

from merit_order.models.dnn import (
    SCALINGS,
    DNN,
    DNNHyperparams,
    Scaler,
    feature_groups,
    validation_split,
)

N_PERIODS = 24
# Two groups of 24 inputs ("a" and "b") plus a 7-dummy weekday group.
NAMES = (
    [f"a_d1_s{s}" for s in range(N_PERIODS)]
    + [f"b_d1_s{s}" for s in range(N_PERIODS)]
    + [f"weekday_{i}" for i in range(7)]
)
GROUPS = feature_groups(NAMES)

SMALL = DNNHyperparams(
    neurons_1=64,
    neurons_2=64,
    activation="relu",
    dropout=0.0,
    batch_norm=False,
    learning_rate=3e-3,
    l1=0.0,
    init="glorot_uniform",
    scale_x="Std",
    scale_y="Std",
    input_groups=("a_d1", "b_d1", "weekday"),
    seed=1,
)


def toy(n_days: int, seed: int = 0, nonlinear: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Y depends on group "a" only; group "b" is noise."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n_days, N_PERIODS))
    b = rng.normal(size=(n_days, N_PERIODS))
    weekday = np.eye(7)[np.arange(n_days) % 7]
    if nonlinear:
        # One shared nonlinear signal (|a_0|), shifted per period: no linear model can fit it,
        # and a few hundred days are enough to learn it.
        Y = 10 * np.abs(a[:, [0]]) + np.arange(N_PERIODS) + 50
    else:
        Y = 2 * a + 30
    return np.hstack([a, b, weekday]), Y


def test_feature_groups_strip_the_slot_and_dummy_index():
    assert list(GROUPS) == ["a_d1", "b_d1", "weekday"]
    assert GROUPS["a_d1"].tolist() == list(range(24))
    assert GROUPS["weekday"].tolist() == list(range(48, 55))


def test_feature_groups_on_the_project_layout():
    from merit_order.features.day_inputs import EXOG_WITH_RES, feature_names

    groups = feature_groups(feature_names(EXOG_WITH_RES))
    assert "price_d7" in groups and "solar_fc_own_d0" in groups and "product_flag" in groups
    assert len(groups["price_d1"]) == 96 and len(groups["weekday"]) == 7


@pytest.mark.parametrize("kind", SCALINGS)
def test_scalers_roundtrip(kind):
    rng = np.random.default_rng(0)
    data = rng.normal(50, 20, size=(100, 5))
    data[:, 4] = 3.0  # a constant column must not divide by zero
    s = Scaler(kind).fit(data)
    assert np.allclose(s.inverse(s.transform(data)), data)


def test_validation_split_takes_whole_weeks_and_a_quarter_of_days():
    train, val = validation_split(70, seed=3)
    assert len(val) == int(0.25 * 70)
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(range(70))
    # Whole weeks: every validation day's week-mates are in validation too, except possibly
    # one week cut by the 25% boundary.
    weeks = {d // 7 for d in val}
    partial = [w for w in weeks if not set(range(7 * w, 7 * w + 7)) <= set(val)]
    assert len(partial) <= 1
    assert validation_split(70, seed=3) == (train, val)
    assert validation_split(70, seed=4) != (train, val)


def test_output_shape_and_same_seed_gives_same_forecast():
    X, Y = toy(200)
    a, b = DNN(SMALL, GROUPS, None, max_epochs=30), DNN(SMALL, GROUPS, None, max_epochs=30)
    a.fit(X, Y)
    b.fit(X, Y)
    pa, pb = a.predict(X[-1:]).point, b.predict(X[-1:]).point
    assert pa.shape == (1, N_PERIODS)
    assert np.allclose(pa, pb)


def test_learns_a_nonlinear_toy_much_better_than_the_mean():
    # Batches hold 192 days, so a few hundred days give only 1-2 weight updates per epoch and
    # early stopping ends training before anything is learnt; 2,000 days give about 8.
    X, Y = toy(2000, nonlinear=True)
    m = DNN(SMALL, GROUPS, None, max_epochs=200)
    m.fit(X[:1600], Y[:1600])
    err = np.abs(m.predict(X[1600:]).point - Y[1600:]).mean()
    base = np.abs(Y[:1600].mean(axis=0) - Y[1600:]).mean()
    assert err < 0.7 * base


def test_switched_off_groups_are_not_used():
    p = replace(SMALL, input_groups=("a_d1", "weekday"))
    m = DNN(p, GROUPS, None, max_epochs=5)
    assert m.n_inputs == 24 + 7
    X, Y = toy(100)
    m.fit(X, Y)
    changed = X[-1:].copy()
    changed[:, GROUPS["b_d1"]] += 1000.0
    assert np.allclose(m.predict(X[-1:]).point, m.predict(changed).point)


def test_small_second_layer_is_dropped_as_in_the_paper():
    # The paper's code drops a hidden layer with fewer than 50 neurons.
    assert DNN(replace(SMALL, neurons_2=49), GROUPS, None).hidden_layers == [64]
    assert DNN(SMALL, GROUPS, None).hidden_layers == [64, 64]


def test_early_stopping_restores_the_best_epoch():
    # The paper's rule: an epoch counts as an improvement if the validation loss or the
    # validation MAE (in prices) beats its best so far; training stops after `patience`
    # epochs without improvement and the weights of the last improving epoch are restored.
    X, Y = toy(150)
    m = DNN(replace(SMALL, learning_rate=0.05), GROUPS, None, max_epochs=300, patience=5)
    m.fit(X, Y)
    assert len(m.history) < 300
    assert len(m.history) - 1 - m.best_epoch == 5
    assert m.validation_mae() == pytest.approx(m.history[m.best_epoch]["val_mae"], rel=1e-5)
