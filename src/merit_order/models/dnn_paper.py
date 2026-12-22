"""The paper's stored DNN hyperparameter searches, read without running their code (D-018).

The epftoolbox repository stores each search as a pickled hyperopt `Trials` object
(`examples/experimental_files/DNN_hyperparameters_nl2_dat<market>_YT2_<setup>_CW4_1`).
Loading a pickle normally lets the file run any code it names. These files are read with a
restricted unpickler that only accepts the few harmless types a scan of the files found
(hyperopt's `Trials`, numpy scalars and dtypes, `datetime`, `set`) and refuses anything else.
`Trials` is replaced by a plain container, so hyperopt is not needed.

hyperopt stores a choice (`hp.choice`) as the index of the chosen option; `paper_params`
decodes them with the option lists of the paper's code (`format_best_trial`).
"""

import datetime
import io
import pickle
from pathlib import Path

import numpy as np

TRIALS_URL = (
    "https://raw.githubusercontent.com/jeslago/epftoolbox/master/examples/experimental_files/"
    "DNN_hyperparameters_nl2_dat{market}_YT2_{setup}_CW4_1"
)
SETUPS = ("SF", "SF_DA", "SF_SF", "SF_SF_DA")

CHOICES = {
    "activation": ["relu", "softplus", "tanh", "selu", "LeakyReLU", "PReLU", "sigmoid"],
    "init": ["Orthogonal", "lecun_uniform", "glorot_uniform", "glorot_normal", "he_uniform", "he_normal"],
    "scaleX": ["No", "Norm", "Norm1", "Std", "Median", "Invariant"],
    "scaleY": ["No", "Norm", "Norm1", "Std", "Median", "Invariant"],
    "reg": [None, "l1"],
}
INTEGERS = ("seed", "neurons1", "neurons2")


class _Trials:
    """Stands in for hyperopt.base.Trials: keeps the pickled attributes, nothing else."""

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


_ALLOWED = {
    ("hyperopt.base", "Trials"): _Trials,
    ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy", "dtype"): np.dtype,
    ("datetime", "datetime"): datetime.datetime,
    ("builtins", "set"): set,
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        try:
            return _ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f"refused to load {module}.{name}") from None


def load_trials(path: Path) -> list[dict]:
    """The list of trial records in a stored hyperopt search."""
    stored = _RestrictedUnpickler(io.BytesIO(Path(path).read_bytes())).load()
    if not isinstance(stored, _Trials):
        raise pickle.UnpicklingError("not a hyperopt Trials object")
    return list(stored._dynamic_trials)


def best_trial(trials: list[dict]) -> dict:
    """The successful trial with the lowest loss (hyperopt's `best_trial`)."""
    ok = [t for t in trials if t["result"].get("status") == "ok"]
    return min(ok, key=lambda t: t["result"]["loss"])


def paper_params(trial: dict) -> dict:
    """A trial's hyperparameters, decoded as the paper's `format_best_trial` does."""
    params = {k: (v[0] if len(v) else 0) for k, v in trial["misc"]["vals"].items()}
    for key, options in CHOICES.items():
        if key in params:
            params[key] = options[int(params[key])]
    for key in INTEGERS:
        if key in params:
            params[key] = int(params[key])
    # On/off choices are stored as 0/1.
    for key in params:
        if key == "batch_normalization" or key.startswith("In: ") or key == "24 datapoints per day":
            params[key] = bool(params[key])
    return params
