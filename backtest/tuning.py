from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from backtest.cci_backtest import backtest_rmse
from cci_models.CCIModel import CCIModel

# optuna studies of the tune_*.py scripts, every study is kept in a sqlite file, so a stopped run can be continued


# sqlite storage of the studies, waits for the lock of other processes using the same file instead of failing
def study_storage(storage: str) -> optuna.storages.RDBStorage:
    storage = Path(storage).resolve()
    storage.parent.mkdir(parents=True, exist_ok=True)
    storage_path = storage.as_posix().replace("{", "{{").replace("}", "}}")
    return optuna.storages.RDBStorage(f"sqlite:///{storage_path}", engine_kwargs={"connect_args": {"timeout": 300}})


# creates the study or loads it from the storage, the settings of the run are saved in the study, a study that already
# has trials with other settings raises an error (settings None are not checked), sampler None is the default sampler
def open_study(study_name: str, storage: str, settings: dict | None,
               sampler: optuna.samplers.BaseSampler | None) -> optuna.Study:
    study = optuna.create_study(study_name=study_name, storage=study_storage(storage), direction="minimize",
                                sampler=sampler, load_if_exists=True)
    if settings is not None and study.user_attrs.get("settings") != settings:
        if study.get_trials(deepcopy=False):
            raise ValueError("Study settings differ from this run. Use a new study name.")
        study.set_user_attr("settings", settings)
    return study


def completed_trials(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))


# trials still to run until the study has n_trials finished (complete, pruned or failed) trials
def remaining_trials(study: optuna.Study, n_trials: int) -> int:
    states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED, optuna.trial.TrialState.FAIL)
    return n_trials - len(study.get_trials(deepcopy=False, states=states))


# value of a completed trial with the same parameters, None when the setup was not tried yet, a small search space
# makes the sampler repeat setups
def repeated_value(study: optuna.Study, trial: optuna.Trial) -> float | None:
    for done in completed_trials(study):
        if done.params == trial.params:
            return done.value
    return None


# rmse of the backtest on the tuning months, the trial is pruned when a month has no finite prediction
def tuning_rmse(model: CCIModel, scores: pd.DataFrame, cci: pd.Series, releases: dict,
                tune_months: pd.PeriodIndex) -> float:
    rmse = backtest_rmse(model, scores, cci, releases, tune_months)
    if not np.isfinite(rmse):
        raise optuna.TrialPruned("At least one tuning month has no finite forecast.")
    return rmse


def print_best(study: optuna.Study, model: CCIModel, tune_months: pd.PeriodIndex) -> None:
    print(f"Best tuning RMSE over {len(tune_months)} months: {study.best_value:.3f}")
    print("Best model: ", model)
    print(study.best_params)
