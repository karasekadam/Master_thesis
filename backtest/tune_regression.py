from pathlib import Path

import optuna
import pandas as pd

from backtest.cci_backtest import backtest_rmse, survey_months
from backtest.tuning import completed_trials, open_study, print_best, remaining_trials, repeated_value, tuning_rmse
from cci_models.RegressionModel import RegressionModel, aggregations
from common.news_index import load_scores, load_survey


# regression model of the trial, autoreg_lags and aggregation are searched when they are None,
# otherwise they are fixed to the given value
def trial_model(trial: optuna.trial.BaseTrial, require_live_news: bool, autoreg_lags: int | None = None,
                aggregation: str | None = None) -> RegressionModel:
    news_index_live = True
    if not require_live_news:
        news_index_live = trial.suggest_categorical("news_index_live", [True, False])
    news_index_lags = trial.suggest_int("news_index_lags", 0 if news_index_live else 1, 5)

    if autoreg_lags is None:
        autoreg_lags = trial.suggest_int("autoreg_lags", 0, 5)
    if aggregation is None:
        aggregation = trial.suggest_categorical("aggregation", aggregations)

    return RegressionModel(autoreg_lags=autoreg_lags, news_index_lags=news_index_lags,
                           news_index_live=news_index_live, aggregation=aggregation)


def main(labelled_dir: str, label: str, survey_csv: str, survey_column: str, start_month: str, tune_end: str,
         study_name: str, storage: str, n_trials: int, require_live_news: bool = True,
         autoreg_lags: int | None = None, aggregation: str | None = None) -> optuna.Study:
    scores = load_scores(labelled_dir, label)
    cci, releases = load_survey(survey_csv, survey_column)
    last_month = min(cci.index.max(), scores["date"].max().to_period("M"))
    # the model predicts the month immediately after the last known survey value
    months = survey_months(start_month, last_month, cci, lags=1)
    tune_months = months[months <= pd.Period(tune_end, freq="M")]
    later_months = months[months > pd.Period(tune_end, freq="M")]
    if tune_months.empty:
        raise ValueError("No observed tuning months are available.")

    settings = {
        "labelled_dir": str(Path(labelled_dir).resolve()),
        "label": label,
        "survey_csv": str(Path(survey_csv).resolve()),
        "survey_column": survey_column,
        "tune_months": tune_months.astype(str).tolist(),
        "require_live_news": require_live_news,
        "fixed": {"autoreg_lags": autoreg_lags, "aggregation": aggregation},
        "search_version": 1,
    }
    study = open_study(study_name, storage, settings, optuna.samplers.TPESampler(seed=42))

    # the search space is small, so the sampler repeats setups, a repeated setup gets the rmse of its first trial
    def objective(trial: optuna.Trial) -> float:
        model = trial_model(trial, require_live_news, autoreg_lags, aggregation)
        value = repeated_value(study, trial)
        if value is not None:
            return value
        return tuning_rmse(model, scores, cci, releases, tune_months)

    if not study.get_trials(deepcopy=False):
        # the setup used in the backtests so far
        baseline = {"autoreg_lags": 3, "news_index_lags": 3, "aggregation": "fixed_effects"}
        if not require_live_news:
            baseline["news_index_live"] = True
        if autoreg_lags is not None:
            baseline.pop("autoreg_lags")
        if aggregation is not None:
            baseline.pop("aggregation")
        study.enqueue_trial(baseline)

    remaining = remaining_trials(study, n_trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    if not completed_trials(study):
        print("No trials produced a complete set of tuning forecasts.")
        return study

    model = trial_model(optuna.trial.FixedTrial(study.best_params), require_live_news, autoreg_lags, aggregation)
    print_best(study, model, tune_months)
    if len(later_months):
        rmse = backtest_rmse(model, scores, cci, releases, later_months)
        print(f"Later-period RMSE over {len(later_months)} months: {rmse:.3f}")
    return study


if __name__ == "__main__":
    LABELLED_DIR = "data/sentiment/llm_qwen3.8-27b_api"
    LABEL = "overall"
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2014-01"
    TUNE_END = "2015-12"
    STORAGE = "data/optuna/regression.db"
    N_TRIALS = 100
    REQUIRE_LIVE_NEWS = True
    AUTOREG_LAGS = 0  # None to search it
    AGGREGATION = "fixed_effects"  # None to search it
    STUDY_NAME = f"regression_llm_overall_ar{AUTOREG_LAGS}_{AGGREGATION}"

    main(LABELLED_DIR, LABEL, SURVEY_CSV, SURVEY_COLUMN, START, TUNE_END, STUDY_NAME, STORAGE, N_TRIALS,
         REQUIRE_LIVE_NEWS, AUTOREG_LAGS, AGGREGATION)
