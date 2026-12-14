from pathlib import Path

import optuna
import pandas as pd
from threadpoolctl import threadpool_limits

from backtest.cci_backtest import backtest_rmse, survey_months
from backtest.tuning import completed_trials, open_study, print_best, remaining_trials, tuning_rmse
from cci_models.KernelModel import KernelModel
from common.news_index import llm_topics, load_scores, load_survey


# number of principal components of the article embeddings searched on the embedding datasets
pca_options = [8, 16, 32, 64]


# kernel model of the trial, autoreg_lags, use_topic_labels and use_publications are searched when they are None,
# otherwise they are fixed to the given value, on the article embeddings the number of pca components is searched too
def trial_model(trial: optuna.trial.BaseTrial, has_topics: bool, require_live_news: bool,
                autoreg_lags: int | None = None, use_topic_labels: bool | None = None,
                use_publications: bool | None = None, embedding: bool = False) -> KernelModel:
    news_index_live = True
    if not require_live_news:
        news_index_live = trial.suggest_categorical("news_index_live", [True, False])
    news_index_lags = trial.suggest_int("news_index_lags", 0 if news_index_live else 1, 5)

    if autoreg_lags is None:
        autoreg_lags = trial.suggest_int("autoreg_lags", 0, 5)
    if use_publications is None:
        use_publications = trial.suggest_categorical("use_publications", [False, True])

    topic_weight = 1.0
    if not has_topics:
        if use_topic_labels:
            raise ValueError("use_topic_labels is True, but the scores have no topic labels")
        use_topic_labels = False
    elif use_topic_labels is None:
        use_topic_labels = trial.suggest_categorical("use_topic_labels", [False, True])
    if use_topic_labels:
        topic_weight = trial.suggest_categorical("topic_weight", [0.25, 0.5, 1.0])
    pca_components = trial.suggest_categorical("pca_components", pca_options) if embedding else None

    return KernelModel(autoreg_lags=autoreg_lags,
                       news_index_lags=news_index_lags, news_index_live=news_index_live,
                       use_topic_labels=use_topic_labels,
                       use_publications=use_publications,
                       n_features=trial.suggest_categorical("n_features", [5, 8, 16, 32, 64]),
                       penalty=trial.suggest_float("penalty", 0.01, 1000.0, log=True),
                       bandwidth_multiplier=trial.suggest_float("bandwidth_multiplier", 0.25, 4.0, log=True),
                       topic_weight=topic_weight,
                       standardize_news=trial.suggest_categorical("standardize_news", [True, False]),
                       standardize_publications=False,
                       pca_components=pca_components)


def main(labelled_dir: str, label: str, survey_csv: str, survey_column: str, start_month: str, tune_end: str,
         study_name: str, storage: str, n_trials: int, n_jobs: int, threads: int,
         require_live_news: bool = True, autoreg_lags: int | None = None, use_topic_labels: bool | None = None,
         use_publications: bool | None = None) -> optuna.Study:
    scores = load_scores(labelled_dir, label)
    cci, releases = load_survey(survey_csv, survey_column)
    has_topics = any(column in scores for column in llm_topics)
    embedding = label == "embedding"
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
        "has_topics": has_topics,
        "search_version": 1,
    }
    # stored only for the embeddings, so the studies of the sentiment datasets keep their settings
    if embedding:
        settings["pca_options"] = pca_options
    # the fixed settings are stored only when they are set, so the studies searching them keep their settings
    fixed = {"autoreg_lags": autoreg_lags, "use_topic_labels": use_topic_labels, "use_publications": use_publications}
    fixed = {name: value for name, value in fixed.items() if value is not None}
    if fixed:
        settings["fixed"] = fixed
    study = open_study(study_name, storage, settings, optuna.samplers.TPESampler(seed=42))

    def objective(trial: optuna.Trial) -> float:
        model = trial_model(trial, has_topics, require_live_news, autoreg_lags, use_topic_labels, use_publications,
                            embedding)
        return tuning_rmse(model, scores, cci, releases, tune_months)

    if not study.get_trials(deepcopy=False):
        baseline = {"autoreg_lags": 3, "news_index_lags": 3, "use_publications": False, "n_features": 5,
                    "penalty": 1.0, "bandwidth_multiplier": 1.0, "standardize_news": True}
        if has_topics:
            baseline["use_topic_labels"] = False
        if not require_live_news:
            baseline["news_index_live"] = True
        for name in fixed:
            baseline.pop(name, None)
        if fixed.get("use_topic_labels"):
            baseline["topic_weight"] = 1.0
        # on the embeddings the baseline is run with 16 and 32 components, as in the embedding experiment
        if embedding:
            for components in [16, 32]:
                study.enqueue_trial({**baseline, "pca_components": components})
        else:
            study.enqueue_trial(baseline)

    remaining = remaining_trials(study, n_trials)
    with threadpool_limits(limits=threads):
        if remaining > 0:
            study.optimize(objective, n_trials=remaining, n_jobs=n_jobs)

        if not completed_trials(study):
            print("No trials produced a complete set of tuning forecasts.")
            return study

        model = trial_model(optuna.trial.FixedTrial(study.best_params), has_topics, require_live_news, autoreg_lags,
                            use_topic_labels, use_publications, embedding)
        print_best(study, model, tune_months)
        if len(later_months):
            rmse = backtest_rmse(model, scores, cci, releases, later_months)
            print(f"Later-period RMSE over {len(later_months)} months: {rmse:.3f}")
    return study


if __name__ == "__main__":
    # LABELLED_DIR = "data/sentiment/llm_qwen3.8-27b_api"
    # LABEL = "overall"
    # STUDY_NAME = "kernel_llm_overall"
    # N_TRIALS = 60
    LABELLED_DIR = "data/embeddings/granite_small_r2"
    LABEL = "embedding"
    STUDY_NAME = "kernel_granite_embedding"
    N_TRIALS = 30
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2014-01"
    TUNE_END = "2015-12"
    STORAGE = "data/optuna/kernel.db"
    N_JOBS = 1  # concurrent CPU trials sharing the loaded scores
    THREADS = 2  # numerical library threads
    REQUIRE_LIVE_NEWS = True

    main(LABELLED_DIR, LABEL, SURVEY_CSV, SURVEY_COLUMN, START, TUNE_END, STUDY_NAME, STORAGE, N_TRIALS, N_JOBS,
         THREADS, REQUIRE_LIVE_NEWS)
