from pathlib import Path

import optuna

from backtest.cci_backtest import survey_months
from backtest.tuning import completed_trials, open_study, print_best, remaining_trials, repeated_value, tuning_rmse
from cci_models.RandomForestModel import RandomForestModel
from common.news_index import llm_topics, load_scores, load_survey, release_window

autoreg_lag_options = [0, 3]
# number of principal components of the article embeddings searched on the embedding datasets
pca_options = [8, 16, 32, 64]


# the forest produces a news index for both embeddings and sentiment scores
def trial_model(trial: optuna.trial.BaseTrial, has_topics: bool, autoreg_lags: int | None = None,
                embedding: bool = False) -> RandomForestModel:
    if autoreg_lags is None:
        autoreg_lags = trial.suggest_categorical("autoreg_lags", autoreg_lag_options)
    use_topic_labels = has_topics and trial.suggest_categorical("use_topic_labels", [False, True])
    news_index_lags = trial.suggest_categorical("news_index_lags", [0, 1, 3])
    if embedding:
        use_publications = False
        pca_components = trial.suggest_categorical("pca_components", pca_options)
    else:
        use_publications = trial.suggest_categorical("use_publications", [False, True])
        pca_components = None
    return RandomForestModel(autoreg_lags=autoreg_lags,
                             use_topic_labels=use_topic_labels,
                             news_index_lags=news_index_lags,
                             use_publications=use_publications,
                             pca_components=pca_components,
                             n_estimators=trial.suggest_categorical("n_estimators", [50, 100, 200]),
                             max_depth=trial.suggest_categorical("max_depth", [2, 3, 4, 6, 9, None]),
                             min_samples_leaf=trial.suggest_categorical("min_samples_leaf", [5, 10, 25, 50, 100]),
                             max_features=trial.suggest_categorical("max_features", [0.33, 0.5, 1.0]))


def main(labelled_dir: str, label: str, survey_csv: str, survey_column: str, start_month: str, tune_end: str,
         study_name: str, storage: str, n_trials: int, autoreg_lags: int | None = None) -> optuna.Study:
    scores = load_scores(labelled_dir, label)
    cci, releases = load_survey(survey_csv, survey_column)
    has_topics = any(column in scores for column in llm_topics)
    embedding = label == "embedding"

    # all trials are scored on the same releases with news, a survey value and the required survey lags
    windows = release_window(scores["date"], releases)
    max_lags = max(autoreg_lag_options) if autoreg_lags is None else autoreg_lags
    tune_months = survey_months(start_month, tune_end, cci, lags=max_lags)
    tune_months = tune_months[tune_months.isin(windows)]
    if tune_months.empty:
        raise ValueError("No observed tuning months are available.")

    settings = {"labelled_dir": str(Path(labelled_dir).resolve()), "label": label,
                "survey_csv": str(Path(survey_csv).resolve()), "survey_column": survey_column,
                "tune_months": tune_months.astype(str).tolist(), "autoreg_lags": autoreg_lags,
                "has_topics": has_topics, "search_version": 4}
    if embedding:
        settings["pca_options"] = pca_options
    study = open_study(study_name, storage, settings, optuna.samplers.TPESampler(seed=42))

    def objective(trial: optuna.Trial) -> float:
        model = trial_model(trial, has_topics, autoreg_lags, embedding)
        value = repeated_value(study, trial)
        if value is not None:
            return value
        return tuning_rmse(model, scores, cci, releases, tune_months)

    if not study.get_trials(deepcopy=False):
        baseline = {"news_index_lags": 3, "n_estimators": 100, "max_depth": 4,
                    "min_samples_leaf": 10, "max_features": 1.0}
        if not embedding:
            baseline["use_publications"] = False
        if has_topics:
            baseline["use_topic_labels"] = True
        # on the embeddings the final setup (ar 3) is run with 16 and 32 components, as in the embedding experiment
        if embedding:
            if autoreg_lags is None:
                baseline["autoreg_lags"] = 3
            for components in [16, 32]:
                study.enqueue_trial({**baseline, "pca_components": components})
        elif autoreg_lags is None:
            for lags in autoreg_lag_options:
                study.enqueue_trial({**baseline, "autoreg_lags": lags})
        else:
            study.enqueue_trial(baseline)

    remaining = remaining_trials(study, n_trials)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    if completed_trials(study):
        model = trial_model(optuna.trial.FixedTrial(study.best_params), has_topics, autoreg_lags, embedding)
        print_best(study, model, tune_months)
    else:
        print("No trials produced a complete set of tuning forecasts.")
    return study


if __name__ == "__main__":
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2014-01"
    TUNE_END = "2015-12"
    AUTOREG_LAGS = None  # searches the direct and AR(3) variants
    STORAGE = "data/optuna/random_forest.db"

    # LABELLED_DIR = "data/sentiment/llm_qwen3.8-27b_api"
    # LABEL = "overall"
    # STUDY_NAME = f"random_forest_llm_overall_ar{AUTOREG_LAGS}_v4"
    # N_TRIALS = 12
    LABELLED_DIR = "data/embeddings/granite_small_r2"
    LABEL = "embedding"
    STUDY_NAME = f"random_forest_granite_embedding_ar{AUTOREG_LAGS}_v4"
    N_TRIALS = 10

    main(LABELLED_DIR, LABEL, SURVEY_CSV, SURVEY_COLUMN, START, TUNE_END, STUDY_NAME, STORAGE, N_TRIALS, AUTOREG_LAGS)
