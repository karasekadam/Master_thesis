import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import optuna
import torch

from backtest.cci_backtest import backtest_rmse, survey_months
from backtest.tuning import open_study, remaining_trials, study_storage
from cci_models.DeepSetModel import DeepSetModel
from common.news_index import load_scores, load_survey


# deepset model of the trial, autoreg_lags and seeds are fixed, the training settings are set after the construction,
# on the article embeddings the number of pca components is searched instead of the topic labels (they have no effect)
def trial_model(trial: optuna.Trial, autoreg_lags: int, seeds: int, embedding: bool) -> DeepSetModel:
    if embedding:
        use_topic_labels = False
        pca_components = trial.suggest_categorical("pca_components", [8, 16, 32, 64])
    else:
        use_topic_labels = trial.suggest_categorical("use_topic_labels", [True, False])
        pca_components = None
    model = DeepSetModel(
        autoreg_lags=autoreg_lags,
        news_index_lags=trial.suggest_int("news_index_lags", 0, 3),
        news_index_live=trial.suggest_categorical("news_index_live", [True, False]),
        pooling=trial.suggest_categorical("pooling", ["mean", "weighted", "attention"]),
        index_dim=trial.suggest_int("index_dim", 1, 3),
        use_topic_labels=use_topic_labels,
        use_publications=trial.suggest_categorical("use_publications", [True, False]),
        seeds=seeds,
        warm_start=trial.suggest_categorical("warm_start", [True, False]),
        hidden_dim=trial.suggest_categorical("hidden_dim", [8, 16, 32, 64]),
        encoding_dim=trial.suggest_categorical("encoding_dim", [2, 4, 8]),
        pca_components=pca_components,
    )
    model.learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    model.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    model.min_epochs = trial.suggest_int("min_epochs", 0, 50)
    model.patience = trial.suggest_int("patience", 5, 20)
    model.sample_size = trial.suggest_categorical("sample_size", [128, 256, 512, 1024])
    model.batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    return model


# one worker process, loads the data once and runs trials of the shared study until it has n_trials finished trials,
# the objective is the rmse of the backtest predictions of the tuning months
def run_worker(labelled_dir: str, label: str, survey_csv: str, survey_column: str, start_month: str, tune_end: str,
               autoreg_lags: int, seeds: int, study_name: str, storage: str, n_trials: int, threads: int) -> None:
    torch.set_num_threads(threads)
    cci, releases = load_survey(survey_csv, survey_column)
    scores = load_scores(labelled_dir, label)
    test_months = survey_months(start_month, tune_end, cci)

    def objective(trial: optuna.Trial) -> float:
        model = trial_model(trial, autoreg_lags, seeds, label == "embedding")
        return backtest_rmse(model, scores, cci, releases, test_months)

    study = optuna.load_study(study_name=study_name, storage=study_storage(storage))
    # a resumed study that is already finished runs no more trials
    if remaining_trials(study, n_trials) <= 0:
        return
    states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED, optuna.trial.TrialState.FAIL)
    study.optimize(objective, callbacks=[optuna.study.MaxTrialsCallback(n_trials, states=states)])


# tunes the deepset model on one dataset with n_jobs worker processes sharing one study in a sqlite file, the study
# can be stopped and resumed (finished and failed trials count to n_trials), prints the best trial
def main(labelled_dir: str, label: str, survey_csv: str, survey_column: str, start_month: str, tune_end: str,
         autoreg_lags: int, seeds: int, study_name: str, storage: str, n_trials: int, n_jobs: int,
         threads: int) -> optuna.Study:
    study = open_study(study_name, storage, None, None)
    # spawn starts every process fresh, a forked process cannot use cuda initialized in the main process
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = [executor.submit(run_worker, labelled_dir, label, survey_csv, survey_column, start_month, tune_end,
                                   autoreg_lags, seeds, study_name, storage, n_trials, threads)
                   for _ in range(n_jobs)]
        for future in futures:
            future.result()
    print(f"best rmse {study.best_value:.3f}")
    print(study.best_params)
    return study


if __name__ == "__main__":
    # LABELLED_DIR = "data/sentiment/llm_qwen3.8-27b_api"
    # LABEL = "overall"
    # STUDY_NAME = "deepset_llm_overall"
    LABELLED_DIR = "data/embeddings/granite_small_r2"
    LABEL = "embedding"
    STUDY_NAME = "deepset_granite_embedding"
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2014-01"
    TUNE_END = "2015-12"  # last month of the tuning period, the later months are left for the reported results
    AUTOREG_LAGS = 3
    SEEDS = 1
    STORAGE = "data/optuna/deepset.db"
    N_TRIALS = 500  # finished trials of the study
    N_JOBS = 20  # trials running at the same time
    THREADS = 1  # torch threads of every worker

    main(LABELLED_DIR, LABEL, SURVEY_CSV, SURVEY_COLUMN, START, TUNE_END, AUTOREG_LAGS, SEEDS, STUDY_NAME, STORAGE,
         N_TRIALS, N_JOBS, THREADS)
