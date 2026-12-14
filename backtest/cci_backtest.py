import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.stattools import diebold_mariano_test
from tqdm import tqdm

from cci_models.CCIModel import CCIModel
from cci_models.DeepSetModel import DeepSetModel
from cci_models.KernelModel import KernelModel
from cci_models.RandomForestModel import RandomForestModel
from cci_models.RegressionModel import RegressionModel
from common.news_index import load_scores, load_sources, load_survey, release_window
from common.plot_colors import series_colors


def backtest(model: CCIModel, scores: pd.DataFrame, cci: pd.Series, releases: dict,
             test_months: pd.PeriodIndex) -> pd.Series:
    # fits on as-of data and predicts the index for the month
    windows = release_window(scores["date"], releases)
    predictions = {}
    for month in tqdm(test_months, desc=str(model), unit="month"):
        model.fit(scores[windows < month], cci[cci.index < month], releases)
        predictions[str(month)] = model.predict(scores[windows == month])
    return pd.Series(predictions)


# rmse of the backtest predictions of the months, nan when a month has no finite prediction
def backtest_rmse(model: CCIModel, scores: pd.DataFrame, cci: pd.Series, releases: dict,
                  months: pd.PeriodIndex) -> float:
    predicted = backtest(model, scores, cci, releases, months)
    predicted.index = pd.PeriodIndex(predicted.index, freq="M")
    errors = predicted.reindex(months) - cci.reindex(months)
    if not np.isfinite(errors).all():
        return np.nan
    return float(np.sqrt((errors ** 2).mean()))


# months from start_month to end_month with the survey value and with the survey values of the lags previous months
def survey_months(start_month: str, end_month: str | pd.Period, cci: pd.Series, lags: int = 0) -> pd.PeriodIndex:
    months = pd.period_range(start_month, end_month, freq="M")
    for lag in range(lags + 1):
        months = months[(months - lag).isin(cci.index)]
    return months


# row names of the predictions of the models on the datasets, <dataset name>_<model>
def row_names(dataset_names: list[str], models: list[CCIModel]) -> list[str]:
    return [f"{dataset_name}_{model}" for dataset_name in dataset_names for model in models]


# scores of the dataset loaded last in this process, dataset -> scores, the models of one dataset run one after another
# and load its scores only once
loaded_scores = {}


# scores of a dataset, one sentiment (labelled folder, label) or several sentiments (source name -> (labelled folder,
# label)) loaded with load_sources, every article with the name of its sentiment in the source column
def dataset_scores(dataset: tuple[str, str] | dict[str, tuple[str, str]]) -> pd.DataFrame:
    key = str(dataset)
    if key not in loaded_scores:
        loaded_scores.clear()
        loaded_scores[key] = load_sources(dataset) if isinstance(dataset, dict) else load_scores(*dataset)
    return loaded_scores[key]


# backtest of one model on one dataset, the test months go from start_month to the last month of the news and have
# the true cci in the survey data, threads limits the torch threads (None keeps the default)
def run_experiment(dataset_name: str, dataset: tuple[str, str] | dict[str, tuple[str, str]], model: CCIModel,
                   survey_csv: str, survey_column: str, start_month: str,
                   threads: int | None) -> tuple[str, pd.Series]:
    if threads is not None:
        torch.set_num_threads(threads)
    cci, releases = load_survey(survey_csv, survey_column)
    scores = dataset_scores(dataset)
    test_months = survey_months(start_month, scores["date"].max().to_period("M"), cci)
    return f"{dataset_name}_{model}", backtest(model, scores, cci, releases, test_months)


# adds the predictions of one row to the saved predictions and saves the file
def save_row(saved: pd.DataFrame, row: str, predictions: pd.Series, out_file: Path) -> pd.DataFrame:
    saved = pd.concat([saved, predictions.rename(row).to_frame().T])
    saved = saved[sorted(saved.columns)]
    saved.to_csv(out_file, index_label="model")
    return saved


# predictions of every cci model on every labelled dataset, saved as <out>/<survey csv name>_<survey column>.csv, one
# row per model (<dataset name>_<model>), one column per month, rows already in the file are kept and not computed
# again, only the missing rows are added, the file is saved after every finished row
# datasets maps a name to the labelled folder of label_news.py and the label used as the score, or to several such
# sentiments by their source names for the models with several news indexes (see dataset_scores)
# with n_jobs > 1 every (dataset, model) pair runs in its own process, at most n_jobs at a time, each with threads
# torch threads, with n_jobs = 1 they run one after another in this process
def main(datasets: dict[str, tuple[str, str] | dict[str, tuple[str, str]]], survey_csv: str, survey_column: str,
         models: list[CCIModel], out: str, start_month: str, n_jobs: int = 1, threads: int | None = None) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"{Path(survey_csv).stem}_{survey_column}.csv"
    saved = pd.read_csv(out_file, index_col="model") if out_file.exists() else pd.DataFrame()
    experiments = [(name, model) for name in datasets for model in models if f"{name}_{model}" not in saved.index]

    if n_jobs == 1:
        for name, model in experiments:
            row, predictions = run_experiment(name, datasets[name], model, survey_csv, survey_column, start_month,
                                              threads)
            saved = save_row(saved, row, predictions, out_file)
        return

    # spawn starts every process fresh, a forked process cannot use cuda initialized in the main process (the default
    # fork on linux)
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = [executor.submit(run_experiment, name, datasets[name], model, survey_csv, survey_column,
                                   start_month, threads) for name, model in experiments]
        for future in as_completed(futures):
            row, predictions = future.result()
            saved = save_row(saved, row, predictions, out_file)
            print(f"finished {row}")


# predictions saved by main as a table of models x months (pd.Period) and the true cci of the same survey, only the
# given rows (see row_names), all rows when rows is none
def load_predictions(predictions_csv: str, survey_csv: str, survey_column: str,
                     rows: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    predictions = pd.read_csv(predictions_csv, index_col="model")
    if rows is not None:
        predictions = predictions.loc[rows]
    predictions.columns = pd.PeriodIndex(predictions.columns, freq="M")
    cci, _ = load_survey(survey_csv, survey_column)
    return predictions, cci


# diebold-mariano test of equal squared errors for one step predictions with the harvey-leybourne-newbold small
# sample correction, negative statistic means smaller errors of the model than of the baseline
def diebold_mariano(errors: pd.Series, baseline_errors: pd.Series) -> tuple[float, float]:
    df = pd.DataFrame({"errors": errors, "baseline": baseline_errors}).dropna()
    zeros = np.zeros(len(df))
    result = diebold_mariano_test(zeros, df["errors"], df["baseline"], lags=0, harvey_adj=True, horizon=1)
    return result.statistic, result.pvalue


# row of the ar only model (without news index) with the same dataset, model type and ar degree as the given model,
# the rest of its name (aggregation, min articles) is ignored as it does not use the news, none if the model is ar only
# itself, its name has no news index lags (random forest) or no such row exists
def ar_only_row(model: str, rows: pd.Index) -> str | None:
    match = re.match(r"(.*_ar\d+)_ni(\d+)_nil(True|False)_", model)
    if match is None or (match.group(2) == "0" and match.group(3) == "False"):
        return None
    candidates = [row for row in rows if row.startswith(f"{match.group(1)}_ni0_nilFalse_")]
    return candidates[0] if candidates else None


# metrics of every model against the true cci: rmse,
# bias (mean of predicted - true), pearson correlation and sign agreement (direction accuracy) of the changes from the
# last published value (predicted_t - true_t-1 against true_t - true_t-1) and the diebold-mariano test against the ar
# only model with the same ar degree, nan when its predictions are not in the file, the table is saved to out_file
def prediction_metrics(predictions_csv: str, survey_csv: str, survey_column: str, out_file: str | None,
                       rows: list[str] | None = None) -> pd.DataFrame:
    predictions, cci = load_predictions(predictions_csv, survey_csv, survey_column, rows)
    errors = predictions - cci.reindex(predictions.columns)
    table = {}
    for model, predicted in predictions.iterrows():
        df = pd.DataFrame({"predicted": predicted, "true": cci.reindex(predicted.index),
                           "previous": cci.reindex(predicted.index - 1).to_numpy()}).dropna()
        predicted_change = df["predicted"] - df["previous"]
        true_change = df["true"] - df["previous"]
        baseline = ar_only_row(model, errors.index)
        if baseline is not None:
            dm, dm_p = diebold_mariano(errors.loc[model], errors.loc[baseline])
        else:
            dm, dm_p = np.nan, np.nan
        table[model] = {
            "rmse": ((df["predicted"] - df["true"]) ** 2).mean() ** 0.5,
            "bias": (df["predicted"] - df["true"]).mean(),
            "change_correlation": predicted_change.corr(true_change),
            "direction_accuracy": (np.sign(predicted_change) == np.sign(true_change)).mean(),
            "dm_vs_ar_only": dm,
            "dm_p": dm_p,
        }
    table = pd.DataFrame(table).T
    print(table.round(3).to_string())

    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_file, index_label="model")
    return table


# model types in the order of the metrics file, the type is the part of the row name before _ar<degree>
model_types = ["regression", "kernel", "random_forest", "deepset"]


# metrics of every row of a predictions file of main, rows of one model type next to each other and sorted by name
# inside, saved next to the input as <input name>_metrics.csv
def file_metrics(predictions_csv: str, survey_csv: str, survey_column: str) -> pd.DataFrame:
    table = prediction_metrics(predictions_csv, survey_csv, survey_column, None)

    types = []
    for model in table.index:
        match = re.search(r'_(' + "|".join(model_types) + r')_ar\d+_', model)
        types.append(model_types.index(match.group(1)) if match else len(model_types))
    order = pd.DataFrame({"type": types, "model": table.index}).sort_values(["type", "model"])
    table = table.loc[order["model"]]

    out_file = Path(predictions_csv).with_name(Path(predictions_csv).stem + "_metrics.csv")
    table.to_csv(out_file, index_label="model")
    return table


# true cci and the predictions of every model over the predicted months, saved to out_file and shown
def plot_predictions(predictions_csv: str, survey_csv: str, survey_column: str, out_file: str | None,
                     rows: list[str] | None = None) -> None:
    predictions, cci = load_predictions(predictions_csv, survey_csv, survey_column, rows)
    if len(predictions) > len(series_colors):
        raise ValueError(f"at most {len(series_colors)} models can be plotted, got {len(predictions)}")
    months = predictions.columns
    true = cci.reindex(months)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(months.to_timestamp(), true, color="#0b0b0b", linewidth=2.5, label=f"true {survey_column}")
    for color, (model, predicted) in zip(series_colors, predictions.iterrows()):
        ax.plot(months.to_timestamp(), predicted, color=color, linewidth=2, label=model)
    ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Month")
    ax.set_ylabel(survey_column)
    ax.set_title(f"Predicted and true {survey_column}")
    ax.legend(fontsize=8, loc="best", frameon=False)
    fig.tight_layout()

    if out_file is not None:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_file, dpi=200)

    plt.show()


if __name__ == "__main__":
    DATASETS = {
        "granite_embedding": ("data/embeddings/granite_small_r2", "embedding"),
    }
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"

    MODELS_SETUP = [


        # Best DeepSet model with NIl
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                     use_topic_labels=False, use_publications=False, seeds=1, warm_start=True, hidden_dim=16,
                     encoding_dim=4, pca_components=None),
        # Best deepset with topics and publications
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="weighted", index_dim=1,
                     use_topic_labels=True, use_publications=True, seeds=1, warm_start=False, hidden_dim=8,
                     encoding_dim=1, pca_components=None)
    ]

    # Experiment for best sentiment to use in basic Linear regression
    DATASETS_TABLE_6_3 = {
        "finbert_mean": ("data/sentiment/finbert", "mean"),
        "lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
        "roberta_hartmann_mean": ("data/sentiment/roberta_hartmann", "mean"),
        "siebert_mean": ("data/sentiment/siebert", "mean"),
        "absa_mention_mean": ("data/sentiment/absa", "mention_mean"),
        "absa_topics_mean": ("data/sentiment/absa_topic_names", "mean"),
        "llm_net_share": ("data/sentiment/llm_qwen3.8-27b_api", "net_share"),
        "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
    }
    MODELS_TABLE_6_3 = [
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects"),
    ]
    MODELS_TABLE_6_3_no_NI = [
        RegressionModel(autoreg_lags=0, news_index_lags=3, news_index_live=True, aggregation="fixed_effects"),
    ]

    # Baseline table (tab:backtest_lexicon), regression models with and without the lexicon news index
    DATASETS_BACKTEST_LEXICON = {"lexicon_mean": ("data/sentiment/lexicon_pmi", "mean")}
    MODELS_BACKTEST_LEXICON = [
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects", penalty=10),
        RegressionModel(autoreg_lags=3, news_index_lags=1, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=3, news_index_lags=0, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=1, news_index_lags=3, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=5, news_index_lags=5, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=0, news_index_lags=3, news_index_live=True, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="mean"),
        # ar only models, the aggregation is not used without the news index
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=False, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=3, news_index_lags=0, news_index_live=False, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=1, news_index_lags=0, news_index_live=False, aggregation="fixed_effects"),
        RegressionModel(autoreg_lags=5, news_index_lags=0, news_index_live=False, aggregation="fixed_effects"),
    ]

    # Regression without autoregressive lags by sentiment dataset (tab:regression_ar0_ridge_results), ridge penalty 10
    # on the news index terms
    DATASETS_REGRESSION_AR0_RIDGE = {
        "finbert_mean": ("data/sentiment/finbert", "mean"),
        "lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
        "roberta_hartmann_mean": ("data/sentiment/roberta_hartmann", "mean"),
        "siebert_mean": ("data/sentiment/siebert", "mean"),
        "absa_mention_mean": ("data/sentiment/absa", "mention_mean"),
        "absa_topics_mean": ("data/sentiment/absa_topic_names", "mean"),
        "llm_net_share": ("data/sentiment/llm_qwen3.8-27b_api", "net_share"),
        "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
    }
    MODELS_REGRESSION_AR0_RIDGE = [
        RegressionModel(autoreg_lags=0, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                        penalty=10, penalize_autoreg=False),
    ]

    # Regression with autoregressive lags by sentiment dataset (tab:regression_ridge_results), ridge penalty 10 on the
    # news index terms, the same datasets as the table without autoregressive lags
    DATASETS_REGRESSION_RIDGE = DATASETS_REGRESSION_AR0_RIDGE
    MODELS_REGRESSION_RIDGE = [
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                        penalty=10, penalize_autoreg=False),
        RegressionModel(autoreg_lags=3, news_index_lags=0, news_index_live=False, aggregation="fixed_effects",
                        penalty=10, penalize_autoreg=False),
    ]

    # Best setup of each model on the lexicon and llm sentiment (tab:best_models), run as two experiments as the random
    # forest is only on the llm sentiment
    DATASETS_BEST_LLM = {"lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
                         "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall")}
    MODELS_BEST_LLM = [
        RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                        penalty=10, penalize_autoreg=False),
        KernelModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, use_topic_labels=False,
                    use_publications=False, n_features=5, penalty=1),
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                     use_topic_labels=False, use_publications=False, seeds=5, warm_start=True, hidden_dim=16,
                     encoding_dim=4),
        RandomForestModel(autoreg_lags=3, news_index_lags=3, use_topic_labels=False, calibration_months=24, penalty=10),
    ]

    # Models with several sentiments (tab:regression_multi_source_results), every sentiment has its own news index, the
    # regression with ridge penalty 10 on the news index terms and the deepset of MODELS_BEST_LLM with one learned news index per sentiment, the models of
    # a multi source dataset name its sources, so the table is a list of (datasets, models) experiments, each run with
    # its own main call
    EXPERIMENTS_MULTI_SOURCE = [
        ({"lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
          "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
          "absa_mention_mean": ("data/sentiment/absa", "mention_mean")},
         [RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                          penalty=10, penalize_autoreg=False),
          DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                       use_topic_labels=False, use_publications=False, seeds=5, warm_start=True, hidden_dim=16,
                       encoding_dim=4)]),
        ({"lexicon+llm_overall": {"lexicon": ("data/sentiment/lexicon_pmi", "mean"),
                                  "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall")}},
         [RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                          penalty=10, penalize_autoreg=False, sources=["lexicon", "llm_overall"]),
          DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                       use_topic_labels=False, use_publications=False, seeds=5, warm_start=True, hidden_dim=16,
                       encoding_dim=4, sources=["lexicon", "llm_overall"])]),
        ({"lexicon+llm_overall+absa_mention": {"lexicon": ("data/sentiment/lexicon_pmi", "mean"),
                                               "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
                                               "absa_mention": ("data/sentiment/absa", "mention_mean")}},
         [RegressionModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, aggregation="fixed_effects",
                          penalty=10, penalize_autoreg=False, sources=["lexicon", "llm_overall", "absa_mention"]),
          DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                       use_topic_labels=False, use_publications=False, seeds=5, warm_start=True, hidden_dim=16,
                       encoding_dim=4, sources=["lexicon", "llm_overall", "absa_mention"])]),
    ]

    # If the llm topic labels and the publications help the deepset, the deepset of MODELS_BEST_LLM without them, with
    # the topic labels, with the publications and with both, on the llm sentiment as only it has the topic labels
    DATASETS_DEEPSET_FEATURES = {"llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall")}
    MODELS_DEEPSET_FEATURES = [
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                     use_topic_labels=topics, use_publications=publications, seeds=5, warm_start=True, hidden_dim=16,
                     encoding_dim=4)
        for topics, publications in [(False, False), (True, False), (False, True), (True, True)]
    ] + [
        # the publications of the forest are the publisher fixed effects subtracted from the scores, not an embedding
        RandomForestModel(autoreg_lags=3, news_index_lags=3, use_topic_labels=topics, use_publications=publications,
                          calibration_months=24, penalty=10)
        for topics, publications in [(False, False), (True, False), (False, True), (True, True)]
    ]

    # Deepset of MODELS_BEST_LLM (without the topic labels and the publications) on the ics of the three age groups,
    # every survey column is predicted on its own and saved to its own file
    DATASETS_AGE_GROUPS = {"llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall")}
    MODELS_AGE_GROUPS = [
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="mean", index_dim=1,
                     use_topic_labels=False, use_publications=False, seeds=5, warm_start=True, hidden_dim=16,
                     encoding_dim=4),
        RegressionModel(autoreg_lags=3, news_index_lags=0, news_index_live=False, aggregation="fixed_effects"),
    ]
    SURVEY_COLUMNS_AGE_GROUPS = ["age_18_34", "age_35_54", "age_55_plus"]

    # Models on the article embeddings, the three deepset setups of the earlier embedding runs and the final kernel and
    # random forest setups with 16 and 32 principal components of the embeddings
    DATASETS_EMBEDDING = {"granite_embedding": ("data/embeddings/granite_small_r2", "embedding")}
    MODELS_EMBEDDING = [
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="weighted", index_dim=1,
                     use_topic_labels=True, use_publications=False, seeds=1, warm_start=True, hidden_dim=8,
                     encoding_dim=1, pca_components=32),
        DeepSetModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, pooling="weighted", index_dim=1,
                     use_topic_labels=True, use_publications=True, seeds=1, warm_start=False, hidden_dim=16,
                     encoding_dim=2, pca_components=32),
        DeepSetModel(autoreg_lags=0, news_index_lags=3, news_index_live=True, pooling="attention", index_dim=1,
                     use_topic_labels=True, use_publications=False, seeds=3, warm_start=False, hidden_dim=4,
                     encoding_dim=2, pca_components=64),
        KernelModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, use_topic_labels=False,
                    use_publications=False, n_features=5, penalty=1, pca_components=16),
        KernelModel(autoreg_lags=3, news_index_lags=3, news_index_live=True, use_topic_labels=False,
                    use_publications=False, n_features=5, penalty=1, pca_components=32),
        RandomForestModel(autoreg_lags=3, news_index_lags=3, pca_components=16, calibration_months=24, penalty=10),
        RandomForestModel(autoreg_lags=3, news_index_lags=3, pca_components=32, calibration_months=24, penalty=10),
    ]

    OUT = "data/backtest_final"
    START = "2016-01"
    RUN_FOREST = True
    N_JOBS = 1  # experiments running at the same time, every (dataset, model) pair in its own process when > 1
    THREADS = None  # torch threads of every experiment, e.g. 1 with N_JOBS > 1, None keeps the default

    experiment_datasets = DATASETS_EMBEDDING
    experiment_models = MODELS_EMBEDDING
    experiment_survey_columns = [SURVEY_COLUMN]  # e.g. SURVEY_COLUMNS_AGE_GROUPS, every column is run on its own
    # experiment_models is a list of models run on experiment_datasets, or a list of (datasets, models) experiments
    # (as EXPERIMENTS_MULTI_SOURCE) each run on its own datasets, then experiment_datasets is not used
    if all(isinstance(model, tuple) for model in experiment_models):
        experiments = experiment_models
    else:
        experiments = [(experiment_datasets, experiment_models)]
    ROWS = [row for datasets, models in experiments for row in row_names(list(datasets), models)]
    for survey_column in experiment_survey_columns:
        for datasets, models in experiments:
            main(datasets, SURVEY_CSV, survey_column, models, OUT, START, N_JOBS, THREADS)

        predicted_numbers = OUT + f"/michigan_sentiment_{survey_column}.csv"
        prediction_metrics(predicted_numbers, SURVEY_CSV, survey_column, OUT + f"/metrics_{survey_column}.csv", ROWS)
        # plot_predictions(predicted_numbers, SURVEY_CSV, survey_column, None, ROWS)

    # metrics of all rows of one predictions file, saved as <file>_metrics.csv
    METRICS_INPUT = "data/backtest/michigan_sentiment_ics_all.csv"
    #file_metrics(METRICS_INPUT, SURVEY_CSV, SURVEY_COLUMN)

