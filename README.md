This is the code of my master's thesis, which predicts the Index of Consumer Sentiment (ICS) of the University of Michigan from news articles. Articles about the economic situation of households are selected from the downloaded news, every article is scored by a sentiment model or represented by an embedding, and a regression model predicts one ICS value from the articles of each release window. The predictions are evaluated in a month-by-month backtest from January 2016.

**The news articles are not included.** I downloaded them from the [Newsmatics News Index API](https://www.newsmatics.com/news-index/). To run the pipeline, put your own articles into `data/all_news` as described in step 2. With other articles the numbers will differ from the thesis. The thesis used 8,326,685 articles of 16 US publishers from October 2010 to 2026. The sentiment scores and the embeddings of the articles are not included either.

These data and results are included:

| Files | Content |
|---|---|
| `data/cci/michigan/michigan_sentiment.csv` | monthly ICS values with the release dates, the other files in the folder are the downloaded tables and the release calendar they come from |
| `data/backtest_final/michigan_sentiment_<survey column>.csv` | final predictions of the models in the thesis, one row per model and one column per month, for all respondents (`ics_all`) and the three age groups |
| `data/backtest_final/michigan_sentiment_ics_all_metrics.csv`, `metrics_age_*.csv` | metrics of these predictions |
| `data/labeling/sample_100_metrics.csv` | evaluation of the relevance filters |
| `data/us-economic-news-articles/metrics.csv` | validation of the sentiment models |
| `data/exploration` | plots created by the scripts in `analysis`, and the words of the lexicon sentiment |
| `figures` | diagrams of the models with their LaTeX sources |

The code is in these folders: `download` (Newsmatics API), `news_processing` (filtering and embeddings), `sentiment` (scoring and validation of the sentiment models), `backtest` (ICS prediction and hyperparameter search), and `analysis` (correlations and figures). The models are in `sentiment_models` and `cci_models`, and the shared functions are in `common`.

There are no command line arguments. The settings of every script are the uppercase variables in its `__main__` block at the end of the file. Run all scripts as modules from the project folder, because the paths are relative to it, e.g. `python -m news_processing.filter_news`. In PyCharm, set the working directory of the run configuration to the project folder.

**1. Install the requirements.** I used Python 3.12. For an NVIDIA GPU, install torch with CUDA first, otherwise the second command installs torch from PyPI, which has no GPU support on Windows. The Hugging Face models are downloaded on the first use. A GPU is strongly recommended for steps 4 to 6.

```
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

**2. Add the news articles.** Save them as UTF-8 JSON Lines files, one article per line and one file per month:

```
data/all_news/<publisher>/<feed>/<YYYY-MM>.jsonl
e.g. data/all_news/nytimes/36/2015-03.jsonl
```

`<publisher>` is any folder name and is used as the publisher in all later steps. `<feed>` is the publication ID in Newsmatics, where one publisher can have several. The folder is required even for a publisher with a single feed, any name such as `1` works. Every article needs these fields, other fields are kept but not used:

```
{"id": 1, "title": "Hiring slows in March", "url": "https://example.com/hiring", "publication_id": 36, "published_at": "2015-03-02T08:00:00Z", "scanned_at": "2015-03-02T10:00:00Z", "text": "The whole text of the article ..."}
```

| Field | Meaning |
|---|---|
| `id` | unique ID of the article, a number or a string |
| `title`, `text` | headline and full body text, articles with a body shorter than 100 words are removed |
| `url` | used to find duplicates |
| `publication_id` | ID of the feed, only copied to the outputs |
| `published_at` | publication date starting with `YYYY-MM-DD`, can be `null` or missing |
| `scanned_at` | download date in the same format, required, used as the article date when `published_at` is missing and to keep the newest of duplicate articles. Without a download date, use the publication date |

The articles should start in October 2010 to cover the same period, as the months before the test period are used for training. With access to the Newsmatics API, save the token to `newsmatics_token.txt` in the project folder and run `python -m download.download_publication` once per publisher, with `PUBLICATION_IDS` and `OUT` (e.g. `data/all_news/nytimes`) set for that publisher. The IDs I used are at the top of the script.

**3. Check the ICS values.** They are included in `data/cci/michigan/michigan_sentiment.csv` and come from the data tables of the [Surveys of Consumers](https://data.sca.isr.umich.edu/tables.php). To add newer months, add one row per month. The columns used by the scripts are:

```
year,month,ics_all,age_18_34,age_35_54,age_55_plus,release_date
2026,8,51.7,52.8,50.7,50.7,2026-08-28
```

`ics_all` is the final ICS of the month, and the age columns are needed only for the experiment with the age groups. `release_date` is the day when the final value was published. It divides the articles into release windows, so it should be filled in for every month from September 2010. For a month that is not in the file, the last Tuesday of the month is used.

**4. Filter the articles.** In `news_processing/filter_news.py`, set `SKIP_FILTERING = False` and `RELEVANCE_METHODS = ["lexicon", "zero_shot"]`, keep `LEXICON_POSITIVE_ONLY = ["zero_shot"]`, and run:

```
python -m news_processing.filter_news
```

This removes short and duplicate articles and labels the rest with the lexicon filter. The zero-shot model then labels only the articles that passed the lexicon. The articles are saved to `data/filtered_news/<publisher>/<YYYY-MM>.jsonl`, and the following steps use those with `cci_relevant_zero_shot` true. The run can be stopped and started again, finished labels are kept.

**5. Score the articles with the sentiment models.** Run `python -m sentiment.label_news` once for every model, with `MODEL` and `OUT_DIR` set according to the table. Import the model class at the top of the file if it is not there yet. A stopped run continues where it left off.

| Model in the thesis | `MODEL` | Module in `sentiment_models` | `OUT_DIR` |
|---|---|---|---|
| Lexicon (PMI) | `LexiconModel()` | `LexiconModel` | `data/sentiment/lexicon_pmi` |
| FinBERT | `FinBertModel()` | `BertModels` | `data/sentiment/finbert` |
| RoBERTa (Hartmann) | `RobertaModel()` | `BertModels` | `data/sentiment/roberta_hartmann` |
| SiEBERT | `SiebertModel()` | `BertModels` | `data/sentiment/siebert` |
| ABSA (term) | `AbsaTopicModel()` | `AbsaTopicModel` | `data/sentiment/absa` |
| ABSA (topic name) | `AbsaTopicNameModel()` | `AbsaTopicModel` | `data/sentiment/absa_topic_names` |
| LLM | `LLMTopicModel()` | `LLMTopicModel` | `data/sentiment/llm_qwen3.8-27b_api` |

The lexicon model is fitted on all relevant articles, so run it on all publishers at once. Its LM and HL word lists are downloaded automatically. The LLM runs through the e-INFRA CZ API and needs an API key in `einfra_token.txt` in the project folder. Another server with an OpenAI-compatible API can be set with `api_url`, `api_key_file`, and `model_name` of `LLMTopicModel`, but it has to support JSON schema output. For the LLM, set `BATCH_SIZE = 32`. Scoring all 479,193 relevant articles with it took about a week. To try the pipeline first, set `MAX_ARTICLES`, or run only the lexicon model, which does not need a GPU.

**6. Embed the articles.** This is needed only for the models with article embeddings. The embeddings are saved to `data/embeddings/granite_small_r2`.

```
python -m news_processing.embed_news
```

**7. Run the backtest.** The included predictions are in the output folder of the backtest, and predictions that are already there are not computed again. Therefore, first set `OUT` in `backtest/cci_backtest.py` to a new folder, e.g. `data/backtest`. Then set `experiment_datasets` and `experiment_models` to one of the pairs in the table, and run `python -m backtest.cci_backtest`. Each experiment needs the scores of its datasets from step 5 or 6.

| Results in the thesis | `experiment_datasets` | `experiment_models` |
|---|---|---|
| Regression with the lexicon news index | `DATASETS_BACKTEST_LEXICON` | `MODELS_BACKTEST_LEXICON` |
| Sentiment measures without ICS lags | `DATASETS_REGRESSION_AR0_RIDGE` | `MODELS_REGRESSION_AR0_RIDGE` |
| Sentiment measures with ICS lags | `DATASETS_REGRESSION_RIDGE` | `MODELS_REGRESSION_RIDGE` |
| Best setup of each model | `DATASETS_BEST_LLM` | `MODELS_BEST_LLM` |
| Topic and publisher features | `DATASETS_DEEPSET_FEATURES` | `MODELS_DEEPSET_FEATURES` |
| Combination of sentiments | not used | `EXPERIMENTS_MULTI_SOURCE` |
| Age groups | `DATASETS_AGE_GROUPS` | `MODELS_AGE_GROUPS` |
| Article embeddings | `DATASETS_EMBEDDING` | `MODELS_EMBEDDING` |

For the age groups, also set `experiment_survey_columns = SURVEY_COLUMNS_AGE_GROUPS`. The article embeddings experiment contains more setups than the thesis, which reports the first DeepSet, the kernel model with 32 components, and the random forest with 16 components.

The predictions are added to `michigan_sentiment_<survey column>.csv` in the `OUT` folder, and the metrics of the last experiment are saved to `metrics_<survey column>.csv` in the same folder, so copy the metrics before running the next experiment. Delete the predictions file after changing the articles, the scores, or the ICS values. The Diebold-Mariano test is calculated automatically only against an autoregressive model of the same type in the same experiment. For the other pairs of models, call `diebold_mariano` with their prediction errors.

**8. Search the hyperparameters (optional).** The selected hyperparameters are already set in step 7. The search uses the months from January 2014 to December 2015 and saves its trials to `data/optuna`. It is run with `backtest.tune_regression`, `backtest.tune_kernel`, `backtest.tune_random_forest`, and `backtest.tune_deepset`. Select the dataset with `LABELLED_DIR`, `LABEL`, and `STUDY_NAME`, and check that `SURVEY_CSV` is set. Use a new `STUDY_NAME` for every dataset.

**9. Create the correlations and figures.** The outputs are saved to `data/exploration`, the correlations are only printed.

```
python -m analysis.sentiment_correlation
python -m analysis.explore_data
python -m analysis.plot_sentiment_means
python -m analysis.plot_lexicon_words
python -m analysis.plot_publisher_effects
```

`plot_lexicon_words` keeps its fitted lexicon in `data/news_sentiment/news_lexicon_pmi.json` and its word tables in `data/exploration`. The included `lexicon_words_overall.csv` contains the words from the thesis. Delete these files before running the script on other articles.

Two evaluations in the thesis are separate from the prediction. The sentiment models are compared with human ratings by `python -m sentiment.validation_sentiment_models`. It needs the [US Economic News Articles](https://www.kaggle.com/datasets/heeraldedhia/us-economic-news-articles) dataset saved as `data/US-Economic-News.csv`, and the results are saved to `data/us-economic-news-articles/metrics.csv`. Remove `LLMTopicModel()` from `MODELS` to run it without the API key.

The relevance filters are compared on 100 articles labeled by hand, which are not included either. To create a new sample, set `REQUIRED_LABEL = None` and `OUTPUT_FILE = "data/labeling/sample_100.json"` in `news_processing/sample_for_labeling.py`, and run `python -m news_processing.sample_for_labeling` after step 4. Fill in `relevant` of every article in the file with `true` or `false`, and run `python -m news_processing.evaluate_filters`.
