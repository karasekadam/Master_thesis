import math
import time
from pathlib import Path

from tqdm import tqdm

from common.news_data import load_relevant_articles, month_files, read_jsonl, write_jsonl
from sentiment_models.BertModels import SentenceClassifierModel
from sentiment_models.LexiconModel import LexiconModel
from sentiment_models.SentimentModel import SentimentModel


# NaN is not valid json, so it is saved as null
def to_json_value(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


# ids of the articles of a month file of the scores that did not fail
def labelled_ids(out_file: Path) -> set[str]:
    return {record["id"] for record in read_jsonl(out_file) if not record.get("failed")}


# scores the relevant articles of one month that have no score yet, saved after every batch, articles whose
# score failed (failed = True, e.g. an invalid llm answer) are scored again, articles in skip_ids are left out
def label_month(path: Path, out_file: Path, model: SentimentModel, relevance_label: str, batch_size: int,
                max_articles: int | None, skip_ids: set[str] = frozenset()) -> int:
    records = {record["id"]: record for record in read_jsonl(out_file)}
    articles = [article for article in load_relevant_articles(path, relevance_label)
                if (article["id"] not in records or records[article["id"]].get("failed"))
                and article["id"] not in skip_ids]
    if max_articles is not None:
        articles = articles[:max_articles]

    for i in range(0, len(articles), batch_size):
        batch = articles[i: i + batch_size]
        scores = model.score(batch).to_dict("records")
        for article, row in zip(batch, scores):
            records[article["id"]] = {
                "id": article["id"],
                "date": article["date"],
                "publication": article["publication"],
                "sentiment_model": model.name,
                **{column: to_json_value(value) for column, value in row.items()},
            }
        write_jsonl(list(records.values()), out_file)
    return len(articles)


# scores the relevant articles of <news_dir>/<publisher>/<YYYY-MM>.jsonl with a pre-trained sentiment model into
# <out_dir>/<publisher>/<YYYY-MM>.jsonl, one line per article with id, date, publication, the measures and the
# details of the model, a stopped run continues where it left off
# trainable models (the lexicon) are first fitted on all relevant articles of the run, in-sample as in shapiro,
# sudhof & wilson, so a run of a trainable model should cover all publishers and all articles at once
# two runs of the same model can share the work (e.g. two runs of the llm): each writes to
# its own out_dir and skips the articles already scored in the out_dirs of skip_dirs, one run goes through the
# months in reverse (reverse = True), so the two runs meet in the middle, the folders are merged afterwards
def main(model: SentimentModel, news_dir: str, out_dir: str, publishers: list[str] | None = None,
         relevance_label: str = "cci_relevant_zero_shot", batch_size: int = 256,
         max_articles: int | None = None, skip_dirs: list[str] | None = None, reverse: bool = False) -> None:
    news_dir = Path(news_dir)
    out_dir = Path(out_dir)
    skip_dirs = [Path(d) for d in skip_dirs or []]
    files = month_files(news_dir, publishers)
    if reverse:
        files = files[::-1]
    if model.trainable:
        articles = [article for path in tqdm(files, desc="Reading the training articles", unit="month")
                    for article in load_relevant_articles(path, relevance_label)]
        print(f"{model.name}: training on {len(articles):,} articles")
        model.fit(articles)
        del articles

    total = 0
    start_time = time.time()
    for path in tqdm(files, desc=f"Labelling with {model.name}", unit="month"):
        # max_articles limits the whole run, e.g. for measuring the speed on a few articles
        remaining = None
        if max_articles is not None:
            remaining = max_articles - total
            if remaining <= 0:
                break
        out_file = out_dir / path.parent.name / path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        # read when the month starts, so the articles scored by the other run until then are skipped
        skip_ids = set().union(*[labelled_ids(d / path.parent.name / path.name) for d in skip_dirs])
        total += label_month(path, out_file, model, relevance_label, batch_size, remaining, skip_ids)
    end_time = time.time()

    print(f"\n{total:,} articles labelled")
    if total:
        print(f"Time: {end_time - start_time:.0f} s, {(end_time - start_time) / total:.3f} s per article")


if __name__ == "__main__":
    # any model, e.g. LexiconModel() of sentiment_models.LexiconModel, FinBertModel(), RobertaModel(), SiebertModel() of sentiment_models.BertModels,
    # AbsaTopicModel() or LLMTopicModel() through the e-infra api
    # roberta of hartmann et al. on sentences as in the earlier run of roberta_hartmann_by_sentence (RobertaModel
    # classifies chunks now), named roberta_hartmann like the articles already scored there
    MODEL = SentenceClassifierModel("roberta_hartmann", "j-hartmann/sentiment-roberta-large-english-3-classes",
                                    "sentences", batch_size=32)  # sentences per forward pass, 32 fits an 8 gb gpu
    NEWS_DIR = "data/filtered_news"
    OUT_DIR = "data/sentiment/roberta_hartmann_by_sentence"  # a new folder for every model or prompt version
    PUBLISHERS = None  # e.g. ["nytimes", "bbc_news"], None = all
    RELEVANCE_LABEL = "cci_relevant_zero_shot"  # only these articles are labelled
    BATCH_SIZE = 256  # articles scored between two saves, e.g. 32 for the llm
    MAX_ARTICLES = None  # None = all articles
    SKIP_DIRS = None  # e.g. ["data/sentiment/llm_qwen3.8-27b"], articles scored there by another run are skipped
    REVERSE = False  # True = from the last month, for the second of two runs sharing the work

    main(MODEL, NEWS_DIR, OUT_DIR, PUBLISHERS, RELEVANCE_LABEL, BATCH_SIZE, MAX_ARTICLES, SKIP_DIRS, REVERSE)
