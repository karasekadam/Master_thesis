import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from common.news_data import load_relevant_articles, month_files, read_jsonl, write_jsonl


# tokenizer, model and device of the embedding model
def load_encoder(model_name: str) -> tuple[AutoTokenizer, AutoModel, str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    return tokenizer, model, device


# raw (not normalized) cls embeddings of the texts, longer texts are truncated to max_tokens, the texts are sorted by
# length so that a batch has little padding
def embed_texts(texts: list[str], encoder: tuple[AutoTokenizer, AutoModel, str], batch_size: int,
                max_tokens: int) -> list[list[float]]:
    tokenizer, model, device = encoder
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    embeddings = [None] * len(texts)
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            batch_order = order[i: i + batch_size]
            batch = tokenizer([texts[k] for k in batch_order], padding=True, truncation=True, max_length=max_tokens,
                              return_tensors="pt").to(device)
            cls = model(**batch).last_hidden_state[:, 0]
            for k, vector in zip(batch_order, cls.float().cpu().tolist()):
                embeddings[k] = vector
    return embeddings


# embeds the relevant articles of one month that have no embedding yet, saved after every save_every articles
def embed_month(path: Path, out_file: Path, encoder: tuple[AutoTokenizer, AutoModel, str], model_name: str,
                relevance_label: str, save_every: int, batch_size: int, max_tokens: int,
                max_articles: int | None) -> int:
    records = {record["id"]: record for record in read_jsonl(out_file)}
    articles = [article for article in load_relevant_articles(path, relevance_label) if article["id"] not in records]
    if max_articles is not None:
        articles = articles[:max_articles]

    for i in range(0, len(articles), save_every):
        batch = articles[i: i + save_every]
        embeddings = embed_texts([article["text"] for article in batch], encoder, batch_size, max_tokens)
        for article, embedding in zip(batch, embeddings):
            records[article["id"]] = {
                "id": article["id"],
                "date": article["date"],
                "publication": article["publication"],
                "embedding_model": model_name,
                "embedding": embedding,
            }
        write_jsonl(list(records.values()), out_file)
    return len(articles)


# embeds the relevant articles of <news_dir>/<publisher>/<YYYY-MM>.jsonl into <out_dir>/<publisher>/<YYYY-MM>.jsonl,
# one line per article with id, date, publication, the embedding model and the embedding, a stopped run continues
# where it left off
def main(model_name: str, news_dir: str, out_dir: str, publishers: list[str] | None = None,
         relevance_label: str = "cci_relevant_zero_shot", save_every: int = 256, batch_size: int = 8,
         max_tokens: int = 8192, max_articles: int | None = None) -> None:
    news_dir = Path(news_dir)
    out_dir = Path(out_dir)
    files = month_files(news_dir, publishers)
    encoder = load_encoder(model_name)

    total = 0
    start_time = time.time()
    for path in tqdm(files, desc=f"Embedding with {model_name}", unit="month"):
        # max_articles limits the whole run, e.g. for measuring the speed on a few articles
        remaining = None
        if max_articles is not None:
            remaining = max_articles - total
            if remaining <= 0:
                break
        out_file = out_dir / path.parent.name / path.name
        out_file.parent.mkdir(parents=True, exist_ok=True)
        total += embed_month(path, out_file, encoder, model_name, relevance_label, save_every, batch_size,
                             max_tokens, remaining)
    end_time = time.time()

    print(f"\n{total:,} articles embedded")
    if total:
        print(f"Time: {end_time - start_time:.0f} s, {(end_time - start_time) / total:.3f} s per article")


if __name__ == "__main__":
    # granite embedding small english r2 (ibm), modernbert bi-encoder with a 384 dimensional cls embedding
    MODEL_NAME = "ibm-granite/granite-embedding-small-english-r2"
    NEWS_DIR = "data/filtered_news"
    OUT_DIR = "data/embeddings/granite_small_r2"
    PUBLISHERS = None  # e.g. ["nytimes", "bbc_news"], None = all
    RELEVANCE_LABEL = "cci_relevant_zero_shot"  # only these articles are embedded, as in label_news.py
    SAVE_EVERY = 256  # articles embedded between two saves
    BATCH_SIZE = 8  # articles per forward pass, does not change the embeddings, only speed and gpu memory
    MAX_TOKENS = 8192  # longer articles are truncated, 8192 is the context of the model
    MAX_ARTICLES = None  # None = all articles

    main(MODEL_NAME, NEWS_DIR, OUT_DIR, PUBLISHERS, RELEVANCE_LABEL, SAVE_EVERY, BATCH_SIZE, MAX_TOKENS, MAX_ARTICLES)
