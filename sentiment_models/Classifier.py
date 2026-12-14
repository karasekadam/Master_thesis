import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# pre-trained hugging face sequence classifier of texts (sentiment models) or of (text, aspect) pairs (absa model)
class Classifier:
    def __init__(self, model_name: str, batch_size: int, max_length: int = 512) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length  # longer inputs are truncated, only the text, never the aspect
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.labels = {name.lower(): i for i, name in self.model.config.id2label.items()}  # label name -> index

    # probabilities of every label of every text, or of every (text, aspect) pair when aspects are given
    def probabilities(self, texts: list[str], aspects: list[str] | None = None) -> list[dict[str, float]]:
        # texts of similar length in one batch need less padding
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = [None] * len(texts)
        with torch.no_grad():
            for i in range(0, len(order), self.batch_size):
                batch = order[i: i + self.batch_size]
                batch_aspects = [aspects[j] for j in batch] if aspects is not None else None
                inputs = self.tokenizer([texts[j] for j in batch], batch_aspects, padding=True, truncation="only_first",
                                        max_length=self.max_length, return_tensors="pt").to(self.device)
                probabilities = self.model(**inputs).logits.softmax(dim=-1).tolist()
                for j, p in zip(batch, probabilities):
                    result[j] = {label: p[k] for label, k in self.labels.items()}
        return result
