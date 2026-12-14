import hashlib
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from common.text_cleaning import first_words
from sentiment_models.SentimentModel import SentimentModel
from sentiment_models.household_topics import household_topics
from sentiment_models.sentiment_measures import calculate_net_sentiment_measures

# bis wp 1294 (stage 2) adapted to households: an llm reads the article as an average us household and labels
# every household topic, run through an openai-compatible api (e-infra)

sentiment_labels = ["positive", "negative", "neutral", "not_relevant"]
horizon_labels = ["current", "expected", "both", "not_relevant"]

system_prompt = f"""You are an average household in the United States. You will be given a news article. Your task is to read it as an ordinary American household would and to judge how the news it reports changes your view of your own financial situation and of the U.S. economy, separately for each of the topics below.

Base your answers solely on the text of the article. Do not use any knowledge or memory of past or later events, do not try to work out when the article was published, and do not assume anything that the article does not say.

Topics:
{chr(10).join(f"- {topic}: {description}" for topic, description in household_topics.items())}

For each topic choose one label:
- positive: through this topic, the news makes you more optimistic about your finances or the economy.
- negative: through this topic, the news makes you more pessimistic about your finances or the economy.
- neutral: the article discusses the topic, but there is no clear direction (e.g. because positive and negative forces broadly offset each other, there is very high uncertainty about the effects, or the effects are likely to be negligible).
- not_relevant: the article does not discuss the topic.

You may encounter cases where the main development and its context carry opposing sentiments, e.g. the central bank raises interest rates (negative for interest_rates_and_credit) to fight high inflation. Label each topic by the development that concerns that topic.

Then answer:
- overall: how the article as a whole changes your view of your finances and the U.S. economy (positive, negative or neutral), or not_relevant if the article is not related to the economic situation of U.S. households. When the main development and its context carry opposing sentiments, prioritise the main development if it is of economic significance, otherwise judge by the broader context.
- horizon: current if the article mainly describes conditions you face now (e.g. current prices, recent layoffs), expected if it mainly changes your expectations about the coming months or years (e.g. forecasts, announced policies, recession warnings), both if both are substantial, not_relevant if overall is not_relevant.
- consumer_survey_report: true if the article mainly reports the results of a consumer confidence or consumer sentiment survey (e.g. University of Michigan, Conference Board), otherwise false.
- explanation: a concise summary of your reasoning, at most two sentences, written before the labels.

Your response must be valid JSON and follow exactly this structure:
{{
"explanation": "<concise reasoning>",
"topics": {{
{(","+chr(10)).join(f'  "{topic}": "<positive|negative|neutral|not_relevant>"' for topic in household_topics)}
}},
"overall": "<positive|negative|neutral|not_relevant>",
"horizon": "<current|expected|both|not_relevant>",
"consumer_survey_report": <true|false>
}}"""
# short id of the prompt saved with every label, so that labels of different prompt versions can be told apart
prompt_version = hashlib.md5(system_prompt.encode("utf-8")).hexdigest()[:8]

# the explanation comes first, so that the model reasons before it chooses the labels
response_schema = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "topics": {
            "type": "object",
            "properties": {topic: {"type": "string", "enum": sentiment_labels} for topic in household_topics},
            "required": list(household_topics),
            "additionalProperties": False
        },
        "overall": {"type": "string", "enum": sentiment_labels},
        "horizon": {"type": "string", "enum": horizon_labels},
        "consumer_survey_report": {"type": "boolean"}
    },
    "required": ["explanation", "topics", "overall", "horizon", "consumer_survey_report"],
    "additionalProperties": False
}


# labels from the model answer, None when the answer is not valid json of the expected structure
def parse_response(response: str | None) -> dict | None:
    if not response:
        return None
    # with thinking the reasoning comes before the answer
    response = response.split("</think>")[-1]
    match = re.search(r'\{.*\}', response, re.DOTALL)
    if match is None:
        return None
    try:
        labels = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    if not isinstance(labels, dict) or not isinstance(labels.get("topics"), dict):
        return None
    if any(labels["topics"].get(topic) not in sentiment_labels for topic in household_topics):
        return None
    if labels.get("overall") not in sentiment_labels or labels.get("horizon") not in horizon_labels:
        return None
    if not isinstance(labels.get("consumer_survey_report"), bool):
        return None
    return {
        "explanation": str(labels.get("explanation", "")),
        "topics": {topic: labels["topics"][topic] for topic in household_topics},
        "overall": labels["overall"],
        "horizon": labels["horizon"],
        "consumer_survey_report": labels["consumer_survey_report"],
    }


class HouseholdLLM:
    def __init__(self, model_name: str, thinking: bool = False, max_tokens: int = 512, api_url: str | None = None,
                 api_key_file: str | None = None, parallel_requests: int = 1, request_delay: float = 0.0) -> None:
        self.model_name = model_name
        self.thinking = thinking
        self.max_tokens = max_tokens  # thinking needs a much larger limit, e.g. 4096
        self.api_url = api_url
        self.api_key_file = api_key_file
        self.parallel_requests = parallel_requests  # api requests sent at the same time
        self.request_delay = request_delay  # seconds of pause before every api request, not to overload the server

        self.api_key = None

    def load(self) -> None:
        # the key is read from a file and never printed
        self.api_key = Path(self.api_key_file).read_text().strip()

    def messages(self, text: str) -> list[dict]:
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Article:\n{text}"}]

    # one request to the api, tried again after network errors and rate limits
    def ask_api(self, text: str) -> str | None:
        time.sleep(self.request_delay)
        body = {
            "model": self.model_name,
            "messages": self.messages(text),
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.thinking},
        }
        # the json schema is enforced only without thinking, otherwise it would constrain the reasoning too
        if not self.thinking:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "household_sentiment", "schema": response_schema}}

        for attempt in range(5):
            try:
                resp = requests.post(f"{self.api_url}/chat/completions", json=body, timeout=300,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
            except requests.RequestException as e:
                print("Request failed: ", e)
                time.sleep(10 * (attempt + 1))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            if resp.status_code != 200:
                print(f"Api error {resp.status_code}: {resp.text[:500]}")
                return None
            return resp.json()["choices"][0]["message"].get("content")
        return None

    # raw model answers for the article texts, None for failed requests
    def answer_texts(self, texts: list[str]) -> list[str | None]:
        if self.api_key is None:
            self.load()

        with ThreadPoolExecutor(self.parallel_requests) as executor:
            return list(executor.map(self.ask_api, texts))


# the llm labels every household topic as positive / negative / neutral / not_relevant,
# measures of an article:
#   net_share, balance and sum for the topic labels (see calculate_net_sentiment_measures)
#   overall                   the llm's label of the whole article, +1 / 0 / -1, NaN for not_relevant
# failed answers have NaN measures and failed = True, the raw response is kept
# model_name is the name of the model on the e-infra server
class LLMTopicModel(SentimentModel):
    def __init__(self, model_name: str = "qwen3.8-27b", max_words: int = 700, thinking: bool = False,
                 max_tokens: int = 512, api_url: str | None = "https://llm.ai.e-infra.cz/v1",
                 api_key_file: str | None = "einfra_token.txt", parallel_requests: int = 4,
                 request_delay: float = 0.3) -> None:
        super().__init__("llm", False, ["net_share", "balance", "sum", "overall"])
        self.max_words = max_words
        self.llm = HouseholdLLM(model_name, thinking, max_tokens, api_url, api_key_file, parallel_requests,
                                request_delay)

    # measures and details of an article from the llm answer
    def article_row(self, response: str | None) -> dict:
        overall_values = {"positive": 1.0, "neutral": 0.0, "negative": -1.0, "not_relevant": math.nan}
        parsed = parse_response(response)
        row = {"failed": parsed is None, "model": self.llm.model_name, "prompt_version": prompt_version,
               "thinking": self.llm.thinking, "response": response}
        if parsed is None:
            row.update({measure: math.nan for measure in self.measures})
            return row
        row.update(calculate_net_sentiment_measures(list(parsed["topics"].values())))
        row.update({
            "overall": overall_values[parsed["overall"]],
            **{topic: parsed["topics"][topic] for topic in household_topics},
            "horizon": parsed["horizon"],
            "consumer_survey_report": parsed["consumer_survey_report"],
            "explanation": parsed["explanation"],
        })
        return row

    def score(self, articles: list[dict]) -> pd.DataFrame:
        responses = self.llm.answer_texts([first_words(a["text"], self.max_words) for a in articles])
        columns = [*self.measures, *household_topics, "horizon", "consumer_survey_report", "explanation", "failed",
                   "model", "prompt_version", "thinking", "response"]
        return pd.DataFrame([self.article_row(response) for response in responses], columns=columns)
