import html
import re

# whole lines of page furniture: promo links, share widgets, video playlists, caption labels, copyright notices
junk_lines = re.compile(r'(?i)^(?:click here|read more|more news:|related:|related slideshow|sign up|subscribe'
                        r'|more from huffpost|calling all huffpost|do you have a compelling personal story'
                        r'|comment on this story|comment|advertisement|share this story|posted!|tweeted!|sent!'
                        r'|a link has been (?:posted|sent)|a tweet has been posted|photos?:|archives:|up next|now playing'
                        r'|image caption|use #\w+ to stay|(?:www\.)?twitter\.com/|\[[^\]]*\]$)')
# photo credit lines like "Hulton Archive/Getty Images", "REUTERS", "AFP via Getty Images"
credit_line = re.compile(r'(?i)(?:getty images(?: for [^.]{1,40})?|reuters|afp|ap photo|associated press)$')
# short author lines like "By SCOTT CHARLES Associated Press", "Reporting by Alistair Coleman"
byline = re.compile(r'^(?:By|Reporting by|Additional reporting by) [^.]{1,60}$')
# video durations in playlists
duration = re.compile(r'^\d{1,2}:\d{2}(?::\d{2})?$')
# json metadata like {"templatename": "stories/default", ...}
json_line = re.compile(r'^[{}]$|^"[\w ]+"\s*:\s*(?:"|\d|true|false|null|\[|\{)')

# tags like "...again. <i>ABC News� Mikaela ... report.</i> ..."
inline_tags = re.compile(r'(?i)</?(?:a|b|i|u|em|strong|span|font)(?:\s[^<>]{0,500})?>')
# like "if wished 2 <<JOKER>> MEALS"
other_tags = re.compile(r'</?[a-zA-Z][^<>]{0,500}>')
# photo credits like "BEIJING (Reuters) - Dozens"
photo_credit = re.compile(r'(?i)\((?:photo|image|credit)[^()]{0,100}\)'
                          r'|\([^()]{0,80}(?:getty images|reuters|afp|ap photo)\)')
# copyright notice like "Copyright 2010"
copyright_notice = re.compile(r'(?im)(?:copyright )?©[^.\n]{0,100}(?:\.|$)|all rights reserved\.?'
                              r'|for personal, noncommercial use only\.(?: see terms of use\.)?'
                              r'(?: for other uses, prior permission required\.)?')
# browser notices like "IE 11 is not supported." and inline links to other articles like "[Also see: Aspen Food and Wine]"
site_notice = re.compile(r'(?i)ie 11 is not supported\.(?: for an optimal experience visit our site on another '
                         r'browser\.)?|\[(?:also see|see also|related|read more)[^\]]{0,200}\]')
# starts only at the start of a line or after a full stop, otherwise the regex is tried from every character
contributed = re.compile(r'(?im)(?:^|(?<=\.))[^.\n]{0,80}\bcontributed to this (?:story|report)\.?')
tweet_source = re.compile(r'pic\.twitter\.com/\w+|—\s?[^()\n]{1,60}\(@\w+\)\s+\w+ \d{1,2}, \d{4}')
url = re.compile(r'https?://\S+|www\.\S+')
email = re.compile(r'\S+@\S+\.\w+')
handle = re.compile(r'(?<!\w)@\w+')
hashtag = re.compile(r'(?<!\w)#(\w+)')
symbols = re.compile(r'[�\U0001F000-\U0001FAFF☀-➿️]|\*\*|(?<!\S)#+(?!\w)')
bullet = re.compile(r'[•▪●]')
glued_sentence = re.compile(r'(?<=[a-z][.!?])(?=[A-Z][a-z])')  # "Canada.July" -> "Canada. July"
sentence_end = re.compile(r'(?<=[.!?])\s+|(?<=[a-z][.!?])(?=[A-Z])')  # cnn texts often lack the space


# Remove page furniture and article metadata, and line above video with metadata
def remove_junk_lines(text: str) -> str:
    lines = [line.strip() for line in text.split("\n")]
    kept = []
    skip_next = False
    for line in lines:
        if skip_next:
            skip_next = False
            continue
        if line.lower() == "image copyright":
            skip_next = True
            continue
        if duration.match(line):
            if kept:
                kept.pop()
            continue
        if junk_lines.match(line) or credit_line.search(line) or byline.match(line) or json_line.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


# clean the text
def clean_body(text: str) -> str:
    text = inline_tags.sub("", text)
    text = other_tags.sub(" ", text)
    text = html.unescape(text)
    text = remove_junk_lines(text)
    text = photo_credit.sub(" ", text)
    text = copyright_notice.sub(" ", text)
    text = site_notice.sub(" ", text)
    text = contributed.sub(" ", text)
    text = tweet_source.sub(" ", text)
    text = url.sub(" ", text)
    text = email.sub(" ", text)
    text = handle.sub(" ", text)
    text = hashtag.sub(r"\1", text)
    text = symbols.sub("", text)
    text = bullet.sub(" ", text)
    text = glued_sentence.sub(" ", text)

    return " ".join(text.split())


# concat the title with article text when not already included
def normalize_text(title: str | None, text: str | None) -> str:
    title = clean_body(title or "")
    text = clean_body(text or "")
    if not title or text.lower().startswith(title.lower()):
        return text
    if title[-1] in ".!?":
        return f"{title} {text}"
    return f"{title}. {text}"


# the first max_words words of the text, e.g. the model input of long articles
def first_words(text: str, max_words: int) -> str:
    return " ".join(text.split()[:max_words])


# chunks of max_tokens tokens of the tokenizer, neighbouring chunks overlap by stride tokens, returns the chunks and
# the number of tokens of every chunk
def split_into_chunks(text: str, tokenizer, max_tokens: int = 500, stride: int = 50) -> tuple[list[str], list[int]]:
    token_ids = tokenizer.encode(text or "", add_special_tokens=False)
    if not token_ids:
        return [""], [0]
    chunks = []
    num_of_tokens = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        chunks.append(tokenizer.decode(token_ids[start:end], skip_special_tokens=True))
        num_of_tokens.append(end - start)
        if end == len(token_ids):
            break
        start = end - stride
    return chunks, num_of_tokens
