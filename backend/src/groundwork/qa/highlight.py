"""Supporting-sentence highlighting: which sentences of a cited passage back the answer.

For every answer sentence that cites a passage, the passage sentences that share its numbers or most
of its content words are highlighted. Only answer sentences that nothing matches fall back to
embedding similarity, when an embedding function is given. Offsets are character positions in the
passage text exactly as the API returns it (`excerpt`), so a client can slice it directly.
"""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal

# Tuned on the Northwind and SEC corpora (see tests/unit/test_highlight.py):
#
# A passage sentence passes when it shares a distinctive number with the answer sentence (an amount,
# a percentage, a decimal, or any number of 10 or more that is not a year), or a plain number plus
# a content word, or at least MIN_SHARED_WORDS content words covering MIN_WORD_RATIO of the answer
# sentence's content words. Two shared words alone would match half of any filing; requiring 40% of
# the answer sentence's words keeps those coincidences out while a paraphrase still gets through.
MIN_SHARED_WORDS = 2
MIN_WORD_RATIO = 0.4
# Of the passing sentences, those scoring at least this share of the best one are kept too: an
# answer sentence that sums up two bullets ("€180 a night, €220 in capitals") highlights both.
RELATIVE_TO_BEST = 0.6
# The embedding fallback's cosine threshold, set for BAAI/bge-small-en-v1.5, whose scores are
# compressed: unrelated sentences from one document often score 0.5 to 0.65, paraphrases 0.75 up.
MIN_SIMILARITY = 0.75

_ABBREVIATIONS = frozenset(
    {"Mr", "Mrs", "Ms", "Messrs", "Dr", "Jr", "Sr", "Inc", "Co", "Corp", "Ltd", "No", "St", "vs"}
)
# The end of a sentence: punctuation, closing quotes or emphasis, then any citations that belong
# to it, then whitespace before something that starts a sentence.
_SENTENCE_END = re.compile(
    r"[.!?][\"'\u201d\u2019)*_]*(?:[ \t]*\[\d+\])*(?P<gap>\s+)(?=[\"'\u201c\u2018(*_]*[A-Z0-9])"
)
_WORD_BEFORE = re.compile(r"([A-Za-z]+)$")
# A line that starts a Markdown block of its own: list item, quote, heading or table row.
_BLOCK_LINE = re.compile(r"[ \t]*(?:[-*+>]|\d+[.)]|#{1,6}|\|)(?:\s|$)")
_LEADING_MARKER = re.compile(r"(?:[-*+>]|\d+[.)]|#{1,6}|\|)[ \t]+")
_CITATION = re.compile(r"\[(\d+)\]")

_NUMBER = re.compile(
    r"(?<![\w.,])(?P<currency>[$€£][ \t]?)?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?P<frac>[¼½¾])?(?![\w])(?P<percent>[ \t]?(?:%|percent\b|per cent\b))?"
)
_FRACTIONS = {"¼": Decimal("0.25"), "½": Decimal("0.5"), "¾": Decimal("0.75")}
_NUMBER_WORD_TEXT = "zero one two three four five six seven eight nine ten eleven twelve"
_NUMBER_WORDS = {word: str(value) for value, word in enumerate(_NUMBER_WORD_TEXT.split())}
_WORD = re.compile(r"[a-z]+")
_STOPWORD_TEXT = """a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down during each few for
from further had has have having he her here hers him his how i if in into is it its itself just may
me might more most must my no nor not now of off on once only or other our ours out over own per
same shall she should so some such than that the their theirs them then there these they this
those through to too under until up upon very was we were what when where which while who whom why
will with would you your yours"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())


@dataclass(frozen=True)
class Span:
    """Character offsets into the passage text: `passage_text[start:end]` is highlighted."""

    start: int
    end: int


@dataclass(frozen=True)
class _Features:
    numbers: frozenset[str]
    distinctive: frozenset[str]
    words: frozenset[str]


def supporting_spans(
    answer: str,
    source_id: int,
    passage_text: str,
    embed: Callable[[list[str]], list[list[float]]] | None = None,
    *,
    min_similarity: float = MIN_SIMILARITY,
) -> list[Span]:
    """The passage sentences supporting the answer sentences that cite `[source_id]`, merged where
    they overlap or touch, in order. Empty when nothing supports them."""
    claims = []
    for start, end in _sentences(answer):
        sentence = answer[start:end]
        if str(source_id) in _CITATION.findall(sentence):
            claims.append(_CITATION.sub(" ", sentence))
    if not claims:
        return []

    candidates = _sentences(passage_text)
    features = [_features(passage_text[start:end]) for start, end in candidates]
    chosen: set[tuple[int, int]] = set()
    unmatched = []
    for claim in claims:
        matches = _deterministic(_features(claim), features)
        if matches:
            chosen.update(candidates[index] for index in matches)
        else:
            unmatched.append(claim)

    if unmatched and embed is not None and candidates:
        texts = [passage_text[start:end] for start, end in candidates]
        vectors = embed(unmatched + texts)
        claim_vectors, passage_vectors = vectors[: len(unmatched)], vectors[len(unmatched) :]
        for claim_vector in claim_vectors:
            scores = [_cosine(claim_vector, vector) for vector in passage_vectors]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[best] >= min_similarity:
                chosen.add(candidates[best])

    return _merge(sorted(chosen), passage_text)


def _deterministic(claim: _Features, passage: Sequence[_Features]) -> list[int]:
    """Indexes of the passage sentences that support the claim, best ones only."""
    scored = []
    for index, sentence in enumerate(passage):
        shared_numbers = claim.numbers & sentence.numbers
        shared_words = claim.words & sentence.words
        word_ratio = len(shared_words) / len(claim.words) if claim.words else 0.0
        passes = (
            bool(claim.distinctive & sentence.distinctive)
            or (bool(shared_numbers) and bool(shared_words))
            or (len(shared_words) >= MIN_SHARED_WORDS and word_ratio >= MIN_WORD_RATIO)
        )
        if passes:
            scored.append((len(shared_numbers) + word_ratio, index))
    if not scored:
        return []
    best = max(score for score, _ in scored)
    return [index for score, index in scored if score >= RELATIVE_TO_BEST * best]


def _sentences(text: str) -> list[tuple[int, int]]:
    """Sentence spans in `text`, trimmed of whitespace and Markdown block markers."""
    spans = []
    for block_start, block_end in _blocks(text):
        position = block_start
        for match in _SENTENCE_END.finditer(text, block_start, block_end):
            word = _WORD_BEFORE.search(text, block_start, match.start())
            if word and (word[1] in _ABBREVIATIONS or (len(word[1]) == 1 and word[1].isupper())):
                continue
            spans.append((position, match.start("gap")))
            position = match.end()
        spans.append((position, block_end))
    trimmed = (_trim(text, start, end) for start, end in spans)
    return [(start, end) for start, end in trimmed if start < end]


def _blocks(text: str) -> list[tuple[int, int]]:
    """Paragraphs, list items, headings and table rows. Other single newlines are hard wraps."""
    blocks = []
    start = 0
    position = 0
    previous_is_block_line = False
    for line in text.splitlines(keepends=True):
        is_blank = not line.strip()
        is_block_line = bool(_BLOCK_LINE.match(line))
        if position > start and (is_blank or is_block_line or previous_is_block_line):
            blocks.append((start, position))
            start = position
        # A list item or quote can wrap onto plain lines; a heading or table row cannot.
        stripped = line.lstrip()
        previous_is_block_line = stripped.startswith(("#", "|"))
        position += len(line)
    blocks.append((start, len(text)))
    return [(s, e) for s, e in blocks if text[s:e].strip()]


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    marker = _LEADING_MARKER.match(text, start, end)
    if marker:
        start = marker.end()
    while end > start and (text[end - 1].isspace() or text[end - 1] == "|"):
        end -= 1
    return start, end


def _features(sentence: str) -> _Features:
    numbers = set()
    distinctive = set()
    for match in _NUMBER.finditer(sentence):
        value = Decimal(match["int"].replace(",", "")) + Decimal(match["dec"] or 0)
        value += _FRACTIONS.get(match["frac"] or "", Decimal(0))
        canonical = f"{value.normalize():f}"
        numbers.add(canonical)
        is_year = match["dec"] is None and 1900 <= value <= 2100
        if (
            match["currency"]
            or match["percent"]
            or match["dec"]
            or match["frac"]
            or (value >= 10 and not is_year)
        ):
            distinctive.add(canonical)
    words = set()
    for word in _WORD.findall(sentence.lower()):
        if word in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[word])
        elif word not in _STOPWORDS and len(word) > 2:
            words.add(_stem(word))
    return _Features(frozenset(numbers), frozenset(distinctive), frozenset(words))


def _stem(word: str) -> str:
    """Strip common inflections, so "expenses", "expensed" and "expense" match."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def _merge(spans: list[tuple[int, int]], text: str) -> list[Span]:
    """Join spans that overlap or are separated only by whitespace."""
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and (start <= merged[-1][1] or not text[merged[-1][1] : start].strip()):
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [Span(start, end) for start, end in merged]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0
