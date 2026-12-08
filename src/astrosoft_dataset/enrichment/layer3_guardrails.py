"""Deterministic checks applied to every model-extracted Layer 3 event."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Collection

from .merge_events import date_interval
from .schema import EVENT_TYPE_COVERS, EVENT_TYPES, MIN_CONFIDENCE, MONTH_NAMES

SOURCE = "wikipedia_llm"
SOURCE_BLOCKS = ("adb_biography", "wikipedia_article")
# How the model arrived at a date, and the flag the event carries for it.
_DATE_BASES = {"stated": None, "approximate": "approximate_date", "computed": "computed_date"}
# Short enough for a list entry such as "1976: Bella", which is a whole event.
_QUOTE_LENGTH = range(8, 401)
_POLARITIES = {"positive", "negative", "neutral"}
_DATE_FORMS = {"year": r"\d{4}", "month": r"\d{4}-\d{2}", "day": r"\d{4}-\d{2}-\d{2}"}
_FOLDS = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "′": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})
# A full stop after an initial or a short title ("U.S.", "St.", "Jr.") does not end a sentence.
_SENTENCE_END = re.compile(r"(?<!\b[A-Za-z])(?<!\b[A-Z][a-z])[.!?]\s")
_WORD = re.compile(r"[^\W\d_]+")

# Explicit age and relative-time offset patterns for computed dates (matched after diacritic stripping).
_NUM_EN = (
    r"(?:\d{1,3}|(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundred)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_AGE_WORD_EN = (
    r"(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_AGE_NUM_EN = rf"(?:[1-9]\d?|{_AGE_WORD_EN})"
_NON_AGE_LOOKAHEAD = (
    r"(?![:./-]\d|\s*%)"
    r"(?!\s+(?:[ap]\.?m\.?(?=\W|$)|(?:of|times|percent|million|billion|thousand|hundred|dozen|"
    r"cm|mm|km|kg|mg|g|m|lbs?|oz|ft|yd|yds|mi|mph|kph|meters?|metres?|feet|inches|miles|yards|"
    r"acres|hectares|liters?|litres?|gallons?|pounds|dollars|euros|cents|pence|points?|goals?|"
    r"runs?|wins?|losses?|games?|matches?|sets?|rounds?|laps?|votes?|seats?|steps?|stories|"
    r"floors?|rooms?|beds?|people|men|women|students|players|guests|minutes?|hours?|seconds?|"
    r"hrs?|mins?|secs?|degrees?|o'clock)\b))"
)
_ORD_EN = (
    r"(?:\d{1,3}(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
    r"nineteenth|twentieth|thirtieth)"
)
_SING_EN = r"(?:a|an|one)"
_UNIT_EN = r"(?:years?|months?|weeks?|days?|decades?)"
_OFFSET_EN = r"(?:later|earlier|before|after|afterwards?|previously|prior|ago|hence|on)"

_NUM_FR = (
    r"(?:\d{1,3}|(?:deux|trois|quatre|cinq|six|sept|huit|neuf|dix|onze|douze|treize|quatorze|"
    r"quinze|seize|vingt|trente|quarante|cinquante|soixante)"
    r"(?:[-\s]+(?:et[-\s]+)?(?:un|une|deux|trois|quatre|cinq|six|sept|huit|neuf))?)"
)
_ORD_FR = r"(?:premi(?:er|ere)|deuxieme|troisieme|quatrieme|cinquieme|sixieme|septieme|huitieme|neuvieme|dixieme)"
_SING_FR = r"(?:un|une)"
_UNIT_FR = r"(?:ans?|annees?|mois|semaines?|jours?|decennies?)"
_OFFSET_FR = r"(?:plus\s+tard|plus\s+tot|apres|avant|auparavant)"

_NUM_NO = (
    r"(?:\d{1,3}|to|tre|fire|fem|seks|sju|syv|atte|ni|ti|elleve|tolv|tretten|fjorten|femten|"
    r"seksten|sytten|atten|nitten|tjue|tyve|tretti|førti|femti)"
)
_ORD_NO = r"(?:første|andre|tredje|fjerde|femte|sjette|sjuende|syvende|attende|niende|tiende)"
_SING_NO = r"(?:en|et|ett)"
_UNIT_NO = r"(?:ar|maneder?|uker?|dager?|tiar)"
_OFFSET_NO = r"(?:senere|seinere|etter(?:pa)?|før|tidligere)"

_NUM_IT = (
    r"(?:\d{1,3}|due|tre|quattro|cinque|sei|sette|otto|nove|dieci|undici|dodici|tredici|"
    r"quattordici|quindici|sedici|diciassette|diciotto|diciannove|venti|trenta|quaranta|cinquanta)"
)
_ORD_IT = r"(?:prim[oa]|second[oa]|terz[oa]|quart[oa]|quint[oa])"
_SING_IT = r"(?:un|una|un')"
_UNIT_IT = r"(?:ann[io]|mes[ei]|settiman[ae]|giorn[io]|decenn[io])"
_OFFSET_IT = r"(?:dopo|piu\s+tardi|prima|avanti|fa)"

_NUM_ES = r"(?:\d{1,3}|un|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)"
_OFFSET_ES = r"(?:mas\s+tarde|despues|antes)"

_NUM_PT = r"(?:\d{1,3}|um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez)"
_OFFSET_PT = r"(?:depois|antes|mais\s+tarde)"

_NUM_DE = r"(?:\d{1,3}|ein|eine|einen|zwei|drei|vier|funf|sechs|sieben|acht|neun|zehn)"
_OFFSET_DE = r"(?:spater|zuvor|vorher|danach)"

_NUM_NL = r"(?:\d{1,3}|een|twee|drie|vier|vijf|zes|zeven|acht|negen|tien)"
_OFFSET_NL = r"(?:later|eerder|daarna)"

# Month/day-level relative offset cues used to ground computed sub-year dates.
_SUBYEAR_OFFSET_CUE_PATTERNS = (
    re.compile(r"\b(?:the\s+)?(?:following|next|previous)\s+(?:month|week|day)\b", re.IGNORECASE),
    re.compile(r"\b(?:the\s+)?(?:month|week|day)\s+(?:following|after|before|later|earlier|prior)\b", re.IGNORECASE),
    re.compile(r"\b(?:that\s+same|the\s+same|same|that|later\s+that|earlier\s+that)\s+(?:month|week|day)\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_EN}|{_ORD_EN}|{_SING_EN})[-\s]+(?:months?|weeks?|days?)\s+{_OFFSET_EN}\b", re.IGNORECASE),
    re.compile(r"\b(?:le\s+mois|la\s+semaine|le\s+jour)\s+(?:suivante?|d'apres|d'avant|precedente?)\b", re.IGNORECASE),
    re.compile(r"\b(?:ce\s+meme\s+(?:mois|jour)|le\s+lendemain|la\s+veille)\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_FR}|{_SING_FR})[-\s]+(?:mois|semaines?|jours?)\s+{_OFFSET_FR}\b", re.IGNORECASE),
    re.compile(r"\b(?:(?:el|al)\s+(?:mes|dia)\s+siguiente|la\s+semana\s+siguiente|(?:ese|el)\s+mismo\s+(?:mes|dia))\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_ES}\s+(?:mes(?:es)?|semanas?|dias?)\s+{_OFFSET_ES}\b", re.IGNORECASE),
    re.compile(r"\b(?:(?:no\s+mes|na\s+semana|no\s+dia)\s+(?:seguinte|anterior)|(?:nesse|no)\s+mesmo\s+(?:mes|dia))\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_PT}\s+(?:mes(?:es)?|semanas?|dias?)\s+{_OFFSET_PT}\b", re.IGNORECASE),
    re.compile(r"\b(?:im\s+(?:selben|folgenden|gleichen|nachsten)\s+monat|am\s+(?:selben|folgenden|gleichen|nachsten)\s+tag|in\s+der\s+(?:selben|folgenden|nachsten)\s+woche)\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_DE}\s+(?:monate?|wochen?|tage?)\s+{_OFFSET_DE}\b", re.IGNORECASE),
    re.compile(r"\b(?:de\s+volgende|het\s+volgende|dezelfde)\s+(?:maand|week|dag)\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_NL}\s+(?:maanden?|weken?|dagen?)\s+{_OFFSET_NL}\b", re.IGNORECASE),
    re.compile(r"\b(?:il\s+mese|la\s+settimana|il\s+giorno)\s+(?:seguente|successiv[oa]|dopo|prima|precedente)\b", re.IGNORECASE),
    re.compile(r"\b(?:quel\s+mese|quel\s+giorno|il\s+giorno\s+dopo|il\s+giorno\s+seguente|l'indomani|la\s+vigilia)\b", re.IGNORECASE),
    re.compile(rf"(?:^|\b)(?:{_NUM_IT}|{_SING_IT})\s*(?:mes[ei]|settiman[ae]|giorn[io])\s+{_OFFSET_IT}\b", re.IGNORECASE),
    re.compile(r"\b(?:samme|pafølgende|det|neste)\s+(?:maned|maneden|uke|uken|dag|dagen)\b", re.IGNORECASE),
    re.compile(r"\b(?:maneden|uken|dagen)\s+(?:etter|før|deretter)\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_NO}|{_SING_NO})\s+(?:maneder?|uker?|dager?)\s+{_OFFSET_NO}\b", re.IGNORECASE),
)

_COMPUTED_CUE_PATTERNS = (
    *_SUBYEAR_OFFSET_CUE_PATTERNS,
    # Age cues (English, French, Norwegian, Italian, Spanish, Portuguese, German, Dutch)
    re.compile(
        rf"\b(?:(?:at|by)\s+(?:the\s+)?age(?:\s+of)?|aged)\s+"
        rf"(?:only\s+|just\s+|about\s+|around\s+|nearly\s+|almost\s+)?"
        rf"(?:{_NUM_EN}|{_SING_EN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bat\s+(?:only\s+|just\s+|about\s+|around\s+|nearly\s+|almost\s+)?"
        rf"{_AGE_NUM_EN}\b{_NON_AGE_LOOKAHEAD}",
        re.IGNORECASE,
    ),
    re.compile(rf"\b(?:{_NUM_EN}|{_SING_EN})[-\s]+years?(?:[-\s]+old|\s+of\s+age)\b", re.IGNORECASE),
    re.compile(
        rf"\b(?:was|were|turned)\s+"
        rf"(?:only\s+|just\s+|about\s+|around\s+|nearly\s+|almost\s+|still\s+|then\s+)?"
        rf"{_AGE_NUM_EN}\b{_NON_AGE_LOOKAHEAD}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:a\s+l'age\s+de|agee?\s+de)\s+(?:seulement\s+|environ\s+|pres\s+de\s+)?(?:{_NUM_FR}|{_SING_FR})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\ba\s+(?:{_NUM_FR}|{_SING_FR})\s+ans?\b", re.IGNORECASE),
    re.compile(rf"\b(?:i\s+en\s+alder\s+av|som)\s+{_NUM_NO}(?:\s+ar|\s*-aring)?\b", re.IGNORECASE),
    re.compile(rf"\b(?:han|hun|de|jeg)\s+var\s+(?:bare\s+|kun\s+)?{_NUM_NO}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_NO}\s+ar\s+gammel\b", re.IGNORECASE),
    re.compile(rf"\b(?:all'eta\s+di|eta\s+di)\s+(?:soli\s+|appena\s+)?(?:{_NUM_IT}|{_SING_IT})\b", re.IGNORECASE),
    re.compile(rf"\ba\s+(?:{_NUM_IT}|{_SING_IT})\s+ann[io]\b", re.IGNORECASE),
    re.compile(r"\b(?:a\s+los|con)\s+\d{1,3}\s+anos\b", re.IGNORECASE),
    re.compile(r"\baos\s+\d{1,3}\s+anos\b", re.IGNORECASE),
    re.compile(r"\b(?:mit\s+\d{1,3}\s+jahren|im\s+alter\s+von\s+\d{1,3})\b", re.IGNORECASE),
    re.compile(r"\bop\s+\d{1,3}[-\s]+jarige\s+leeftijd\b", re.IGNORECASE),
    # Numeric / ordinal duration & offset phrases (EN/FR/NO/IT/ES/PT/DE/NL)
    re.compile(rf"\b(?:{_NUM_EN}|{_ORD_EN})[-\s]+{_UNIT_EN}\b", re.IGNORECASE),
    re.compile(rf"\bfor\s+{_SING_EN}\s+{_UNIT_EN}\b", re.IGNORECASE),
    re.compile(rf"\b{_SING_EN}\s+{_UNIT_EN}\s+{_OFFSET_EN}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_FR}|{_ORD_FR})[-\s]+{_UNIT_FR}\b", re.IGNORECASE),
    re.compile(rf"\b(?:pendant|durant|pour)\s+{_SING_FR}\s+{_UNIT_FR}\b", re.IGNORECASE),
    re.compile(rf"\b{_SING_FR}\s+{_UNIT_FR}\s+{_OFFSET_FR}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_NO}|{_ORD_NO})[-\s]+{_UNIT_NO}\b", re.IGNORECASE),
    re.compile(rf"\b(?:i|for)\s+{_SING_NO}\s+{_UNIT_NO}\b", re.IGNORECASE),
    re.compile(rf"\b{_SING_NO}\s+{_UNIT_NO}\s+{_OFFSET_NO}\b", re.IGNORECASE),
    re.compile(rf"\b(?:{_NUM_IT}|{_ORD_IT})[-\s]+{_UNIT_IT}\b", re.IGNORECASE),
    re.compile(rf"\bper\s+{_SING_IT}\s+{_UNIT_IT}\b", re.IGNORECASE),
    re.compile(rf"(?:^|\b){_SING_IT}\s*{_UNIT_IT}\s+{_OFFSET_IT}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_ES}\s+(?:anos?|decadas?)\s+{_OFFSET_ES}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_PT}\s+(?:anos?|decadas?)\s+{_OFFSET_PT}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_DE}\s+(?:jahre?|jahrzehnte?)\s+{_OFFSET_DE}\b", re.IGNORECASE),
    re.compile(rf"\b{_NUM_NL}\s+(?:jaar|jaren)\s+{_OFFSET_NL}\b", re.IGNORECASE),
    # Demonstrative / relative time anchors (EN/FR/NO/IT/ES/PT/DE/NL)
    re.compile(
        r"\b(?:the\s+)?(?:following|next|previous)\s+"
        r"(?:year|january|february|march|april|june|july|august|"
        r"september|october|november|december)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:the\s+)?(?:following|next|previous)\s+May\b"),
    re.compile(r"\b(?:the\s+)?year\s+(?:following|after|before|later|earlier|prior)\b", re.IGNORECASE),
    re.compile(r"\b(?:that\s+same|the\s+same|same|that)\s+year\b", re.IGNORECASE),
    re.compile(r"\b(?:l'annee|l'an)\s+(?:suivante?|d'apres|d'avant|precedente?)\b", re.IGNORECASE),
    re.compile(r"\b(?:la\s+meme\s+annee|cette\s+meme\s+annee|cette\s+annee-la|l'annee\s+d'apres)\b", re.IGNORECASE),
    re.compile(r"\bderetter\b", re.IGNORECASE),
    re.compile(r"\b(?:samme|pafølgende|det)\s+(?:ar|aret)\b", re.IGNORECASE),
    re.compile(r"\baret\s+(?:etter|før|deretter)\b", re.IGNORECASE),
    re.compile(r"\bneste\s+(?:ar|januar|februar|mars|april|mai|juni|juli|august|september|oktober|november|desember)\b", re.IGNORECASE),
    re.compile(r"\bl'anno\s+(?:seguente|successiv[oa]|dopo|prima|precedente)\b", re.IGNORECASE),
    re.compile(r"\b(?:lo\s+stesso\s+anno|quell'anno)\b", re.IGNORECASE),
    re.compile(r"\b(?:(?:ese|el)\s+mismo\s+ano|(?:al|el)\s+ano\s+siguiente)\b", re.IGNORECASE),
    re.compile(r"\b(?:(?:nesse|no)\s+mesmo\s+ano|no\s+ano\s+seguinte)\b", re.IGNORECASE),
    re.compile(r"\bim\s+(?:selben|folgenden|gleichen|nachsten)\s+jahr\b", re.IGNORECASE),
    re.compile(r"\b(?:in\s+hetzelfde|het\s+volgende)\s+jaar\b", re.IGNORECASE),
)


def fold(text: str) -> str:
    """The form both a quote and its source take before they are compared."""
    text = unicodedata.normalize("NFKC", text).translate(_FOLDS)
    return re.sub(r"\s+", " ", text).strip()


def _strip_diacritics(text: str) -> str:
    """Decompose with NFKD and drop combining marks so accented text matches ASCII patterns."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _norm_entity(text: str) -> str:
    """Fold typography/whitespace, strip accents/diacritics, and casefold."""
    stripped = _strip_diacritics(fold(text))
    return re.sub(r"\s+", " ", stripped).strip().casefold()


def _has_computed_cue(folded_quote: str) -> bool:
    """Return True if the quote contains an explicit age or relative-time offset cue."""
    normalized = _strip_diacritics(folded_quote)
    return any(pattern.search(normalized) for pattern in _COMPUTED_CUE_PATTERNS)


def _has_subyear_offset_cue(folded_quote: str) -> bool:
    """Return True if the quote contains an explicit month/week/day-level relative offset cue."""
    normalized = _strip_diacritics(folded_quote)
    return any(pattern.search(normalized) for pattern in _SUBYEAR_OFFSET_CUE_PATTERNS)


def _context(source: str, start: int, end: int) -> str:
    """The quote together with the sentence before and the sentence after it."""
    ends = [match.end() for match in _SENTENCE_END.finditer(source)]
    before = bisect_right(ends, start) - 2
    after = bisect_left(ends, end) + 1
    return source[ends[before] if before >= 0 else 0:ends[after] if after < len(ends) else len(source)]


def _states_month_day(context: str, date: str) -> bool:
    """Return True if context states the month (and day if present) of a sub-year date."""
    _, *rest = date.split("-")
    if not rest:
        return True
    month = int(rest[0])
    words = set(_WORD.findall(context.casefold()))
    if not (words & MONTH_NAMES[month]):
        return False
    return len(rest) == 1 or bool(re.search(rf"(?<!\d)0?{int(rest[1])}(?!\d)", context))


def _states_date(context: str, date: str) -> bool:
    year, *rest = date.split("-")
    year_int = int(year)
    year_match = re.search(rf"(?<!\d){year}(?!\d)", context) or (
        year_int > 0 and re.search(rf"(?<!\d){year_int - 1:04d}[-/]{year[2:]}(?!\d)", context)
    )
    if not year_match:
        return False
    if not rest:
        return True
    month = int(rest[0])
    numeric = rf"(?<!\d)(?:\d{{1,2}}[./]0?{month}[./]{year}|{year}-0?{month}(?!\d)|0?{month}/\d{{1,2}}/{year})"
    words = set(_WORD.findall(context.casefold()))
    if not (words & MONTH_NAMES[month] or re.search(numeric, context)):
        return False
    return len(rest) == 1 or bool(re.search(rf"(?<!\d)0?{int(rest[1])}(?!\d)", context))


def check_event(
    raw: object, blocks: dict[str, str], lifetime: tuple[int, int], death_years: Collection[int] = ()
) -> tuple[dict | None, str]:
    """Return (canonical event, "") or (None, rejection reason).

    ``blocks`` maps each source block name to its text as sent to the model.
    ``lifetime`` is the (first, last) year an event date may fall in.
    """
    if not isinstance(raw, dict):
        return None, "invalid_schema"
    kind, precision, date = raw.get("event_type"), raw.get("date_precision"), raw.get("date")
    quote, block, confidence = raw.get("quote"), raw.get("source_block"), raw.get("confidence")
    summary, entity = raw.get("summary"), raw.get("entity_key")
    basis = raw.get("date_basis", "stated")
    if (
        kind not in EVENT_TYPE_COVERS
        or precision not in _DATE_FORMS
        or raw.get("polarity") not in _POLARITIES
        or block not in SOURCE_BLOCKS
        or not isinstance(date, str)
        or not re.fullmatch(_DATE_FORMS[precision], date)
        or not isinstance(quote, str)
        or not isinstance(summary, str) or not summary.strip()
        or not (entity is None or isinstance(entity, str))
        or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
        or basis not in _DATE_BASES
    ):
        return None, "invalid_schema"
    try:
        date_interval(date, precision)
    except ValueError:
        return None, "invalid_schema"

    source, folded = fold(blocks.get(block, "")), fold(quote)
    starts = [match.start() for match in re.finditer(re.escape(folded), source)]
    if not starts or len(folded) not in _QUOTE_LENGTH:
        return None, "quote_not_found"
    # A short quote can occur more than once; any occurrence may be the dated one.
    if any(_states_date(_context(source, start, start + len(folded)), date) for start in starts):
        if basis == "computed":
            # Model labeled a stated date as computed; demote and apply stated lifetime rules.
            basis = "stated"
        year = int(date[:4])
        if year < lifetime[0] or (year > lifetime[1] and not (kind == "death_self" and year <= lifetime[1] + 1)):
            return None, "out_of_lifetime"
    elif basis == "stated" and precision == "year" and _has_computed_cue(folded):
        # Model omitted date_basis="computed" despite relying on an explicit age/offset cue.
        basis = "computed"
    elif basis != "computed":
        return None, "date_not_in_quote"
    if basis == "computed":
        # The text does not state the full date, so check lifetime plausibility and grounding.
        if not lifetime[0] <= int(date[:4]) <= lifetime[1]:
            return None, "computed_out_of_range"
        if precision != "year":
            if not (
                any(_states_month_day(_context(source, start, start + len(folded)), date) for start in starts)
                or _has_subyear_offset_cue(folded)
            ):
                return None, "invalid_schema"
        elif not _has_computed_cue(folded):
            return None, "computed_no_cue"
    # Known death years can disagree between sources; matching any of them is enough.
    if kind == "death_self" and death_years and all(abs(int(date[:4]) - year) > 1 for year in death_years):
        return None, "death_mismatch"
    flags = [flag for flag in (_DATE_BASES[basis], "low_confidence" if confidence < MIN_CONFIDENCE else None) if flag]
    return {
        "event_type": kind,
        "date": date,
        "date_precision": precision,
        "polarity": raw["polarity"],
        "summary": summary.strip(),
        "entity_key": (entity or "").strip() or None,
        "sources": [SOURCE],
        "confidence": confidence,
        "evidence": [{"source": SOURCE, "quote": quote, "source_block": block}],
        "dedupe_family": EVENT_TYPES[kind],
        "qa_flags": flags,
    }, ""


def _dates_compatible(left: str, right: str) -> bool:
    return left == right or left.startswith(right) or right.startswith(left)


def check_events(
    raw_events: list, blocks: dict[str, str], lifetime: tuple[int, int], death_years: Collection[int] = ()
) -> tuple[list[dict], list[dict], Counter[str]]:
    """Return the accepted events, the rejected ones with a reason, and reason counts."""
    accepted, rejected = [], []
    counts: Counter[str] = Counter()
    seen_unnamed: set[tuple] = set()
    kept_named: dict[tuple[str, str, str], list[tuple[int, dict, object]]] = {}
    kept_death: tuple[int, dict, object] | None = None

    def reject(rej_reason: str, rej_raw: object) -> None:
        counts[rej_reason] += 1
        rejected.append({"reason": rej_reason, "event": rej_raw})

    for raw in raw_events:
        event, reason = check_event(raw, blocks, lifetime, death_years)
        if event is None:
            reject(reason, raw)
            continue
        # The two blocks, adjacent chunks and the two readers can state the same event
        # twice. Death is unique per person; named events match within the year when
        # dates agree or one refines the other; unnamed events are compared by quote.
        if event["event_type"] == "death_self":
            if kept_death is None:
                kept_death = (len(accepted), event, raw)
                accepted.append(event)
            else:
                idx, prev_event, prev_raw = kept_death
                if len(event["date"]) > len(prev_event["date"]):
                    accepted[idx] = event
                    kept_death = (idx, event, raw)
                    reject("duplicate", prev_raw)
                else:
                    reject("duplicate", raw)
        elif event["entity_key"]:
            bucket_key = (event["event_type"], event["date"][:4], _norm_entity(event["entity_key"]))
            entries = kept_named.setdefault(bucket_key, [])
            match_pos = next(
                (i for i, (_, prev_event, _) in enumerate(entries) if _dates_compatible(prev_event["date"], event["date"])),
                None,
            )
            if match_pos is None:
                entries.append((len(accepted), event, raw))
                accepted.append(event)
            else:
                idx, prev_event, prev_raw = entries[match_pos]
                if len(event["date"]) > len(prev_event["date"]):
                    accepted[idx] = event
                    entries[match_pos] = (idx, event, raw)
                    reject("duplicate", prev_raw)
                else:
                    reject("duplicate", raw)
        else:
            key = (event["event_type"], event["date"], "quote", fold(event["evidence"][0]["quote"]))
            if key in seen_unnamed:
                reject("duplicate", raw)
            else:
                seen_unnamed.add(key)
                accepted.append(event)
    return accepted, rejected, counts
