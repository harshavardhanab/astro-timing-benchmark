"""Parse dated Astro-Databank event strings into layer-one records."""

import re
import unicodedata
from datetime import date

from .schema import EVENT_TYPES, is_foreign_residence

_MONTHS = {
    name: month
    for month, name in enumerate(
        "january february march april may june july august september october november december".split(),
        start=1,
    )
}
_MONTH_DATE = rf"(?P<month>{'|'.join(_MONTHS)})\s+(?P<year>[0-9]{{4}})\b"
_DATE_PATTERNS = (
    ("day", re.compile(rf"\b(?P<day>[0-9]{{1,2}})\s+{_MONTH_DATE}", re.I)),
    ("month", re.compile(rf"\b{_MONTH_DATE}", re.I)),
    ("year", re.compile(r"\b(?P<year>1[5-9][0-9]{2}|20[0-2][0-9])\b")),
)
_TIME = re.compile(r"\b(?:at\s+)?\d{1,2}:\d{2}(?:\s*[ap]\.?m\b\.?)?(?!\w)", re.I)
_DETAIL = re.compile(r"\s*\(((?:[^()]|\([^()]*\))*)\)\s*$")
_APPROXIMATE = re.compile(r"(?:\b(?:circa|c\.)|\?)\s*$", re.I)
_YEAR_RANGE_END = re.compile(r"\s*[-–—]\s*[0-9]{4}\b")
# What ADB appends after the date: "at 12:00 noon in Atlanta, GA" (the clock time is already gone).
_TIME_AND_PLACE = re.compile(r"(?:noon|midnight)?\s*(?:\bin\s+\S.*)?", re.I)
_CONFINED = re.compile(
    r"\b(?:(?:im)?prison\w*|jail\w*|arrest\w*|incarcerat\w*|detention|detained|intern(?:ed|ment)"
    r"|sentenced?|captured|(?:concentration|labou?r|pow) camp)\b",
    re.I,
)
_HOSPITALIZED = re.compile(
    r"\b(?:hospital\w*|rehab\w*|clinic|asylum|sanatorium|sanitarium|psychiatric|mental institution)\b",
    re.I,
)
_LABELS = {
    "relationship : marriage": ("marriage", "positive"),
    "work : published/ exhibited/ released": ("creative_work_published", "positive"),
    "work : prize": ("award_recognition", "positive"),
    "work : great achievement": ("award_recognition", "positive"),
    "social : great publicity": ("award_recognition", "positive"),
    "work : new job": ("career_milestone", "positive"),
    "work : new career": ("career_milestone", "positive"),
    "work : gain social status": ("career_milestone", "positive"),
    "work : begin major project": ("career_milestone", "positive"),
    "work : retired": ("career_milestone", "neutral"),
    "work : fired/ laid off": ("career_setback", "negative"),
    "work : fired/ laid off/ quit": ("career_setback", "negative"),
    "work : start business": ("career_milestone", "positive"),
    "work : contracts, agreements": ("career_milestone", "neutral"),
    "work : end major project": ("career_milestone", "neutral"),
    "social : secrets revealed": ("scandal_disgrace", "negative"),
    "family : parents divorced": ("family_origin_event", "negative"),
    "family trauma": ("family_origin_event", "negative"),
    "relationship : extramarital affair": ("romance_affair", "neutral"),
    "social : begin travel": ("foreign_travel_study", "neutral"),
    "social : acquired citizenship": ("foreign_settlement", "neutral"),
    "misc. : changed name": ("identity_name_change", "neutral"),
    "misc. : mystical experience": ("spiritual_religious_milestone", "positive"),
    "crime : law suit": ("litigation_dispute", "negative"),
    "crime : assault/ battery perpetration": ("crime_perpetration", "negative"),
    "crime : sex perpetration/ rape": ("crime_perpetration", "negative"),
    "crime : kidnap perpetration": ("crime_perpetration", "negative"),
    "crime : child sexual abuse perpetration": ("crime_perpetration", "negative"),
    "financial crime perpetration": ("crime_perpetration", "negative"),
    "social crime perpetration": ("crime_perpetration", "negative"),
    "crime : assault/ battery victimization": ("accident_surgery_trauma", "negative"),
    "crime : sex victimization/ rape": ("accident_surgery_trauma", "negative"),
    "health : violent trauma": ("accident_surgery_trauma", "negative"),
    "health : job related injury": ("accident_surgery_trauma", "negative"),
    "health : acute illness": ("health_illness", "negative"),
    "health : chronic illness": ("health_illness", "negative"),
    "financial : gain significant money": ("financial_gain", "positive"),
    "financial : best period": ("financial_gain", "positive"),
    "financial : lose significant money": ("financial_loss", "negative"),
    "financial : worst period": ("financial_loss", "negative"),
    "financial : bankruptcy": ("financial_loss", "negative"),
    "financial : inherited money": ("inheritance_legacy", "positive"),
    "family : adopted by parent": ("family_origin_event", "neutral"),
    "financial : buy/ sell property": ("property_home_event", "neutral"),
    "work : lose social status": ("career_setback", "negative"),
    "family : adopted a child": ("child_birth", "positive"),
    "relationship : divorce dates": ("divorce_separation", "negative"),
    "relationship : end significant relationship": ("divorce_separation", "negative"),
    "relationship : begin significant relationship": ("romance_affair", "neutral"),
    "death of mate": ("spouse_loss", "negative"),
    "social : joined group": ("partnership_alliance", "neutral"),
    "death of father": ("father_loss_or_crisis", "negative"),
    "death of mother": ("mother_loss_or_crisis", "negative"),
    "death of sibling": ("sibling_event", "negative"),
    "death of child": ("child_loss", "negative"),
    "family : change residence": ("property_home_event", "neutral"),
    "crime : trial dates": ("litigation_dispute", "negative"),
    "crime : homicide perpetration": ("crime_perpetration", "negative"),
    "crime : arrest": ("imprisonment_exile", "negative"),
    "social : begin a program of study": ("education_milestone", "positive"),
    "social : end a program of study": ("education_milestone", "positive"),
    "health : medical diagnosis": ("health_illness", "negative"),
    "health : medical procedure": ("accident_surgery_trauma", "negative"),
    "health : accident": ("accident_surgery_trauma", "negative"),
    "health : accident (non-fatal)": ("accident_surgery_trauma", "negative"),
    "financial : gain": ("financial_gain", "positive"),
    "financial : loss": ("financial_loss", "negative"),
}


def _mapping(label: str, detail: str | None, birth_place: str) -> tuple[str, str]:
    key = re.sub(r"\s*:\s*", " : ", label.casefold().strip())
    key = re.sub(r"\s*/\s*", "/ ", key)
    if key in {"death, cause unspecified", "other death", "death, mysterious"} or key.startswith("death by "):
        return "death_self", "negative"
    if key == "family : change in family responsibilities":
        if detail and re.search(r"\b(?:birth|son|daughter|child)\b", detail, re.I):
            return "child_birth", "positive"
        return "family_origin_event", "neutral"
    if key == "family : change residence" and detail and is_foreign_residence(detail, birth_place):
        return "foreign_settlement", "neutral"
    if key.startswith("mental health :"):
        return "health_illness", "negative"
    if key == "social : institutionalized - prison, hospital":
        if detail and _CONFINED.search(detail):
            return "imprisonment_exile", "negative"
        if detail and _HOSPITALIZED.search(detail):
            return "hospitalization", "negative"
        return "unmapped", "neutral"
    return _LABELS.get(key, ("unmapped", "neutral"))


def _entity_key(detail: str | None) -> str | None:
    if not detail or re.search(r"\b(?:age|aged|born|died|married|unveiled|first|second|third|\d+(?:st|nd|rd|th)?)\b", detail, re.I):
        return None
    folded = unicodedata.normalize("NFKD", detail).encode("ascii", "ignore").decode().lower()
    tokens = re.findall(r"[a-z0-9]+", folded)
    if not tokens or len(tokens) > 4:
        return None
    tokens = [token for token in tokens if token not in {"a", "an", "and", "of", "the", "to"}]
    return " ".join(tokens) or None


def parse_event(raw_text: str, *, birth_place: str = "") -> dict | None:
    """Return a normalized dated event, preserving the original source text."""
    text = " ".join(raw_text.replace("\xa0", " ").split())
    text = re.sub(r"\s+chart\s+Placidus\s+Equal_H\.?\s*$", "", text, flags=re.I)
    detail_match = _DETAIL.search(text)
    detail = detail_match.group(1).strip() if detail_match else None
    if detail_match:
        text = text[:detail_match.start()].strip()
    text = _TIME.sub(" ", text)
    for precision, pattern in _DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            break
    else:
        return None

    event_date = match["year"]
    if precision != "year":
        month = _MONTHS[match["month"].lower()]
        day = int(match["day"]) if precision == "day" else 1
        try:
            full_date = date(int(event_date), month, day).isoformat()
        except ValueError:
            return None
        event_date = full_date if precision == "day" else full_date[:7]

    before = text[:match.start()]
    after = text[match.end():]
    marker = _APPROXIMATE.search(before)
    range_end = _YEAR_RANGE_END.match(after)
    if range_end:
        after = after[range_end.end():]
    after = after.lstrip()
    approximate = bool(marker or range_end or after.startswith("?"))
    if marker:
        before = before[:marker.start()]
    after = after.lstrip("?").strip()
    if _TIME_AND_PLACE.fullmatch(after):
        after = ""
    label = " ".join(f"{before} {after}".split()).strip(" ,;:-")
    if not label:
        return None
    event_type, polarity = _mapping(label, detail, birth_place)
    summary = f"{label} ({detail})" if detail else label
    return {
        "event_type": event_type,
        "date": event_date,
        "date_precision": precision,
        "polarity": polarity,
        "summary": summary,
        "entity_key": _entity_key(detail) if event_type != "death_self" else None,
        "sources": ["adb_events"],
        "confidence": 1.0,
        "evidence": [{"source": "adb_events", "raw_text": raw_text}],
        "dedupe_family": EVENT_TYPES[event_type],
        "qa_flags": ["approximate_date"] if approximate else [],
    }
