"""Extract dated Wikidata claims into the common life-event format.

The caller resolves identity and supplies labels and, optionally, related entities.
This module never performs network access.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import NamedTuple

from ..wikidata_verify import WIKIDATA_QID
from ..wikipedia import normalize_subject_text
from .schema import EVENT_TYPES, WIKIDATA_SIGNIFICANT_EVENTS

# Q93190: divorce; Q4: death (Wikidata items named in the design).
_DIVORCE, _DEATH = "Q93190", "Q4"
_FAMILY_AND_WORK = {
    "P40": ("P569", "child_birth", "Birth of child"),
    "P22": ("P570", "father_loss_or_crisis", "Death of father"),
    "P25": ("P570", "mother_loss_or_crisis", "Death of mother"),
    "P800": ("P577", "creative_work_published", "Published work"),
}
_DIRECT = {
    "P451": ("P580", "romance_affair", "Partnered with"),
    "P166": ("P585", "award_recognition", "Received"),
    "P39": ("P580", "career_milestone", "Began position"),
    "P108": ("P580", "career_milestone", "Joined employer"),
    "P463": ("P580", "partnership_alliance", "Joined"),
    "P2632": ("P580", "imprisonment_exile", "Detained at"),
    "P1050": ("P580", "health_illness", "Medical condition"),
    "P140": ("P580", "spiritual_religious_milestone", "Adopted religion or worldview"),
    "P742": ("P580", "identity_name_change", "Adopted pseudonym"),
    "P97": ("P580", "identity_name_change", "Acquired title"),
}
_DATE_QUALIFIERS = {
    **{prop: (rule[0],) for prop, rule in _DIRECT.items()},
    "P26": ("P580", "P582"), "P108": ("P580", "P582"),
    "P69": ("P582", "P580"), "P1399": ("P585",),
    "P551": ("P580",), "P27": ("P580",),
    "P1344": ("P585", "P580"), "P793": ("P585", "P580"),
}
_LABEL_QUALIFIERS = {"P108": "P1534", "P1399": "P1596", "P69": "P512"}
_NEGATIVE = {
    "death_self", "spouse_loss", "divorce_separation", "career_setback",
    "imprisonment_exile", "litigation_dispute", "health_illness", "father_loss_or_crisis",
    "mother_loss_or_crisis", "financial_loss", "accident_surgery_trauma",
}
_POSITIVE = {
    "marriage", "award_recognition", "career_milestone", "education_milestone",
    "child_birth", "competitive_victory", "creative_work_published",
    "spiritual_religious_milestone",
}


class _ClaimDate(NamedTuple):
    text: str
    precision: str
    start: date
    end: date
    julian: bool
    raw: str

    @property
    def year(self) -> int:
        return int(self.text[:4])


def _statements(entity, prop, *, prefer_rank=False):
    claims = entity.get("claims", {}).get(prop, [])
    claims = [s for s in claims if s.get("rank") != "deprecated" and _value(s.get("mainsnak", {})) is not None]
    if prefer_rank and any(s.get("rank") == "preferred" for s in claims):
        claims = [s for s in claims if s.get("rank") == "preferred"]
    return claims


def _value(snak):
    if snak.get("snaktype") != "value":
        return None
    return snak.get("datavalue", {}).get("value")


def _qid(value):
    if isinstance(value, dict):
        ident = value.get("id")
        if isinstance(ident, str) and WIKIDATA_QID.fullmatch(ident):
            return ident
        number = value.get("numeric-id")
        if value.get("entity-type") == "item" and type(number) is int and number > 0:
            return f"Q{number}"
    return None


def _qids(snaks):
    return {qid for snak in snaks if (qid := _qid(_value(snak)))}


def _main_qids(entity, prop, *, prefer_rank=False):
    return _qids(statement["mainsnak"] for statement in _statements(entity, prop, prefer_rank=prefer_rank))


def verify_identity(entity: dict, birth_year: int) -> bool:
    """Require a human entity with an active birth date within one cohort year."""
    return "Q5" in _main_qids(entity, "P31") and any(
        abs(when.year - birth_year) <= 1
        for statement in _statements(entity, "P569", prefer_rank=True)
        if (when := _time(_value(statement["mainsnak"]))) is not None
    )


def referenced_qids(entity: dict, *, include_family: bool = True) -> set[str]:
    """QIDs whose English labels can be used by dated events."""
    found = set()
    for prop, qualifiers in _DATE_QUALIFIERS.items():
        for statement in _statements(entity, prop):
            if not _first_time(statement, *qualifiers):
                continue
            qid = _qid(_value(statement["mainsnak"]))
            if prop == "P793" and qid not in WIKIDATA_SIGNIFICANT_EVENTS:
                continue
            if qid:
                found.add(qid)
            if prop in _LABEL_QUALIFIERS:
                found.update(_qids(statement.get("qualifiers", {}).get(_LABEL_QUALIFIERS[prop], [])))
    if _entity_time(entity, "P570"):
        found.update(_main_qids(entity, "P509"))
    if include_family:
        for prop in _FAMILY_AND_WORK:
            found.update(_main_qids(entity, prop))
    return found


def related_qids(entity: dict, *, include_family: bool = True) -> set[str]:
    """QIDs for country lookups and optional relative and work lookups."""
    homes = {
        qid for statement in _statements(entity, "P551")
        if _first_time(statement, "P580") and (qid := _qid(_value(statement["mainsnak"])))
    }
    found = homes | _main_qids(entity, "P19") if homes else set()
    if include_family:
        for prop in (*_FAMILY_AND_WORK, "P26"):
            found.update(_main_qids(entity, prop))
    return found


def _time(value):
    if not isinstance(value, dict) or value.get("precision") not in (9, 10, 11):
        return None
    raw = value.get("time", "")
    match = re.fullmatch(r"\+?(\d{4,})-(\d{2})-(\d{2})T\d{2}:\d{2}:\d{2}Z", str(raw))
    if not match:
        return None
    year, month, day = map(int, match.groups())
    if not 1 <= year <= 9999:
        return None
    precision = value["precision"]
    julian = str(value.get("calendarmodel", "")).endswith("/Q1985786")
    try:
        if precision == 9:
            lo, hi = date(year, 1, 1), date(year, 12, 31)
            rendered = f"{year:04d}"
        elif precision == 10:
            month_end = 29 if julian and month == 2 and year % 4 == 0 else calendar.monthrange(year, month)[1]
            lo, hi = _calendar_date(year, month, 1, julian), _calendar_date(year, month, month_end, julian)
            rendered = f"{year:04d}-{month:02d}"
        else:
            lo = hi = _calendar_date(year, month, day, julian)
            rendered = f"{year:04d}-{month:02d}-{day:02d}"
        if julian and precision == 9:
            lo, hi = _calendar_date(year, 1, 1, True), _calendar_date(year, 12, 31, True)
    except (ValueError, OverflowError):
        return None
    return _ClaimDate(rendered, {9: "year", 10: "month", 11: "day"}[precision], lo, hi, julian, raw)


def _calendar_date(year: int, month: int, day: int, julian: bool) -> date:
    if not julian:
        return date(year, month, day)
    # Compare intervals on a common calendar while retaining the source date in JSON.
    base = date(year, month, min(day, 28) if month == 2 and day == 29 else day)
    adjusted_year = year - (month <= 2)
    shift = adjusted_year // 100 - adjusted_year // 400 - 2
    if month == 2 and day == 29:
        if year % 4:
            raise ValueError("invalid Julian leap day")
        shift += 1
    return base + timedelta(days=shift)


def _qual_times(statement, prop):
    return [t for snak in statement.get("qualifiers", {}).get(prop, []) if (t := _time(_value(snak)))]


def _first_time(statement, *props):
    for prop in props:
        times = _qual_times(statement, prop)
        if times:
            return times[0]
    return None


def _entity_time(entity, prop):
    for statement in _statements(entity, prop, prefer_rank=True):
        if t := _time(_value(statement["mainsnak"])):
            return t
    return None


def _text(value, labels):
    qid = _qid(value)
    if qid:
        return labels.get(qid) or qid
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return value["text"]
    return None


def extract_events(entity: dict, labels: dict[str, str], *, birth_year: int,
                   related_entities: dict[str, dict] | None = None,
                   include_family: bool = True) -> list[dict]:
    """Extract dated events from a verified person entity and optional related entities."""
    related = related_entities or {}
    output = []
    death = _entity_time(entity, "P570")
    birth = _entity_time(entity, "P569")
    birth_lo = birth.start if birth else date(birth_year, 1, 1)

    def emit(kind, when, target, prefix, statement, prop, *, date_source=None, degree=None):
        if not when or when.year < birth_year:
            return
        if date_source and (when.end < birth_lo or (death and when.start > death.end)):
            return

        summary = f"{prefix}: {target}" if target else prefix
        evidence = {
            "source": "wikidata", "property": prop, "statement_id": statement.get("id"),
            "entity_id": entity.get("id"), "raw_value": when.raw,
        }
        if date_source:
            evidence["date_entity_id"], evidence["date_property"] = date_source
        if degree:
            summary = f"{summary} ({labels.get(degree) or degree})"
            evidence["degree_qid"] = degree
        key = (normalize_subject_text(target) or target.casefold()) if target else None
        flags = ["julian_calendar"] if when.julian else []
        if death and when.year > death.year:
            flags.append("posthumous")
        output.append({
            "event_type": kind, "date": when.text, "date_precision": when.precision,
            "polarity": "negative" if kind in _NEGATIVE else "positive" if kind in _POSITIVE else "neutral",
            "summary": summary, "entity_key": key, "sources": ["wikidata"], "confidence": 1.0,
            "evidence": [evidence], "dedupe_family": EVENT_TYPES[kind], "qa_flags": flags,
        })

    for prop, (time_prop, kind, prefix) in _DIRECT.items():
        if prop == "P39":
            continue  # Office terms are collapsed below.
        for statement in _statements(entity, prop):
            label = _text(_value(statement["mainsnak"]), labels)
            emit(kind, _first_time(statement, time_prop), label, prefix, statement, prop)
            if prop == "P108":
                reasons = _qids(statement.get("qualifiers", {}).get("P1534", []))
                if any(
                    re.search(r"\b(dismissal|firing|fired|termination of employment)\b", labels.get(qid, ""), re.I)
                    for qid in reasons
                ):
                    emit(
                        "career_setback", _first_time(statement, "P582"),
                        label, "Dismissed from", statement, prop,
                    )

    for statement in _statements(entity, "P26"):
        value = _value(statement["mainsnak"])
        qid, label = _qid(value), _text(value, labels)
        start, end = _first_time(statement, "P580"), _first_time(statement, "P582")
        reasons = _qids(statement.get("qualifiers", {}).get("P1534", []))
        emit("marriage", start, label, "Married", statement, "P26")
        if _DIVORCE in reasons:
            emit("divorce_separation", end, label, "Divorced", statement, "P26")
        if _DEATH in reasons and end:
            emit("spouse_loss", end, label, "Death of spouse", statement, "P26")
            if end.year >= birth_year:
                continue
        spouse_death = _entity_time(related.get(qid, {}), "P570") if include_family else None
        if not start or not spouse_death or start.start > spouse_death.end:
            continue
        if _DIVORCE in reasons and end and end.end < spouse_death.start:
            continue
        emit(
            "spouse_loss", spouse_death, label, "Death of spouse", statement, "P26",
            date_source=(qid, "P570"),
        )

    # One education milestone per institution and degree; prefer end dates.
    education = {}
    for statement in _statements(entity, "P69"):
        value = _value(statement["mainsnak"])
        label = _text(value, labels)
        degrees = sorted(_qids(statement.get("qualifiers", {}).get("P512", []))) or [None]
        end = _first_time(statement, "P582")
        when = end or _first_time(statement, "P580")
        if not when or when.year < birth_year:
            continue
        for degree in degrees:
            key = (_qid(value) or label, degree)
            candidate = (bool(end), when.precision == "day", when.precision == "month")
            if key not in education or candidate > education[key][0]:
                education[key] = (candidate, statement, when, label)
    institutions_with_degrees = {institution for institution, degree in education if degree}
    for (institution, degree), (_, statement, when, label) in education.items():
        if degree is None and institution in institutions_with_degrees:
            continue
        emit("education_milestone", when, label, "Studied at", statement, "P69", degree=degree)

    for statement in _statements(entity, "P1399"):
        when = _first_time(statement, "P585")
        if not when:
            continue
        qualifiers = statement.get("qualifiers", {})
        penalties = _qids(qualifiers.get("P1596", []))
        # Match explicit English penalty labels; arbitrary penalties are not prison.
        imprisoned = bool(_qids(qualifiers.get("P2632", []))) or any(
            re.search(r"\b(prison|imprisonment|incarceration|detention)\b", labels.get(qid, ""), re.I)
            for qid in penalties
        )
        if not imprisoned:
            for detention in _statements(entity, "P2632"):
                start = _first_time(detention, "P580")
                end = _first_time(detention, "P582") or start
                if start and start.start <= when.end and when.start <= end.end:
                    imprisoned = True
                    break
        kind = "imprisonment_exile" if imprisoned else "litigation_dispute"
        label = _text(_value(statement["mainsnak"]), labels)
        emit(kind, when, label, "Convicted of", statement, "P1399")

    for statement in _statements(entity, "P1344"):
        ranks = [_value(snak) for snak in statement.get("qualifiers", {}).get("P1352", [])]
        if any(
            isinstance(rank, dict) and str(rank.get("amount", "")).lstrip("+") in {"1", "2", "3"}
            for rank in ranks
        ):
            when = _first_time(statement, "P585", "P580")
            label = _text(_value(statement["mainsnak"]), labels)
            emit("competitive_victory", when, label, "Podium finish in", statement, "P1344")

    for statement in _statements(entity, "P27"):
        when = _first_time(statement, "P580")
        if when and (when.start > birth.end if birth else when.year > birth_year):
            label = _text(_value(statement["mainsnak"]), labels)
            emit("foreign_settlement", when, label, "Acquired citizenship", statement, "P27")

    for statement in _statements(entity, "P793"):
        value = _value(statement["mainsnak"])
        if kind := WIKIDATA_SIGNIFICANT_EVENTS.get(_qid(value)):
            when = _first_time(statement, "P585", "P580")
            emit(kind, when, _text(value, labels), "Significant event", statement, "P793")

    birthplace = _main_qids(entity, "P19")
    origins = set().union(*(
        _main_qids(related.get(qid, {}), "P17", prefer_rank=True) for qid in birthplace
    ))
    for statement in _statements(entity, "P551"):
        value = _value(statement["mainsnak"])
        destinations = _main_qids(related.get(_qid(value), {}), "P17", prefer_rank=True)
        foreign = len(origins) == len(destinations) == 1 and origins != destinations
        kind = "foreign_settlement" if foreign else "property_home_event"
        when = _first_time(statement, "P580")
        emit(kind, when, _text(value, labels), "Residence", statement, "P551")

    if include_family:
        for prop, (date_property, kind, prefix) in _FAMILY_AND_WORK.items():
            for statement in _statements(entity, prop):
                value = _value(statement["mainsnak"])
                qid = _qid(value)
                when = _entity_time(related.get(qid, {}), date_property)
                emit(kind, when, _text(value, labels), prefix, statement, prop,
                     date_source=(qid, date_property))

    if death:
        causes = (_text(_value(statement["mainsnak"]), labels) for statement in _statements(entity, "P509"))
        cause = next((label for label in causes if label), None)
        statement = next(
            statement for statement in _statements(entity, "P570", prefer_rank=True)
            if _time(_value(statement["mainsnak"])) == death
        )
        emit("death_self", death, None, f"Death ({cause})" if cause else "Death", statement, "P570")

    # Collapse consecutive office terms only when both endpoints are day-precise.
    offices = {}
    for statement in _statements(entity, "P39"):
        start, end = _first_time(statement, "P580"), _first_time(statement, "P582")
        qid = _qid(_value(statement["mainsnak"]))
        if qid and start and start.year >= birth_year:
            offices.setdefault(qid, []).append((start, end, statement))
    for terms in offices.values():
        terms.sort(key=lambda term: term[0].start)
        previous_end = None
        for start, end, statement in terms:
            consecutive = (previous_end and start.precision == previous_end.precision == "day"
                           and (start.start - previous_end.end).days <= 90)
            if not consecutive:
                label = _text(_value(statement["mainsnak"]), labels)
                emit("career_milestone", start, label, "Began position", statement, "P39")
            if end and (not consecutive or end.end > previous_end.end):
                previous_end = end
            elif not end:
                previous_end = None
    return output
