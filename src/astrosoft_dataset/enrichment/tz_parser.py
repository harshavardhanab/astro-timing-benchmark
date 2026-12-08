"""Parse Astro-Databank birth timezone, coordinate and date strings into UTC values."""

import re
from datetime import datetime, timedelta
from typing import NamedTuple

_MONTHS = {
    name: month
    for month, name in enumerate(
        "january february march april may june july august september october november december".split(),
        start=1,
    )
}
_DATA_SOURCE = re.compile(r"Data\s+source", re.I)
_WHITESPACE = re.compile(r"\s+")
# The h/m letter is lowercase only, so zone abbreviations (MET, LMT) never match.
_HOUR_TOKEN = re.compile(r"\bh(\d{1,2})([eEwW])(\d{2})?\b")
_MERIDIAN_TOKEN = re.compile(r"\bm(\d{1,3})([eEwW])(?:(\d{2})(\d{2})|(\d{1,2}))?\b")
_LATITUDE = re.compile(r"^(\d{1,2})([ns])(\d{2})$", re.I)
_LONGITUDE = re.compile(r"^(\d{1,3})([ew])(\d{2})$", re.I)
_DATE = re.compile(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{1,4})$")
_TIME = re.compile(r"^(\d{1,2}):(\d{2})$")
_MAX_HOUR_OFFSET = 16


class TimezoneOffset(NamedTuple):
    tz_raw: str
    family: str
    utc_offset_seconds: int
    meridian_deg: float | None  # signed, east positive; None for hour tokens


class BirthMoment(NamedTuple):
    local_date: str
    local_time: str
    utc_iso: str


def _clean_timezone(text: str) -> str:
    match = _DATA_SOURCE.search(text)
    if match:
        text = text[: match.start()]
    return _WHITESPACE.sub(" ", text).strip()


def _hour_offset(match: re.Match, tz_raw: str) -> TimezoneOffset | None:
    hours = int(match.group(1))
    minutes = int(match.group(3) or 0)
    if minutes >= 60 or hours * 60 + minutes > _MAX_HOUR_OFFSET * 60:
        return None
    sign = 1 if match.group(2).lower() == "e" else -1
    return TimezoneOffset(tz_raw, "h", sign * (hours * 3600 + minutes * 60), None)


def _meridian_offset(match: re.Match, tz_raw: str) -> TimezoneOffset | None:
    degrees = int(match.group(1))
    if match.group(3) is not None:
        minutes, seconds = int(match.group(3)), int(match.group(4))
    else:
        minutes, seconds = int(match.group(5) or 0), 0
    if minutes >= 60 or seconds >= 60:
        return None
    deg = degrees + minutes / 60 + seconds / 3600
    if deg > 180:
        return None
    sign = 1 if match.group(2).lower() == "e" else -1
    return TimezoneOffset(tz_raw, "m", round(sign * deg * 240), sign * deg)


def parse_timezone(timezone_text: str | None) -> TimezoneOffset | None:
    """Parse an hour-offset (h) or meridian-offset (m) timezone token into a UTC offset."""
    if not isinstance(timezone_text, str):
        return None
    tz_raw = _clean_timezone(timezone_text)
    hour = _HOUR_TOKEN.search(tz_raw)
    meridian = _MERIDIAN_TOKEN.search(tz_raw)
    if hour and (not meridian or hour.start() < meridian.start()):
        return _hour_offset(hour, tz_raw)
    if meridian:
        return _meridian_offset(meridian, tz_raw)
    return None


def _coordinate(token: str | None, pattern: re.Pattern, positive: str, limit: int) -> float | None:
    if not isinstance(token, str):
        return None
    match = pattern.match(token.strip())
    if not match:
        return None
    degrees, minutes = int(match.group(1)), int(match.group(3))
    if minutes >= 60:
        return None
    value = degrees + minutes / 60
    if value > limit:
        return None
    sign = 1 if match.group(2).lower() == positive else -1
    return round(sign * value, 5)


def parse_latitude(token: str | None) -> float | None:
    """Parse a token like "59n55" into signed decimal degrees (north positive)."""
    return _coordinate(token, _LATITUDE, "n", 90)


def parse_longitude(token: str | None) -> float | None:
    """Parse a token like "10e45" into signed decimal degrees (east positive)."""
    return _coordinate(token, _LONGITUDE, "e", 180)


def to_utc(birth_date: str | None, time_24h: str | None, utc_offset_seconds: int) -> BirthMoment | None:
    """Combine a local birth date and time with a UTC offset into a UTC timestamp."""
    if not isinstance(birth_date, str) or not isinstance(time_24h, str):
        return None
    if isinstance(utc_offset_seconds, bool) or not isinstance(utc_offset_seconds, int):
        return None
    date_match = _DATE.match(_WHITESPACE.sub(" ", birth_date).strip())
    time_match = _TIME.match(time_24h.strip())
    if not date_match or not time_match:
        return None
    month = _MONTHS.get(date_match.group(2).lower())
    if month is None:
        return None
    hour, minute = int(time_match.group(1)), int(time_match.group(2))
    try:
        local = datetime(int(date_match.group(3)), month, int(date_match.group(1)), hour, minute)
        utc = local - timedelta(seconds=utc_offset_seconds)
    except (ValueError, OverflowError):
        return None
    return BirthMoment(
        f"{local.year:04d}-{local.month:02d}-{local.day:02d}",
        f"{local.hour:02d}:{local.minute:02d}",
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}T{utc.hour:02d}:{utc.minute:02d}:{utc.second:02d}Z",
    )
