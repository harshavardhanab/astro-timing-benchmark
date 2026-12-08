"""Empirical age-prior baseline and shared benchmark-item helpers (LLD 4.4).

``AgePriorBaseline`` is fit strictly on ``train`` people: 2-year age bins
``[0,2) .. [98,100)`` (ages >= 100 fall in the last bin) x gender, with Laplace
smoothing alpha = 1.0.

Rates are events per person-year of exposure. For a family of K categories
(event types, domains or polarities) the smoothed rate of category c in a bin is

    rate(c) = (count_c + alpha) / (exposure_years + alpha * K)

with K = 33 (event types, ``len(EVENT_TYPE_TO_DOMAIN)``), 7 (domains) and 2
(polarities). Interpreting the alpha*K term as K pseudo person-years spread
over the K categories, an empty bin gets a small positive rate that is equal
across categories (so it carries no preference) and a well-populated bin is
dominated by its empirical rate. Task C uses ``(n_event + alpha) / (n + 2 alpha)``.

Predictions never read ``ground_truth``; it is only used at fit time for the
Task C label counts and by ``item_label`` / ``prediction_record``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import date

from .domains import DOMAINS, EVENT_TYPE_TO_DOMAIN
from .splits import eligible_events

WINDOW_KEYS: dict[str, tuple[str, ...]] = {
    "task_a": ("A", "B"),
    "task_b": ("W1", "W2", "W3", "W4", "W5"),
    "task_c": ("W",),
}
# Number of classes in a probability vector (task_c: [P(quiet), P(event)]).
NUM_CLASSES: dict[str, int] = {"task_a": 2, "task_b": 5, "task_c": 2}

ALPHA = 1.0
BIN_WIDTH = 2.0
N_BINS = 50
GENDERS = ("M", "F")
POLARITIES = ("positive", "negative")
_PRECISION_COARSENESS = {"day": 0, "month": 1, "year": 2}
_PROB_SUM_TOLERANCE = 1e-3
_DAYS_PER_YEAR = 365.25


# --------------------------------------------------------------------------
# Shared item helpers
# --------------------------------------------------------------------------
def item_label(item: dict) -> int:
    task = item["task"]
    truth = item["ground_truth"]
    if task == "task_a":
        return 0 if truth["choice"] == "A" else 1
    if task == "task_b":
        return WINDOW_KEYS["task_b"].index(truth["true_window"])
    if task == "task_c":
        return 1 if truth["label"] == "event" else 0
    raise ValueError(f"unknown task {task!r}")


def uniform_probs(item: dict) -> list[float]:
    n = NUM_CLASSES[item["task"]]
    return [1.0 / n] * n


def _coarser_precision(a: str, b: str) -> str:
    for p in (a, b):
        if p not in _PRECISION_COARSENESS:
            raise ValueError(f"unknown date_precision {p!r}")
    return a if _PRECISION_COARSENESS[a] >= _PRECISION_COARSENESS[b] else b


def _validated_probs(item: dict, probs) -> list[float]:
    values = [float(p) for p in probs]
    expected = NUM_CLASSES[item["task"]]
    if len(values) != expected:
        raise ValueError(f"{item['task']} needs {expected} probabilities, got {len(values)}")
    if any(not math.isfinite(p) or p < 0 for p in values):
        raise ValueError(f"probabilities must be finite and non-negative: {values}")
    total = sum(values)
    if abs(total - 1.0) > _PROB_SUM_TOLERANCE:
        raise ValueError(f"probabilities must sum to 1, got {total}")
    return [p / total for p in values]


def prediction_record(item: dict, probs) -> dict:
    task = item["task"]
    truth = item["ground_truth"]
    if task == "task_b":
        domain_id = item["target_domain_id"]
        target_event_type = item["target_event_type"]
        precision = item["target_date_precision"]
    elif task == "task_a":
        domain_id = item.get("target_domain_id")
        target_event_type = None
        precision = _coarser_precision(
            truth["event_A"]["date_precision"], truth["event_B"]["date_precision"]
        )
    elif task == "task_c":
        domains = truth.get("true_domains") or []
        domain_id = domains[0] if truth["label"] == "event" and domains else None
        target_event_type = None
        precision = item["window_date_precision"]
    else:
        raise ValueError(f"unknown task {task!r}")
    return {
        "item_id": item["item_id"],
        "person_id": item["person_id"],
        "task": task,
        "probs": _validated_probs(item, probs),
        "label": item_label(item),
        "rodden_rating": item["rodden_rating"],
        "is_low_fame": item["is_low_fame"],
        "has_layer3": item["has_layer3"],
        "domain_id": domain_id,
        "target_event_type": target_event_type,
        "date_precision": precision,
        "subtype": item.get("subtype"),
    }


# --------------------------------------------------------------------------
# Age-prior baseline
# --------------------------------------------------------------------------
def age_bin(age: float) -> int:
    if not math.isfinite(age) or age < 0:
        return 0
    return min(int(age // BIN_WIDTH), N_BINS - 1)


def _parse_day(text) -> date | None:
    if not isinstance(text, str) or len(text) < 10:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _add_exposure(exposure: list[float], observed_years: float) -> None:
    for b in range(N_BINS):
        lo = b * BIN_WIDTH
        if lo >= observed_years:
            break
        hi = math.inf if b == N_BINS - 1 else lo + BIN_WIDTH
        exposure[b] += min(observed_years, hi) - lo


def _family_k(family: str) -> int:
    return {"event_type": len(EVENT_TYPE_TO_DOMAIN), "domain": len(DOMAINS),
            "polarity": len(POLARITIES)}[family]


def _zeros() -> list[float]:
    return [0.0] * N_BINS


class AgePriorBaseline:
    def __init__(self, alpha: float = ALPHA) -> None:
        self.alpha = alpha
        self.fitted = False
        self.exposure: dict[str, list[float]] = {g: _zeros() for g in GENDERS}
        # counts[family][category][gender] -> per-bin counts
        self.counts: dict[str, dict[str, dict[str, list[float]]]] = {
            "event_type": {}, "domain": {}, "polarity": {},
        }
        self.task_c_event: dict[str, list[float]] = {g: _zeros() for g in GENDERS}
        self.task_c_total: dict[str, list[float]] = {g: _zeros() for g in GENDERS}
        self.n_people = 0

    # -- fitting -----------------------------------------------------------
    def fit(
        self,
        timelines: Iterable[dict],
        split_by_person: dict[str, str],
        train_task_c_items: Iterable[dict] = (),
        *,
        include_julian: bool = False,
        exclude_computed_dates: bool = False,
    ) -> "AgePriorBaseline":
        self.__init__(self.alpha)
        seen: set[str] = set()
        for record in timelines:
            pid = record.get("person_id")
            if split_by_person.get(pid) != "train" or pid in seen:
                continue
            gender = record.get("gender")
            birth = _parse_day((record.get("birth") or {}).get("utc_iso"))
            if gender not in GENDERS or birth is None:
                continue
            events = eligible_events(
                record, include_julian=include_julian,
                exclude_computed_dates=exclude_computed_dates,
            )
            observed = _parse_day((record.get("timeline_meta") or {}).get("observed_until"))
            if observed is not None:
                years = (observed - birth).days / _DAYS_PER_YEAR
            else:
                years = max((e["age_at_event"] for e in events), default=0.0)
            seen.add(pid)
            self.n_people += 1
            _add_exposure(self.exposure[gender], max(years, 0.0))
            for event in events:
                b = age_bin(event["age_at_event"])
                etype = event["event_type"]
                self._bump("event_type", etype, gender, b)
                domain = EVENT_TYPE_TO_DOMAIN.get(etype)
                if domain is not None:
                    self._bump("domain", domain, gender, b)
                if event.get("polarity") in POLARITIES:
                    self._bump("polarity", event["polarity"], gender, b)
        for item in train_task_c_items:
            if item.get("task") != "task_c" or item.get("split") != "train":
                continue
            if item.get("gender") not in GENDERS:
                continue
            b = age_bin(item["windows"]["W"]["age_mid"])
            self.task_c_total[item["gender"]][b] += 1
            if item["ground_truth"]["label"] == "event":
                self.task_c_event[item["gender"]][b] += 1
        self.fitted = True
        return self

    def _bump(self, family: str, category: str, gender: str, b: int) -> None:
        per_gender = self.counts[family].setdefault(category, {g: _zeros() for g in GENDERS})
        per_gender[gender][b] += 1.0

    # -- rates -------------------------------------------------------------
    def rate(self, family: str, category: str, age: float, gender: str) -> float:
        if not self.fitted:
            raise RuntimeError("AgePriorBaseline must be fit before scoring")
        if gender not in GENDERS:
            raise ValueError(f"unsupported gender {gender!r}")
        b = age_bin(age)
        per_gender = self.counts[family].get(category)
        count = per_gender[gender][b] if per_gender else 0.0
        return (count + self.alpha) / (
            self.exposure[gender][b] + self.alpha * _family_k(family)
        )

    # -- prediction --------------------------------------------------------
    @staticmethod
    def _normalise(scores: list[float]) -> list[float]:
        total = sum(scores)
        return [s / total for s in scores]

    def predict_item(self, item: dict) -> list[float]:
        if not self.fitted:
            raise RuntimeError("AgePriorBaseline must be fit before scoring")
        task = item["task"]
        gender = item["gender"]
        windows = item["windows"]
        if task == "task_b":
            etype = item["target_event_type"]
            return self._normalise([
                self.rate("event_type", etype, windows[k]["age_mid"], gender)
                for k in WINDOW_KEYS["task_b"]
            ])
        if task == "task_a":
            age_a = windows["A"]["age_mid"]
            age_b = windows["B"]["age_mid"]
            if item["subtype"] == "A1_polarity":
                r = self.rate
                return self._normalise([
                    r("polarity", "positive", age_a, gender) * r("polarity", "negative", age_b, gender),
                    r("polarity", "positive", age_b, gender) * r("polarity", "negative", age_a, gender),
                ])
            if item["subtype"] == "A2_domain":
                dom = item["target_domain_id"]
                return self._normalise([
                    self.rate("domain", dom, age_a, gender),
                    self.rate("domain", dom, age_b, gender),
                ])
            raise ValueError(f"unknown task_a subtype {item['subtype']!r}")
        if task == "task_c":
            if gender not in GENDERS:
                raise ValueError(f"unsupported gender {gender!r}")
            b = age_bin(windows["W"]["age_mid"])
            total = self.task_c_total[gender][b]
            if not any(sum(v) for v in self.task_c_total.values()):
                p_event = 0.5
            else:
                p_event = (self.task_c_event[gender][b] + self.alpha) / (total + 2 * self.alpha)
            return [1.0 - p_event, p_event]
        raise ValueError(f"unknown task {task!r}")

    def predict(self, items: Iterable[dict]) -> list[dict]:
        return [prediction_record(item, self.predict_item(item)) for item in items]

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "fitted": self.fitted,
            "n_people": self.n_people,
            "exposure": self.exposure,
            "counts": self.counts,
            "task_c_event": self.task_c_event,
            "task_c_total": self.task_c_total,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AgePriorBaseline":
        model = cls(alpha=float(data["alpha"]))
        model.fitted = bool(data["fitted"])
        model.n_people = int(data["n_people"])
        model.exposure = {g: [float(x) for x in data["exposure"][g]] for g in GENDERS}
        model.counts = {
            fam: {
                cat: {g: [float(x) for x in per[g]] for g in GENDERS}
                for cat, per in cats.items()
            }
            for fam, cats in data["counts"].items()
        }
        model.task_c_event = {g: [float(x) for x in data["task_c_event"][g]] for g in GENDERS}
        model.task_c_total = {g: [float(x) for x in data["task_c_total"][g]] for g in GENDERS}
        return model
