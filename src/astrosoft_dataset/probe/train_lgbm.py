"""Stage 2 signal probe: LightGBM real vs shuffled vs controls-only (LLD 5.3, 5.4).

For every benchmark experiment the same model with the same hyperparameters, the
same splits and the same rows is trained three times:

* ``real``           the person's own chart + controls,
* ``shuffled``       the pre-assigned partner's chart evaluated at the same age
                     (``window_astro_context(..., partner=Q)``) + the person's own
                     controls,
* ``controls_only``  only the control covariates (plus the item-level target
                     categoricals, which are identical in all three runs),

and an age-prior baseline is added as a fourth run. Everything is scored on dev
with ``eval.report`` and gated per LLD 5.4. The test split stays sealed unless
``eval_test=True`` and never influences the verdict.

Column layouts (``names`` of the design matrices)
-------------------------------------------------
Task B (5 rows per item, window order W1..W5)::

    FEATURE_NAMES (248) + target_domain_id + target_event_type

Task A (one row per item, subtype-specific model)::

    diff_age_mid, diff_age_mid_sq, diff_<numeric WINDOW_FEATURES...>,
    A_md_planet, A_ad_planet, B_md_planet, B_ad_planet,
    <STATIC_FEATURES...>, gender_is_male, birth_year, age_mid_mean,
    [target_domain_id  (A2_domain only)]

Task C (one row per item)::

    FEATURE_NAMES (248)

``controls_only`` keeps exactly the columns that are not chart-derived: the first
four columns (B, C), or ``diff_age_mid, diff_age_mid_sq, gender_is_male,
birth_year, age_mid_mean`` (A); in every case plus the target categoricals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..eval.astro_protocol import BirthRef, MockAstroEngine, shifted_date, window_astro_context
from ..eval.baselines import WINDOW_KEYS, AgePriorBaseline, item_label, prediction_record
from ..eval.domains import (
    DOMAIN_BHAVAS,
    DOMAINS,
    EVENT_TYPE_TO_DOMAIN,
    target_bhavas,
    target_varga,
)
from ..eval.report import cluster_bootstrap_delta, go_no_go, slice_breakdown, to_jsonable
from .features import (
    CATEGORICAL_FEATURES,
    CONTROL_FEATURES,
    FEATURE_NAMES,
    STATIC_FEATURES,
    WINDOW_FEATURES,
    control_features,
    static_features,
    window_features,
)

RUNS = ("real", "shuffled", "controls_only")
TASKS = ("task_a", "task_b", "task_c")
PRIMARY_METRIC = {"task_a": "accuracy", "task_b": "mrr", "task_c": "accuracy"}
TOP_K_FEATURES = 30
SHAP_MAX_ROWS = 20_000
MIN_DOMAIN_TRAIN = 500

DEFAULT_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
    "early_stopping_rounds": 50,
}

# Task A2 default varga per domain (decision recorded in the task brief).
A2_DOMAIN_VARGA = {
    "relationship_7h": "D9",
    "foreign_spiritual_9h_12h": "D9",
    "career_10h": "D10",
    "health_mortality_6h_8h": "D30",
    "legal_crisis_6h_12h": "D30",
    "finance_2h_11h": "D2",
    "family_home_4h_5h": "D4",
}

FEATURE_NAMES_SHA256 = hashlib.sha256("\n".join(FEATURE_NAMES).encode()).hexdigest()
_NF = len(FEATURE_NAMES)
_N_CTRL = len(CONTROL_FEATURES)
_N_STATIC = len(STATIC_FEATURES)
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}
_CAT_BASE = frozenset(CATEGORICAL_FEATURES)
_WIN_NUM = tuple(n for n in WINDOW_FEATURES if n not in _CAT_BASE)
_WIN_CAT = tuple(n for n in WINDOW_FEATURES if n in _CAT_BASE)  # md_planet, ad_planet
_EXTRA_CATS = frozenset({"A_md_planet", "A_ad_planet", "B_md_planet", "B_ad_planet",
                         "target_domain_id", "target_event_type"})
_DOMAIN_CODE = {d: i for i, d in enumerate(DOMAINS)}
_TYPE_CODE = {t: i for i, t in enumerate(sorted(EVENT_TYPE_TO_DOMAIN))}


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
_T0 = time.perf_counter()  # process-relative clock shared by main() and run_probe()


class _Log:
    def __init__(self, enabled: bool = True) -> None:
        self.t0 = _T0
        self.enabled = enabled

    def __call__(self, msg: str) -> None:
        if self.enabled:
            print(f"[{time.perf_counter() - self.t0:8.1f}s] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Target routing (never derived from ground_truth)
# --------------------------------------------------------------------------
def target_spec(task: str, item: dict) -> tuple[tuple[int, ...], str, str | None]:
    """(target_bhavas, target_varga, domain_id) used for feature extraction."""
    if task == "task_b":
        etype = item["target_event_type"]
        return target_bhavas(etype), target_varga(etype), item["target_domain_id"]
    if task == "task_a" and item.get("subtype") == "A2_domain":
        dom = item["target_domain_id"]
        return DOMAIN_BHAVAS[dom], A2_DOMAIN_VARGA[dom], dom
    return (1,), "D9", None


# --------------------------------------------------------------------------
# Feature extraction (+ on-disk matrix cache)
# --------------------------------------------------------------------------
class _ChartMemoEngine:
    """Bounded memo of natal charts in front of an engine (features never mutate them)."""

    def __init__(self, engine, max_entries: int = 512) -> None:
        self._e = engine
        self._charts: dict = {}
        self._max = max_entries

    def get_natal_chart(self, birth_utc_iso, lat, lon):
        key = (birth_utc_iso, lat, lon)
        chart = self._charts.get(key)
        if chart is None:
            if len(self._charts) >= self._max:
                self._charts.clear()
            chart = self._e.get_natal_chart(birth_utc_iso, lat, lon)
            self._charts[key] = chart
        return chart

    def get_dashas(self, *a, **k):
        return self._e.get_dashas(*a, **k)

    def get_transits(self, *a, **k):
        return self._e.get_transits(*a, **k)


def _sha(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class _FeatureBuilder:
    def __init__(self, engine, births: dict[str, BirthRef], *, cache_dir, rebuild: bool,
                 log: _Log, engine_version: str) -> None:
        self.engine = _ChartMemoEngine(engine)
        self.births = births
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.rebuild = rebuild
        self.log = log
        self.engine_version = engine_version
        self._static: dict[str, dict[str, np.ndarray]] = {"real": {}, "shuffled": {}}
        self.windows_extracted = 0
        self.seconds_extracting = 0.0
        self.cache_hits = 0

    def _birth(self, pid: str) -> BirthRef:
        try:
            return self.births[pid]
        except KeyError:
            raise KeyError(f"no birth data for person {pid!r}") from None

    def _cache_key(self, task: str, split: str, items: list[dict], mode: str) -> str:
        pids = sorted({i["person_id"] for i in items} | {i["shuffled_partner_id"] for i in items})
        births_sha = _sha([(p, self.births[p].birth_utc_iso, self.births[p].lat,
                            self.births[p].lon) for p in pids if p in self.births])
        # Hash only what extraction reads (labels/ground_truth deliberately excluded), so a
        # relabelled task file reuses its feature matrices.
        keys = WINDOW_KEYS[task]
        proj = [(i["item_id"], i["person_id"], i["shuffled_partner_id"], i["gender"],
                 i.get("target_event_type"), i.get("subtype"), i.get("target_domain_id"),
                 [(i["windows"][k]["midpoint"], i["windows"][k]["age_mid"]) for k in keys])
                for i in items]
        return _sha([task, split, mode, FEATURE_NAMES_SHA256, self.engine_version,
                     _sha(proj), births_sha])[:24]

    def base_matrix(self, task: str, split: str, items: list[dict], mode: str) -> np.ndarray:
        path = None
        if self.cache_dir is not None:
            key = self._cache_key(task, split, items, mode)
            path = self.cache_dir / f"{task}_{split}_{mode}_{key}.npy"
            if path.exists() and not self.rebuild:
                self.cache_hits += 1
                self.log(f"features {task}/{split}/{mode}: cache hit {path.name}")
                return np.load(path)
        t0 = time.perf_counter()
        out = self._extract(task, items, mode)
        dt = time.perf_counter() - t0
        self.windows_extracted += out.shape[0]
        self.seconds_extracting += dt
        self.log(f"features {task}/{split}/{mode}: {out.shape[0]} windows in {dt:.1f}s "
                 f"({1000 * dt / max(out.shape[0], 1):.2f} s per 1000 windows)")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp{os.getpid()}.npy")
            np.save(tmp, out)
            os.replace(tmp, path)
        return out

    def _extract(self, task: str, items: list[dict], mode: str) -> np.ndarray:
        keys = WINDOW_KEYS[task]
        out = np.empty((len(items) * len(keys), _NF), dtype=np.float32)
        memo = self._static[mode]
        r = 0
        for item in items:
            person = self._birth(item["person_id"])
            partner = self._birth(item["shuffled_partner_id"]) if mode == "shuffled" else None
            subject_id = (partner or person).person_id
            birth_year = person.birth_date.year
            gender = item["gender"]
            bhavas, varga, dom = target_spec(task, item)
            for k in keys:
                w = item["windows"][k]
                ctx = window_astro_context(self.engine, person, w["midpoint"], partner)
                st = memo.get(subject_id)
                if st is None:
                    st = memo[subject_id] = np.asarray(static_features(ctx["chart"]),
                                                       dtype=np.float32)
                out[r, :_N_CTRL] = control_features(
                    age_mid=w["age_mid"], gender=gender, birth_year=birth_year)
                out[r, _N_CTRL:_N_CTRL + _N_STATIC] = st
                out[r, _N_CTRL + _N_STATIC:] = window_features(
                    ctx, target_bhavas=bhavas, target_varga=varga, domain_id=dom)
                r += 1
        if not np.isfinite(out).all():
            raise ValueError(f"non-finite feature values for {task}/{mode}")
        return out


# --------------------------------------------------------------------------
# Design matrices
# --------------------------------------------------------------------------
@dataclass
class _Design:
    items: list[dict]
    y: np.ndarray                       # rank: per-row relevance; binary: per-item label
    X: dict[str, np.ndarray]            # run -> matrix
    names: dict[str, list[str]]         # "full" / "controls_only"
    cat: dict[str, list[int]]           # same keys
    group: int                          # rows per item for ranking, else 0


def _cat_idx(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if n in _CAT_BASE or n in _EXTRA_CATS]


def _rows(idx: np.ndarray, k: int, n_items: int):
    if len(idx) == n_items:
        return slice(None)
    return (idx[:, None] * k + np.arange(k)).ravel()


def _layout_a(base: np.ndarray, domain_codes: np.ndarray | None):
    xa, xb = base[0::2], base[1::2]
    cols, names = [], []
    for n in ("age_mid", "age_mid_sq") + _WIN_NUM:
        i = _IDX[n]
        cols.append(xa[:, i].astype(np.float64) - xb[:, i])
        names.append("diff_" + n)
    for side, x in (("A", xa), ("B", xb)):
        for n in _WIN_CAT:
            cols.append(x[:, _IDX[n]])
            names.append(f"{side}_{n}")
    for n in STATIC_FEATURES:
        cols.append(xa[:, _IDX[n]])
        names.append(n)
    cols.append(xa[:, _IDX["gender_is_male"]])
    names.append("gender_is_male")
    cols.append(xa[:, _IDX["birth_year"]])
    names.append("birth_year")
    cols.append((xa[:, _IDX["age_mid"]].astype(np.float64) + xb[:, _IDX["age_mid"]]) / 2.0)
    names.append("age_mid_mean")
    if domain_codes is not None:
        cols.append(domain_codes)
        names.append("target_domain_id")
    return np.column_stack(cols).astype(np.float32), names


_A_CTRL_NAMES = ("diff_age_mid", "diff_age_mid_sq", "gender_is_male", "birth_year",
                 "age_mid_mean", "target_domain_id")


def _make_design(task: str, items: list[dict], base: dict[str, np.ndarray],
                 idx: np.ndarray, subtype: str | None = None) -> _Design:
    sub = [items[i] for i in idx]
    k = len(WINDOW_KEYS[task])
    rows = _rows(idx, k, len(items))
    X: dict[str, np.ndarray] = {}
    if task == "task_b":
        dom = np.repeat([_DOMAIN_CODE[i["target_domain_id"]] for i in sub], k)
        typ = np.repeat([_TYPE_CODE[i["target_event_type"]] for i in sub], k)
        names = list(FEATURE_NAMES) + ["target_domain_id", "target_event_type"]
        for mode in ("real", "shuffled"):
            m = np.empty((len(sub) * k, _NF + 2), dtype=np.float32)
            m[:, :_NF] = base[mode][rows]
            m[:, _NF] = dom
            m[:, _NF + 1] = typ
            X[mode] = m
        ctrl_idx = list(range(_N_CTRL)) + [_NF, _NF + 1]
        y = np.zeros(len(sub) * k, dtype=np.float32)
        for j, item in enumerate(sub):
            y[j * k + item_label(item)] = 1.0
        group = k
    elif task == "task_a":
        dcodes = None
        if subtype == "A2_domain":
            dcodes = np.asarray([_DOMAIN_CODE[i["target_domain_id"]] for i in sub], dtype=float)
        for mode in ("real", "shuffled"):
            X[mode], names = _layout_a(base[mode][rows], dcodes)
        ctrl_idx = [names.index(n) for n in _A_CTRL_NAMES if n in names]
        y = np.asarray([1.0 if item_label(i) == 0 else 0.0 for i in sub], dtype=np.float32)
        group = 0
    elif task == "task_c":
        names = list(FEATURE_NAMES)
        for mode in ("real", "shuffled"):
            X[mode] = np.ascontiguousarray(base[mode][rows])
        ctrl_idx = list(range(_N_CTRL))
        y = np.asarray([item_label(i) for i in sub], dtype=np.float32)
        group = 0
    else:
        raise ValueError(f"unknown task {task!r}")
    # Controls-only is a column subset of the real matrix: control columns are
    # identical in real and shuffled by construction.
    X["controls_only"] = np.ascontiguousarray(X["real"][:, ctrl_idx])
    cnames = [names[i] for i in ctrl_idx]
    return _Design(
        items=sub, y=y, X=X, names={"full": names, "controls_only": cnames},
        cat={"full": _cat_idx(names), "controls_only": _cat_idx(cnames)}, group=group,
    )


# --------------------------------------------------------------------------
# Training, calibration, attribution
# --------------------------------------------------------------------------
def _train(kind: str, d_tr: _Design, d_dv: _Design, run: str, params: dict):
    """Train one booster with the native LightGBM API (scikit-learn is not a dependency).

    Equivalent to ``LGBMRanker(objective="lambdarank")`` / ``LGBMClassifier(objective="binary")``
    with the same hyperparameters; the sklearn-style names are accepted as LightGBM aliases.
    """
    import lightgbm as lgb

    p = dict(params)
    es = p.pop("early_stopping_rounds", 50)
    rounds = p.pop("n_estimators")
    key = "controls_only" if run == "controls_only" else "full"
    names, cat = d_tr.names[key], d_tr.cat[key]
    ds_kw = {"feature_name": names, "categorical_feature": cat, "free_raw_data": False}
    if kind == "rank":
        g = d_tr.group
        p.update(objective="lambdarank", metric="map", eval_at=[5])
        # map@5 with one relevant item equals MRR, so early stopping tracks the primary metric
        # (ndcg@5 is constant 1.0 for 5 candidates).
        dtrain = lgb.Dataset(d_tr.X[run], d_tr.y, group=[g] * (len(d_tr.y) // g), **ds_kw)
        dvalid = lgb.Dataset(d_dv.X[run], d_dv.y, group=[g] * (len(d_dv.y) // g),
                             reference=dtrain, **ds_kw)
    else:
        p.update(objective="binary", metric="binary_logloss")
        dtrain = lgb.Dataset(d_tr.X[run], d_tr.y, **ds_kw)
        dvalid = lgb.Dataset(d_dv.X[run], d_dv.y, reference=dtrain, **ds_kw)
    cbs = [lgb.early_stopping(es, verbose=False)] if es else []
    model = lgb.train(p, dtrain, num_boost_round=rounds, valid_sets=[dvalid], callbacks=cbs)
    best = int(model.best_iteration) if model.best_iteration > 0 else int(model.current_iteration())
    return model, best


def _raw_scores(model, kind: str, X: np.ndarray, group: int) -> np.ndarray:
    raw = np.asarray(model.predict(X), dtype=np.float64)  # uses the best iteration
    return raw.reshape(-1, group) if kind == "rank" else raw


def _softmax(scores: np.ndarray, temp: float) -> np.ndarray:
    z = scores / temp
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    """Temperature minimising mean softmax log-loss; 1-D golden-section on log T."""
    n = len(labels)
    rows = np.arange(n)

    def loss(x: float) -> float:
        p = _softmax(scores, math.exp(x))
        return float(-np.log(np.clip(p[rows, labels], 1e-12, None)).mean())

    lo, hi = math.log(0.01), math.log(100.0)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - inv_phi * (hi - lo), lo + inv_phi * (hi - lo)
    fc, fd = loss(c), loss(d)
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = loss(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = loss(d)
    return math.exp((lo + hi) / 2.0)


def _top_features(model, X: np.ndarray, names: list[str], k: int = TOP_K_FEATURES) -> list[dict]:
    if len(X) > SHAP_MAX_ROWS:
        sel = np.sort(np.random.default_rng(0).choice(len(X), SHAP_MAX_ROWS, replace=False))
        X = X[sel]
    contrib = np.asarray(model.predict(X, pred_contrib=True))
    mean_abs = np.abs(contrib[:, :-1]).mean(axis=0)
    order = np.argsort(-mean_abs, kind="stable")[:k]
    return [{"feature": names[i], "mean_abs_contribution": float(mean_abs[i])}
            for i in order if mean_abs[i] > 0]


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
@dataclass
class _Exp:
    name: str
    task: str
    kind: str                 # "rank" | "binary"
    domain: str | None = None
    subtype: str | None = None

    def select(self, items: list[dict]) -> np.ndarray:
        if self.domain is not None:
            ok = [i for i, it in enumerate(items) if it["target_domain_id"] == self.domain]
        elif self.subtype is not None:
            ok = [i for i, it in enumerate(items) if it.get("subtype") == self.subtype]
        else:
            ok = list(range(len(items)))
        return np.asarray(ok, dtype=np.int64)


def _experiments(task: str, train_items: list[dict], min_domain_train: int) -> list[_Exp]:
    if task == "task_b":
        exps = [_Exp("task_b_pooled", task, "rank")]
        counts: dict[str, int] = {}
        for it in train_items:
            counts[it["target_domain_id"]] = counts.get(it["target_domain_id"], 0) + 1
        for dom in DOMAINS:
            if counts.get(dom, 0) >= min_domain_train:
                exps.append(_Exp(f"task_b_{dom}", task, "rank", domain=dom))
        return exps
    if task == "task_a":
        present = {it.get("subtype") for it in train_items}
        return [_Exp(f"task_a_{st}", task, "binary", subtype=st)
                for st in ("A1_polarity", "A2_domain") if st in present]
    return [_Exp("task_c", task, "binary")]


@dataclass
class _RunState:
    model: object
    best_iteration: int
    temperature: float = 1.0


def _probs(kind: str, task: str, scores: np.ndarray, temp: float) -> np.ndarray:
    if kind == "rank":
        return _softmax(scores, temp)
    if task == "task_a":     # [p_A, p_B]; class 1 == choice "A"
        return np.column_stack([scores, 1.0 - scores])
    return np.column_stack([1.0 - scores, scores])  # task_c: [p_quiet, p_event]


def _predict_runs(exp: _Exp, design: _Design, states: dict[str, _RunState], *, fit_temp: bool,
                  age_prior: AgePriorBaseline | None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for run in RUNS:
        st = states[run]
        scores = _raw_scores(st.model, exp.kind, design.X[run], design.group)
        if exp.kind == "rank" and fit_temp:
            labels = design.y.reshape(-1, design.group).argmax(axis=1)
            st.temperature = fit_temperature(scores, labels)
        probs = _probs(exp.kind, exp.task, scores, st.temperature)
        out[run] = [prediction_record(it, p) for it, p in zip(design.items, probs)]
    if age_prior is not None:
        out["age_prior"] = [prediction_record(it, age_prior.predict_item(it))
                            for it in design.items]
    return out


def _score(exp: _Exp, preds: dict[str, list[dict]], n_resamples: int) -> dict:
    metric = PRIMARY_METRIC[exp.task]
    slices = slice_breakdown(preds, baseline_run="shuffled", target_run="real",
                             primary_metric=metric, n_resamples=n_resamples)
    overall = slices["overall"]
    lf = slices.get("is_low_fame=True")
    if overall["delta"] is None:
        gate = {"task": exp.task, "primary_metric": metric, "verdict": "NO_GO",
                "reasons": ["overall slice too small for a bootstrap delta"], "criteria": {}}
    else:
        sanity_delta = cluster_bootstrap_delta(
            preds["shuffled"], preds["controls_only"], metric, n_resamples=n_resamples
        )
        gate = go_no_go(
            task=exp.task, overall_delta=overall["delta"],
            low_fame_delta=None if lf is None else lf["delta"],
            sanity_delta=sanity_delta,
        )
    return {"task": exp.task, "primary_metric": metric, "slices": slices, "gate": gate}


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def _sorted_items(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda i: (i["person_id"], i["item_id"]))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(to_jsonable(r), separators=(",", ":")) + "\n")


def run_probe(
    items_by_task_split: dict[str, dict[str, list[dict]]],
    births: dict[str, BirthRef],
    engine,
    *,
    params: dict | None = None,
    n_resamples: int = 10_000,
    outdir: str | os.PathLike | None = None,
    age_prior: AgePriorBaseline | None = None,
    eval_test: bool = False,
    min_domain_train: int = MIN_DOMAIN_TRAIN,
    rebuild_features: bool = False,
    feature_cache_dir: str | os.PathLike | None = None,
    meta_inputs: dict | None = None,
    verbose: bool = False,
) -> dict:
    """Run the full probe and return the report dict (also written when ``outdir`` is set).

    ``items_by_task_split[task][split]`` is a list of benchmark items for ``task`` in
    ``{"task_a", "task_b", "task_c"}`` and ``split`` in ``{"train", "dev", "test"}``
    (test is only read when ``eval_test``). ``births`` maps person_id to ``BirthRef``
    for every person and partner. Items are processed sorted by (person_id, item_id).
    """
    log = _Log(verbose)
    hp = {**DEFAULT_PARAMS, **(params or {})}
    engine_version = getattr(engine, "engine_version", "mock-astro-engine")
    out = Path(outdir) if outdir is not None else None
    builder = _FeatureBuilder(
        engine, births,
        cache_dir=feature_cache_dir if feature_cache_dir is not None
        else ((out / "features") if out else None),
        rebuild=rebuild_features, log=log, engine_version=engine_version)
    tasks = [t for t in TASKS if t in items_by_task_split]
    wanted_splits = ("train", "dev") + (("test",) if eval_test else ())
    data: dict[str, dict[str, list[dict]]] = {}
    for t in tasks:
        data[t] = {}
        for s in wanted_splits:
            if s not in items_by_task_split[t] and s != "test":
                raise ValueError(f"missing split {s!r} for {t}")
            data[t][s] = _sorted_items(items_by_task_split[t].get(s, []))
    for t in tasks:
        for s in ("train", "dev"):
            for it in data[t][s]:
                if it["split"] != s:
                    raise ValueError(f"item {it['item_id']} has split {it['split']!r} in {s!r}")

    t_start = time.perf_counter()
    experiments: dict[str, dict] = {}
    test_report: dict[str, dict] = {}
    shap: dict[str, dict] = {}
    best_iters: dict[str, dict] = {}
    timings: dict[str, float] = {"training_seconds": 0.0, "scoring_seconds": 0.0}
    trained: dict[str, tuple[_Exp, dict[str, _RunState]]] = {}
    pred_files: list[tuple[str, dict[str, list[dict]]]] = []
    test_pred_files: list[tuple[str, dict[str, list[dict]]]] = []

    for task in tasks:
        exps = _experiments(task, data[task]["train"], min_domain_train)
        if not data[task]["train"] or not data[task]["dev"]:
            for e in exps:
                experiments[e.name] = {"task": task, "skipped": "empty train or dev split"}
            continue
        base = {s: {m: builder.base_matrix(task, s, data[task][s], m)
                    for m in ("real", "shuffled")} for s in ("train", "dev")}
        for exp in exps:
            tr_idx = exp.select(data[task]["train"])
            dv_idx = exp.select(data[task]["dev"])
            if len(tr_idx) == 0 or len(dv_idx) == 0:
                experiments[exp.name] = {"task": task, "skipped": "no train or dev items"}
                continue
            d_tr = _make_design(task, data[task]["train"], base["train"], tr_idx, exp.subtype)
            d_dv = _make_design(task, data[task]["dev"], base["dev"], dv_idx, exp.subtype)
            if exp.kind == "binary" and len(np.unique(d_tr.y)) < 2:
                experiments[exp.name] = {"task": task, "skipped": "single-class train labels"}
                continue
            states: dict[str, _RunState] = {}
            t0 = time.perf_counter()
            for run in RUNS:
                model, best = _train(exp.kind, d_tr, d_dv, run, hp)
                states[run] = _RunState(model, best)
                log(f"{exp.name}/{run}: best_iteration={best}")
            timings["training_seconds"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            preds = _predict_runs(exp, d_dv, states, fit_temp=True, age_prior=age_prior)
            res = _score(exp, preds, n_resamples)
            timings["scoring_seconds"] += time.perf_counter() - t0
            res.update({
                "kind": exp.kind, "n_train_items": len(d_tr.items), "n_dev_items": len(d_dv.items),
                "temperature": {r: states[r].temperature for r in RUNS} if exp.kind == "rank"
                else None,
            })
            experiments[exp.name] = res
            best_iters[exp.name] = {r: states[r].best_iteration for r in RUNS}
            shap[exp.name] = {
                r: _top_features(states[r].model, d_dv.X[r], d_dv.names["full"])
                for r in ("real", "shuffled")
            }
            pred_files.append((exp.name, preds))
            trained[exp.name] = (exp, states)
            g = res["gate"]
            log(f"{exp.name}: {PRIMARY_METRIC[task]} real="
                f"{res['slices']['overall']['runs']['real'][PRIMARY_METRIC[task]]:.4f} shuffled="
                f"{res['slices']['overall']['runs']['shuffled'][PRIMARY_METRIC[task]]:.4f} -> "
                f"{g['verdict']}")
        del base

    if eval_test:
        for task in tasks:
            todo = [n for n, (e, _) in trained.items() if e.task == task]
            if not todo or not data[task]["test"]:
                continue
            base_t = {m: builder.base_matrix(task, "test", data[task]["test"], m)
                      for m in ("real", "shuffled")}
            for name in todo:
                exp, states = trained[name]
                idx = exp.select(data[task]["test"])
                if len(idx) == 0:
                    continue
                d_te = _make_design(task, data[task]["test"], base_t, idx, exp.subtype)
                preds = _predict_runs(exp, d_te, states, fit_temp=False, age_prior=age_prior)
                res = _score(exp, preds, n_resamples)
                res["n_test_items"] = len(d_te.items)
                test_report[name] = res
                test_pred_files.append((name, preds))

    # ----- verdict ----------------------------------------------------------
    per_exp = {n: e["gate"]["verdict"] if "gate" in e else "SKIPPED" for n, e in experiments.items()}
    go = [n for n, v in per_exp.items() if v == "GO"]
    nogo = [n for n, v in per_exp.items() if v == "NO_GO"]
    if "task_b_pooled" in per_exp and per_exp["task_b_pooled"] != "SKIPPED":
        overall = per_exp["task_b_pooled"]
        basis = "task_b_pooled (primary task)"
    else:
        overall = "GO" if go else "NO_GO"
        basis = "any experiment (task_b_pooled not run)"
    verdict = {
        "overall": overall,
        "overall_basis": basis,
        "experiments": per_exp,
        "go": go,
        "no_go": nogo,
        "summary": f"{overall}: {len(go)} of {len(go) + len(nogo)} experiments pass the LLD 5.4 "
                   f"gate on dev ({', '.join(go) if go else 'none'}); overall decided by {basis}.",
    }
    meta = {
        "inputs": meta_inputs or {},
        "row_counts": {t: {s: len(v) for s, v in splits.items()} for t, splits in data.items()},
        "n_features": _NF,
        "feature_names_sha256": FEATURE_NAMES_SHA256,
        "engine_version": engine_version,
        "hyperparameters": hp,
        "n_resamples": n_resamples,
        "eval_test": eval_test,
        "best_iterations": best_iters,
        "timings": {
            **{k: round(v, 3) for k, v in timings.items()},
            "feature_extraction_seconds": round(builder.seconds_extracting, 3),
            "feature_windows_extracted": builder.windows_extracted,
            "feature_seconds_per_1000_windows": round(
                1000 * builder.seconds_extracting / builder.windows_extracted, 3)
            if builder.windows_extracted else None,
            "feature_cache_hits": builder.cache_hits,
            "total_seconds": round(time.perf_counter() - t_start, 3),
        },
    }
    report = {"meta": meta, "experiments": experiments, "verdict": verdict}
    if eval_test:
        report["test"] = {
            "note": "informational only; sealed split, does not affect the verdict",
            "experiments": test_report,
        }
    report = to_jsonable(report)
    shap = to_jsonable(shap)

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        (out / "shap_top_features.json").write_text(json.dumps(shap, indent=1), encoding="utf-8")
        for name, preds in pred_files:
            for run, recs in preds.items():
                _write_jsonl(out / "predictions" / f"{name}_{run}.jsonl", recs)
        for name, preds in test_pred_files:
            for run, recs in preds.items():
                _write_jsonl(out / "predictions" / "test" / f"{name}_{run}.jsonl", recs)
        for name, (_, states) in trained.items():
            for run, st in states.items():
                p = out / "models" / f"{name}_{run}.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                st.model.save_model(str(p))
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load_items(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _slim_events(events) -> list[dict]:
    keys = ("event_type", "qa_flags", "confidence", "age_at_event", "date", "polarity")
    return [{k: e.get(k) for k in keys} for e in events or []]


def _format_table(report: dict) -> str:
    rows = [("experiment", "metric", "real", "shuffled", "controls", "age_prior",
             "delta", "ci95", "verdict")]
    for name, e in report["experiments"].items():
        if "gate" not in e:
            rows.append((name, "-", "-", "-", "-", "-", "-", "-", f"SKIPPED ({e.get('skipped')})"))
            continue
        m = e["primary_metric"]
        ov = e["slices"]["overall"]
        r = ov["runs"]

        def f(run):
            v = r.get(run, {}).get(m) if run in r else None
            return "-" if v is None else f"{v:.4f}"

        d = ov["delta"]
        rows.append((name, m, f("real"), f("shuffled"), f("controls_only"), f("age_prior"),
                     "-" if d is None else f"{d['delta']:+.4f}",
                     "-" if d is None else f"[{d['ci_low']:+.4f},{d['ci_high']:+.4f}]",
                     e["gate"]["verdict"]))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows]
    lines.append("")
    lines.append(report["verdict"]["summary"])
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 2 LightGBM signal probe (real vs shuffled)")
    ap.add_argument("--timelines", required=True)
    ap.add_argument("--tasks-dir", default="data/eval/tasks")
    ap.add_argument("--splits", default="data/eval/splits.jsonl")
    ap.add_argument("--astro-core-path", default=None,
                    help="private astro_core checkout; only used with --engine astro_core "
                         "(or set ASTROSOFT_CORE_PATH)")
    ap.add_argument("--cache", default="data/eval/cache_astro.sqlite")
    ap.add_argument("--outdir", default="data/probe")
    ap.add_argument("--engine", choices=("swisseph", "astro_core", "mock"), default="swisseph")
    ap.add_argument("--tasks", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=0, help="LightGBM threads (0 = library default)")
    ap.add_argument("--n-resamples", type=int, default=10_000)
    ap.add_argument("--max-items", type=int, default=None,
                    help="cap items per task per split (first N by sorted item_id)")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--rebuild-features", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    log = _Log(True)
    stages: dict[str, float] = {}
    tasks_dir = Path(args.tasks_dir)
    splits = ("train", "dev") + (("test",) if args.eval_test else ())
    task_names = [f"task_{t}" for t in args.tasks]

    # ---- load -------------------------------------------------------------
    t0 = time.perf_counter()
    items: dict[str, dict[str, list[dict]]] = {}
    full_c_train: list[dict] = []
    for task in task_names:
        items[task] = {}
        for split in splits:
            path = tasks_dir / split / f"{task}.jsonl"
            rows = _load_items(path)
            log(f"loaded {len(rows)} items from {path}")
            if task == "task_c" and split == "train":
                full_c_train = rows
            if args.max_items is not None:
                rows = sorted(rows, key=lambda r: r["item_id"])[: args.max_items]
            items[task][split] = rows
    split_by_person: dict[str, str] = {}
    with Path(args.splits).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                split_by_person[r["person_id"]] = r["split"]
    needed = {i["person_id"] for t in items.values() for v in t.values() for i in v}
    needed |= {i["shuffled_partner_id"] for t in items.values() for v in t.values() for i in v}
    births: dict[str, BirthRef] = {}
    slim: list[dict] = []
    with Path(args.timelines).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec.get("person_id")
            birth = rec.get("birth") or {}
            if pid in needed and birth.get("utc_iso"):
                births[pid] = BirthRef(pid, birth["utc_iso"], float(birth["lat"]),
                                       float(birth["lon"]))
            if split_by_person.get(pid) == "train":
                slim.append({
                    "person_id": pid, "gender": rec.get("gender"),
                    "birth": {"utc_iso": birth.get("utc_iso")},
                    "timeline_meta": {"observed_until": (rec.get("timeline_meta") or {})
                                      .get("observed_until")},
                    "events": _slim_events(rec.get("events")),
                })
    missing = needed - set(births)
    if missing:
        raise SystemExit(f"{len(missing)} people missing from timelines, e.g. {sorted(missing)[:3]}")
    age_prior = AgePriorBaseline().fit(slim, split_by_person, full_c_train)
    del slim
    stages["load_seconds"] = time.perf_counter() - t0
    log(f"load done: {len(births)} people, age prior fit on {age_prior.n_people} train people")

    # ---- engine + warm-up -------------------------------------------------
    t0 = time.perf_counter()
    engine = None
    try:
        if args.engine in ("swisseph", "astro_core"):
            from ..eval.astro_core_adapter import (
                CachedAstroEngine, make_engine, warm_cache, warm_sky)

            try:  # fail fast with a clean message if the backend is unavailable
                make_engine(args.engine, args.astro_core_path)
            except RuntimeError as exc:
                raise SystemExit(f"error: engine {args.engine!r} unavailable: {exc}") from None

            dates: set[str] = set()
            for task, by_split in items.items():
                for rows in by_split.values():
                    for it in rows:
                        person = births[it["person_id"]]
                        partner = births[it["shuffled_partner_id"]]
                        for k in WINDOW_KEYS[task]:
                            mid = it["windows"][k]["midpoint"]
                            dates.add(mid[:10])
                            dates.add(shifted_date(mid, person, partner))
            triples = [(b.birth_utc_iso, b.lat, b.lon) for b in births.values()]
            log(f"warming {len(triples)} births and {len(dates)} sky dates ({args.workers} workers)")
            wc = warm_cache(triples, cache_path=args.cache, astro_core_path=args.astro_core_path,
                            engine_kind=args.engine, workers=args.workers)
            log(f"warm_cache: {wc}")
            ws = warm_sky(dates, cache_path=args.cache, astro_core_path=args.astro_core_path,
                          engine_kind=args.engine, workers=args.workers)
            log(f"warm_sky: {ws}")
            engine = CachedAstroEngine(make_engine(args.engine, args.astro_core_path), args.cache)
        else:
            engine = MockAstroEngine()
        stages["warmup_seconds"] = time.perf_counter() - t0

        params = {"n_jobs": args.n_jobs} if args.n_jobs > 0 else None
        report = run_probe(
            items, births, engine, params=params, n_resamples=args.n_resamples,
            outdir=args.outdir, age_prior=age_prior, eval_test=args.eval_test,
            rebuild_features=args.rebuild_features, verbose=True,
            meta_inputs={
                "timelines": args.timelines, "tasks_dir": args.tasks_dir, "splits": args.splits,
                "astro_core_path": args.astro_core_path, "cache": args.cache,
                "engine": args.engine, "tasks": task_names, "max_items": args.max_items,
            },
        )
    finally:
        if engine is not None and hasattr(engine, "close"):
            engine.close()

    # Add load / warm-up stage timings to the on-disk report.
    path = Path(args.outdir) / "probe_report.json"
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    on_disk["meta"]["timings"].update({k: round(v, 3) for k, v in stages.items()})
    path.write_text(json.dumps(on_disk, indent=1), encoding="utf-8")
    print(_format_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
