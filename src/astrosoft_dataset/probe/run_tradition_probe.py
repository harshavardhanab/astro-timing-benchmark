"""Unified multi-tradition probe runner (LLD 6.1): standard + residual (init_score) modes.

One ``FeatureProvider`` per tradition (``parashari_compact``, ``jaimini``, ``varshaphal``,
``kp``, ``western_modern``, ``hellenistic``, ``bazi``, ``all_combined``) feeds the same real /
shuffled / controls_only / age_prior comparison used by ``train_lgbm`` on the same Stage 1
benchmark. Everything generic (experiments,
temperature fitting, scoring, DEFAULT_PARAMS) is imported from ``train_lgbm``.

Real vs shuffled (this module's job, the providers know nothing about it)::

    real      subject = person,                 eval_date = window midpoint[:10]
    shuffled  subject = item["shuffled_partner_id"],
              eval_date = shifted_date(midpoint, person, partner)

Controls (age_mid, age_mid_sq, gender_is_male, birth_year) always come from the PERSON, so the
control columns are identical in both modes. Routing inputs ``(domain_id, event_type)`` come
from the item inputs only, never from ``ground_truth``.

Gender: providers that declare ``needs_gender`` (BaZi: Da Yun direction, gendered star routing)
additionally receive ``gender=item["gender"]``, i.e. the PERSON's gender, in both modes. This is
leak-free because ``splits.jsonl`` only pairs a person with a same-gender shuffled partner, so
the partner chart is read with the gender it would have had anyway. All other providers keep
the four-argument ``extract`` and never see it. ``bazi`` is selectable on its own but is not
part of ``all_combined`` (fixed Vedic combination, see ``_COMBINED_TRADITIONS``).

Base matrix per (task, split, mode): ``[4 controls | provider window features]`` (float32).

Residual mode (LLD 6.1)
-----------------------
1. ``controls_only`` booster, early-stopped on dev (as in standard mode) -> dev ``init_score``;
   5-fold person-grouped out-of-fold raw scores with a fixed ``best_iteration`` rounds ->
   train ``init_score``.
2. ``real`` / ``shuffled`` boosters on top of the init scores (learning_rate 0.02, early
   stopping 50). If the best dev metric does not strictly beat the init-only dev metric the
   booster is dropped (0 trees, scores == init).
3. Final raw margin = init + booster.predict(raw_score=True, num_iteration=best); rank margins
   go through a dev-fitted softmax temperature, binary margins through a sigmoid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..eval.astro_protocol import BirthRef, MockAstroEngine, shifted_date
from ..eval.baselines import WINDOW_KEYS, AgePriorBaseline, item_label, prediction_record
from ..eval.domains import DOMAIN_BHAVAS, target_bhavas, target_varga
from ..eval.report import to_jsonable
from .features import CATEGORICAL_FEATURES, CONTROL_FEATURES, WINDOW_FEATURES, control_features
from .train_lgbm import (
    A2_DOMAIN_VARGA,
    DEFAULT_PARAMS,
    MIN_DOMAIN_TRAIN,
    PRIMARY_METRIC,
    TASKS,
    _Design,
    _DOMAIN_CODE,
    _TYPE_CODE,
    _ChartMemoEngine,
    _Exp,
    _experiments,
    _load_items,
    _Log,
    _probs,
    _rows,
    _score,
    _sha,
    _slim_events,
    _sorted_items,
    _write_jsonl,
    fit_temperature,
)

TRADITIONS = ("parashari_compact", "jaimini", "varshaphal", "kp", "western_modern",
              "hellenistic", "bazi", "all_combined")
MODES = ("standard", "residual")
RUNS = ("real", "shuffled", "controls_only")
N_CTRL = len(CONTROL_FEATURES)
RESIDUAL_LR = 0.02
RESIDUAL_ES_ROUNDS = 50
OOF_FOLDS = 5
_CAT_COLS = ("target_domain_id", "target_event_type")

# Registry of the tradition feature modules (imported lazily).
_TRADITION_MODULES = {
    "jaimini": ("features_jaimini", "JaiminiFeatures"),
    "varshaphal": ("features_varshaphal", "VarshaphalFeatures"),
    "kp": ("features_kp", "KPFeatures"),
    "western_modern": ("features_western", "WesternFeatures"),
    "hellenistic": ("features_hellenistic", "HellenisticFeatures"),
    "bazi": ("features_bazi", "BaZiFeatures"),
}
# Vedic traditions combined (with parashari_compact) into ``all_combined``. Kept fixed so that
# existing all_combined results stay comparable when new traditions are registered.
_COMBINED_TRADITIONS = ("jaimini", "varshaphal", "kp")

# --------------------------------------------------------------------------
# Compact Parashari subset (fixed, documented): 32 numeric window-varying timing signals
# that are not in CATEGORICAL_FEATURES: dasha-lord / target-house activation, dasha-lord
# quality, double transit and Gochara (Sade Sati family) signals. All are columns of
# probe.features.WINDOW_FEATURES, exposed with a "p_" prefix.
# --------------------------------------------------------------------------
PARASHARI_COMPACT_SOURCE: tuple[str, ...] = (
    # dasha lord x target house (8)
    "md_rules_target", "ad_rules_target", "md_in_target", "ad_in_target",
    "md_aspects_target", "ad_aspects_target",
    "md_conjunct_domain_karaka", "ad_conjunct_domain_karaka",
    # dasha lord quality (8)
    "md_dignity_ord", "ad_dignity_ord", "md_is_func_benefic", "ad_is_func_benefic",
    "md_in_dusthana", "ad_in_dusthana", "md_or_ad_is_maraka", "md_ad_house_dist",
    # target lord (2)
    "target_lord_dignity_ord", "target_lord_in_dusthana",
    # double transit / transit on target (7)
    "double_transit_target_house", "double_transit_target_or_lord",
    "tr_jupiter_on_target_or_lord", "tr_saturn_on_target_or_lord",
    "tr_rahu_on_target_or_lord", "tr_md_or_ad_over_target_or_lord",
    "tr_slow_exact_hit_md_or_ad",
    # Sade Sati family / slow-planet Gochara (7)
    "sade_sati_flag", "kantaka_shani_flag", "ashtama_shani_flag",
    "jupiter_benefic_from_moon", "tr_saturn_from_moon", "tr_jupiter_from_moon",
    "tr_saturn_from_lagna",
)
_wset, _cset = set(WINDOW_FEATURES), set(CATEGORICAL_FEATURES)
assert all(n in _wset and n not in _cset for n in PARASHARI_COMPACT_SOURCE)
assert len(set(PARASHARI_COMPACT_SOURCE)) == len(PARASHARI_COMPACT_SOURCE)
PARASHARI_COMPACT_NAMES: tuple[str, ...] = tuple("p_" + n for n in PARASHARI_COMPACT_SOURCE)
_WIN_IDX = {n: i for i, n in enumerate(WINDOW_FEATURES)}
_COMPACT_IDX = [_WIN_IDX[n] for n in PARASHARI_COMPACT_SOURCE]


# --------------------------------------------------------------------------
# Feature providers
# --------------------------------------------------------------------------
class FeatureProvider:
    """Window features for (subject, eval_date). ``names``/``version``/``name`` are required.

    ``gender`` is only passed (as a keyword) to providers with ``needs_gender = True``; providers
    that do not need it may keep the four-argument ``extract`` signature."""

    name: str = "provider"
    names: tuple[str, ...] = ()
    version: str = "v0"
    needs_gender: bool = False

    def extract(self, subject: BirthRef, eval_date: str, domain_id: str | None,
                event_type: str | None, gender: str | None = None) -> list[float]:
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover - default no-op
        pass


def tradition_cache_path(path: str | None, tradition: str) -> str | None:
    """Per-tradition sqlite file derived from ``--tradition-cache`` (``x.sqlite`` ->
    ``x.<tradition>.sqlite``). Several TraditionCache connections on one file in one process
    keep write transactions open and deadlock each other ("database is locked")."""
    if path is None:
        return None
    p = Path(path)
    return str(p.with_name(f"{p.stem}.{tradition}{p.suffix}"))


class _TraditionProvider(FeatureProvider):
    """Adapter over a ``features_<tradition>`` module (fixed contract)."""

    def __init__(self, tradition: str, cache_path: str | None = None) -> None:
        import importlib

        mod_name, cls_name = _TRADITION_MODULES[tradition]
        try:
            mod = importlib.import_module(f"{__package__}.{mod_name}")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"tradition {tradition!r} unavailable: cannot import {mod_name} ({exc})") from exc
        self.name = tradition
        self.names = tuple(mod.FEATURE_NAMES)
        self.version = str(mod.FEATURE_VERSION)
        self.needs_gender = bool(getattr(mod, "NEEDS_GENDER", False))
        self._f = getattr(mod, cls_name)(tradition_cache_path(cache_path, tradition))

    def extract(self, subject, eval_date, domain_id, event_type, gender=None):
        if self.needs_gender:
            return self._f.window_features(subject, eval_date, domain_id=domain_id,
                                           event_type=event_type, gender=gender)
        return self._f.window_features(subject, eval_date, domain_id=domain_id,
                                       event_type=event_type)

    def close(self) -> None:
        self._f.close()


class ParashariCompactProvider(FeatureProvider):
    """Compact Parashari window features over an ``AstroEngine`` (see PARASHARI_COMPACT_SOURCE)."""

    name = "parashari_compact"
    names = PARASHARI_COMPACT_NAMES

    def __init__(self, engine) -> None:
        self._raw_engine = engine
        self.engine = _ChartMemoEngine(engine)
        self.version = f"parashari-compact-v1/{getattr(engine, 'engine_version', 'mock-astro-engine')}"

    def extract(self, subject, eval_date, domain_id, event_type):
        from .features import window_features

        args = (subject.birth_utc_iso, subject.lat, subject.lon)
        chart = self.engine.get_natal_chart(*args)
        ivs = self.engine.get_dashas(*args, eval_date, eval_date)
        ctx = {
            "mode": "real", "chart": chart, "dasha": ivs[0] if ivs else None,
            "transits": self.engine.get_transits(*args, eval_date), "eval_date": eval_date,
        }
        # Same routing as train_lgbm.target_spec, expressed through (domain_id, event_type).
        if event_type is not None:
            bhavas, varga = target_bhavas(event_type), target_varga(event_type)
        elif domain_id is not None:
            bhavas, varga = DOMAIN_BHAVAS[domain_id], A2_DOMAIN_VARGA[domain_id]
        else:
            bhavas, varga = (1,), "D9"
        full = window_features(ctx, target_bhavas=bhavas, target_varga=varga, domain_id=domain_id)
        return [float(full[i]) for i in _COMPACT_IDX]

    def close(self) -> None:
        if hasattr(self._raw_engine, "close"):
            self._raw_engine.close()


class CombinedProvider(FeatureProvider):
    """Column concatenation of several providers (names already unique via their prefixes)."""

    def __init__(self, parts: list[FeatureProvider], name: str = "all_combined") -> None:
        self.parts = parts
        self.name = name
        self.names = tuple(n for p in parts for n in p.names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("duplicate feature names across combined providers")
        self.version = "+".join(f"{p.name}:{p.version}" for p in parts)
        self.needs_gender = any(_needs_gender(p) for p in parts)

    def extract(self, subject, eval_date, domain_id, event_type, gender=None):
        out: list[float] = []
        for p in self.parts:
            out.extend(_extract(p, subject, eval_date, domain_id, event_type, gender))
        return out

    def close(self) -> None:
        for p in self.parts:
            p.close()


def _needs_gender(provider) -> bool:
    return bool(getattr(provider, "needs_gender", False))


def _extract(provider, subject: BirthRef, eval_date: str, domain_id: str | None,
             event_type: str | None, gender: str | None) -> list[float]:
    """``provider.extract`` with ``gender=`` only for providers that declare ``needs_gender``."""
    if _needs_gender(provider):
        return provider.extract(subject, eval_date, domain_id, event_type, gender=gender)
    return provider.extract(subject, eval_date, domain_id, event_type)


@dataclass
class ProviderSpec:
    """Picklable recipe for building a provider; calling it returns a fresh provider."""

    tradition: str
    tradition_cache: str | None = None
    engine: str = "mock"                   # swisseph | astro_core | mock (Parashari parts)
    astro_core_path: str | None = None
    astro_cache: str | None = None

    def _engine(self):
        if self.engine == "mock":
            return MockAstroEngine()
        from ..eval.astro_core_adapter import CachedAstroEngine, make_engine

        return CachedAstroEngine(make_engine(self.engine, self.astro_core_path), self.astro_cache)

    def __call__(self) -> FeatureProvider:
        return build_provider(self)


def build_provider(spec: ProviderSpec) -> FeatureProvider:
    t = spec.tradition
    if t == "parashari_compact":
        return ParashariCompactProvider(spec._engine())
    if t in _TRADITION_MODULES:
        return _TraditionProvider(t, spec.tradition_cache)
    if t == "all_combined":
        parts: list[FeatureProvider] = [ParashariCompactProvider(spec._engine())]
        parts += [_TraditionProvider(k, spec.tradition_cache) for k in _COMBINED_TRADITIONS]
        return CombinedProvider(parts)
    raise ValueError(f"unknown tradition {t!r}; expected one of {TRADITIONS}")


# --------------------------------------------------------------------------
# Routing, extraction, caching
# --------------------------------------------------------------------------
def route_inputs(task: str, item: dict) -> tuple[str | None, str | None]:
    """(domain_id, event_type) passed to providers; inputs only, never ground_truth."""
    if task == "task_b":
        return item["target_domain_id"], item["target_event_type"]
    if task == "task_a" and item.get("subtype") == "A2_domain":
        return item["target_domain_id"], None
    return None, None


def window_subject(item: dict, key: str, mode: str, births: dict[str, BirthRef]
                   ) -> tuple[BirthRef, str]:
    """(subject, eval_date) for window ``key`` in ``mode`` ('real' | 'shuffled')."""
    person = births[item["person_id"]]
    mid = item["windows"][key]["midpoint"]
    if mode == "real":
        return person, mid[:10]
    partner = births[item["shuffled_partner_id"]]
    return partner, shifted_date(mid, person, partner)


def extract_rows(provider: FeatureProvider, task: str, items: list[dict],
                 births: dict[str, BirthRef], mode: str) -> np.ndarray:
    """Base matrix ``[controls | provider features]``, rows in item-major, window order.

    ``needs_gender`` providers get the item's (person's) gender in both modes."""
    keys = WINDOW_KEYS[task]
    nf = len(provider.names)
    out = np.empty((len(items) * len(keys), N_CTRL + nf), dtype=np.float32)
    r = 0
    for item in items:
        birth_year = births[item["person_id"]].birth_date.year
        dom, etype = route_inputs(task, item)
        for k in keys:
            w = item["windows"][k]
            subject, date = window_subject(item, k, mode, births)
            out[r, :N_CTRL] = control_features(
                age_mid=w["age_mid"], gender=item["gender"], birth_year=birth_year)
            feats = _extract(provider, subject, date, dom, etype, item["gender"])
            if len(feats) != nf:
                raise ValueError(f"{provider.name}: expected {nf} features, got {len(feats)}")
            out[r, N_CTRL:] = feats
            r += 1
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite feature values for {provider.name}/{task}/{mode}")
    return out


_WORKER_PROVIDER: FeatureProvider | None = None


def _worker_init(factory) -> None:
    global _WORKER_PROVIDER
    _WORKER_PROVIDER = factory()
    try:
        from multiprocessing import util

        util.Finalize(None, _WORKER_PROVIDER.close, exitpriority=10)
    except Exception:  # pragma: no cover
        pass


def _worker_chunk(args) -> np.ndarray:
    task, items, births, mode = args
    assert _WORKER_PROVIDER is not None
    return extract_rows(_WORKER_PROVIDER, task, items, births, mode)


class _FeatureBuilder:
    def __init__(self, provider: FeatureProvider, births: dict[str, BirthRef], *,
                 cache_dir, rebuild: bool, log: _Log, workers: int = 1,
                 provider_factory=None) -> None:
        self.provider = provider
        self.births = births
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.rebuild = rebuild
        self.log = log
        self.workers = workers
        self.factory = provider_factory
        self._pool: ProcessPoolExecutor | None = None
        self.windows_extracted = 0
        self.seconds_extracting = 0.0
        self.cache_hits = 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def cache_key(self, task: str, split: str, items: list[dict], mode: str) -> str:
        pids = sorted({i["person_id"] for i in items} | {i["shuffled_partner_id"] for i in items})
        births_sha = _sha([(p, self.births[p].birth_utc_iso, self.births[p].lat,
                            self.births[p].lon) for p in pids if p in self.births])
        keys = WINDOW_KEYS[task]
        proj = [(i["item_id"], i["person_id"], i["shuffled_partner_id"], i["gender"],
                 i.get("target_event_type"), i.get("subtype"), i.get("target_domain_id"),
                 [(i["windows"][k]["midpoint"], i["windows"][k]["age_mid"]) for k in keys])
                for i in items]
        return _sha([self.provider.name, task, split, mode, list(self.provider.names),
                     self.provider.version, _sha(proj), births_sha])[:24]

    def base_matrix(self, task: str, split: str, items: list[dict], mode: str) -> np.ndarray:
        path = None
        if self.cache_dir is not None:
            key = self.cache_key(task, split, items, mode)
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
        self.log(f"features {task}/{split}/{mode}: {out.shape[0]} windows in {dt:.1f}s")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp{os.getpid()}.npy")
            np.save(tmp, out)
            os.replace(tmp, path)
        return out

    def _extract(self, task: str, items: list[dict], mode: str) -> np.ndarray:
        if self.workers <= 1 or self.factory is None or len(items) < 2 * self.workers:
            return extract_rows(self.provider, task, items, self.births, mode)
        if self._pool is None:
            import multiprocessing as mp

            factory = self.factory
            if isinstance(factory, ProviderSpec) and factory.tradition_cache is not None:
                # Concurrent writers hold long sqlite transactions and starve each other
                # ("database is locked"); workers therefore run without the persistent cache
                # (results are persisted in the .npy matrices instead).
                factory = replace(factory, tradition_cache=None)
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context("spawn"),
                initializer=_worker_init, initargs=(factory,))
        n_chunks = min(len(items), self.workers * 4)
        bounds = np.linspace(0, len(items), n_chunks + 1).astype(int)
        jobs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            chunk = items[a:b]
            pids = {i["person_id"] for i in chunk} | {i["shuffled_partner_id"] for i in chunk}
            jobs.append((task, chunk, {p: self.births[p] for p in pids}, mode))
        return np.concatenate(list(self._pool.map(_worker_chunk, jobs)), axis=0)


# --------------------------------------------------------------------------
# Design matrices (generalised train_lgbm._make_design)
# --------------------------------------------------------------------------
def _cat_cols(names: list[str]) -> list[int]:
    return [i for i, n in enumerate(names) if n in _CAT_COLS]


_A_CTRL = ("diff_age_mid", "diff_age_mid_sq", "gender_is_male", "birth_year", "age_mid_mean",
           "target_domain_id")


def _layout_a(base: np.ndarray, pnames: tuple[str, ...], domain_codes: np.ndarray | None):
    xa, xb = base[0::2], base[1::2]
    cols, names = [], []
    diff_idx = [(n, i) for i, n in enumerate(("age_mid", "age_mid_sq"))]
    diff_idx += [(n, N_CTRL + j) for j, n in enumerate(pnames)]
    for n, i in diff_idx:
        cols.append(xa[:, i].astype(np.float64) - xb[:, i])
        names.append("diff_" + n)
    cols.append(xa[:, 2])
    names.append("gender_is_male")
    cols.append(xa[:, 3])
    names.append("birth_year")
    cols.append((xa[:, 0].astype(np.float64) + xb[:, 0]) / 2.0)
    names.append("age_mid_mean")
    if domain_codes is not None:
        cols.append(domain_codes)
        names.append("target_domain_id")
    return np.column_stack(cols).astype(np.float32), names


def make_design(task: str, items: list[dict], base: dict[str, np.ndarray], idx: np.ndarray,
                pnames: tuple[str, ...], subtype: str | None = None) -> _Design:
    sub = [items[i] for i in idx]
    k = len(WINDOW_KEYS[task])
    rows = _rows(idx, k, len(items))
    nf = len(pnames)
    X: dict[str, np.ndarray] = {}
    if task == "task_b":
        dom = np.repeat([_DOMAIN_CODE[i["target_domain_id"]] for i in sub], k)
        typ = np.repeat([_TYPE_CODE[i["target_event_type"]] for i in sub], k)
        names = list(CONTROL_FEATURES) + list(pnames) + list(_CAT_COLS)
        for mode in ("real", "shuffled"):
            m = np.empty((len(sub) * k, N_CTRL + nf + 2), dtype=np.float32)
            m[:, :N_CTRL + nf] = base[mode][rows]
            m[:, N_CTRL + nf] = dom
            m[:, N_CTRL + nf + 1] = typ
            X[mode] = m
        ctrl_idx = list(range(N_CTRL)) + [N_CTRL + nf, N_CTRL + nf + 1]
        y = np.zeros(len(sub) * k, dtype=np.float32)
        for j, item in enumerate(sub):
            y[j * k + item_label(item)] = 1.0
        group = k
    elif task == "task_a":
        dcodes = None
        if subtype == "A2_domain":
            dcodes = np.asarray([_DOMAIN_CODE[i["target_domain_id"]] for i in sub], dtype=float)
        for mode in ("real", "shuffled"):
            X[mode], names = _layout_a(base[mode][rows], pnames, dcodes)
        ctrl_idx = [names.index(n) for n in _A_CTRL if n in names]
        y = np.asarray([1.0 if item_label(i) == 0 else 0.0 for i in sub], dtype=np.float32)
        group = 0
    elif task == "task_c":
        names = list(CONTROL_FEATURES) + list(pnames)
        for mode in ("real", "shuffled"):
            X[mode] = np.ascontiguousarray(base[mode][rows])
        ctrl_idx = list(range(N_CTRL))
        y = np.asarray([item_label(i) for i in sub], dtype=np.float32)
        group = 0
    else:
        raise ValueError(f"unknown task {task!r}")
    X["controls_only"] = np.ascontiguousarray(X["real"][:, ctrl_idx])
    cnames = [names[i] for i in ctrl_idx]
    return _Design(items=sub, y=y, X=X, names={"full": names, "controls_only": cnames},
                   cat={"full": _cat_cols(names), "controls_only": _cat_cols(cnames)}, group=group)


# --------------------------------------------------------------------------
# LightGBM helpers
# --------------------------------------------------------------------------
def _lgb_params(kind: str, hp: dict, *, lr: float | None = None) -> tuple[dict, int, int]:
    p = dict(hp)
    es = int(p.pop("early_stopping_rounds", 50) or 0)
    rounds = int(p.pop("n_estimators"))
    if lr is not None:
        p["learning_rate"] = lr
    if kind == "rank":
        p.update(objective="lambdarank", metric="map", eval_at=[5])
    else:
        p.update(objective="binary", metric="binary_logloss")
    return p, rounds, es


def _dataset(kind: str, X, y, group: int, names, cat, *, init=None, reference=None):
    import lightgbm as lgb

    kw = {"feature_name": names, "categorical_feature": cat, "free_raw_data": False}
    if init is not None:
        kw["init_score"] = np.asarray(init, dtype=np.float64).ravel()
    if reference is not None:
        kw["reference"] = reference
    if kind == "rank":
        return lgb.Dataset(X, y, group=[group] * (len(y) // group), **kw)
    return lgb.Dataset(X, y, **kw)


def _best_iter(model) -> int:
    return int(model.best_iteration) if model.best_iteration > 0 else int(model.current_iteration())


def _fit(kind, d_tr: _Design, d_dv: _Design, key: str, run: str, hp: dict, *, init_tr=None,
         init_dv=None, lr: float | None = None):
    """Early-stopped booster on dev; optional init scores. Returns (model, best_iteration)."""
    import lightgbm as lgb

    p, rounds, es = _lgb_params(kind, hp, lr=lr)
    names, cat = d_tr.names[key], d_tr.cat[key]
    dtr = _dataset(kind, d_tr.X[run], d_tr.y, d_tr.group, names, cat, init=init_tr)
    dvl = _dataset(kind, d_dv.X[run], d_dv.y, d_dv.group, names, cat, init=init_dv, reference=dtr)
    cbs = [lgb.early_stopping(es, verbose=False)] if es else []
    model = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dvl], callbacks=cbs)
    return model, _best_iter(model)


def _margin(model, X: np.ndarray, best: int) -> np.ndarray:
    return np.asarray(model.predict(X, raw_score=True, num_iteration=best), dtype=np.float64)


def final_margin(model, X: np.ndarray, init: np.ndarray, best: int) -> np.ndarray:
    """init + booster margin; exactly ``init`` when the booster has 0 trees (LightGBM's
    ``predict`` never adds the dataset init_score itself)."""
    if model is None or best <= 0:
        return np.asarray(init, dtype=np.float64).copy()
    return np.asarray(init, dtype=np.float64) + _margin(model, X, best)


def person_fold(person_id: str, n_folds: int = OOF_FOLDS) -> int:
    return int(hashlib.sha256(f"fold:{person_id}".encode()).hexdigest()[:12], 16) % n_folds


def oof_folds(items: list[dict], n_folds: int = OOF_FOLDS) -> np.ndarray:
    """Deterministic person-grouped fold id per item."""
    return np.asarray([person_fold(i["person_id"], n_folds) for i in items], dtype=np.int64)


def oof_raw_scores(kind: str, d_tr: _Design, hp: dict, rounds: int,
                   n_folds: int = OOF_FOLDS) -> np.ndarray:
    """Person-grouped out-of-fold raw controls_only margins for the train rows (flat, row order).

    Every fold model uses a fixed ``rounds`` trees (no early stopping, no dev peeking)."""
    import lightgbm as lgb

    folds = oof_folds(d_tr.items, n_folds)
    k = d_tr.group if kind == "rank" else 1
    row_fold = np.repeat(folds, k)
    X, y = d_tr.X["controls_only"], d_tr.y
    names, cat = d_tr.names["controls_only"], d_tr.cat["controls_only"]
    p, _, _ = _lgb_params(kind, hp)
    out = np.zeros(len(y), dtype=np.float64)
    present = [f for f in range(n_folds) if (folds == f).any()]
    if len(present) < 2:
        raise ValueError("residual mode needs at least 2 person folds")
    for f in present:
        te, tr = row_fold == f, row_fold != f
        if kind != "rank" and len(np.unique(y[tr])) < 2:
            prior = float(np.clip(y[tr].mean(), 1e-6, 1 - 1e-6))
            out[te] = math.log(prior / (1 - prior))
            continue
        dtr = _dataset(kind, X[tr], y[tr], d_tr.group, names, cat)
        model = lgb.train(p, dtr, num_boost_round=max(int(rounds), 1))
        out[te] = _margin(model, X[te], max(int(rounds), 1))
    return out


def _mrr(margin: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    true = margin[np.arange(n), labels][:, None]
    greater = (margin > true).sum(axis=1)
    ties = (margin == true).sum(axis=1) - 1
    return float((1.0 / (1.0 + greater + 0.5 * ties)).mean())


def _logloss(margin: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(_sigmoid(margin), 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _dev_metric_better(kind: str, d_dv: _Design, candidate: np.ndarray, init: np.ndarray) -> bool:
    """Strictly better than init-only on dev: higher MRR (rank) / lower logloss (binary)."""
    if kind == "rank":
        g = d_dv.group
        labels = d_dv.y.reshape(-1, g).argmax(axis=1)
        return _mrr(candidate.reshape(-1, g), labels) > _mrr(init.reshape(-1, g), labels)
    return _logloss(candidate, d_dv.y) < _logloss(init, d_dv.y)


@dataclass
class _Fitted:
    """Everything needed to score a design for one (experiment, mode)."""

    mode: str
    kind: str
    task: str
    ctrl_model: object
    ctrl_best: int
    boosters: dict[str, tuple[object, int]]   # real/shuffled (+ controls_only in standard)
    temperature: dict[str, float] = field(default_factory=dict)

    def margins(self, d: _Design) -> dict[str, np.ndarray]:
        init = _margin(self.ctrl_model, d.X["controls_only"], self.ctrl_best)
        out: dict[str, np.ndarray] = {"controls_only": init}
        for run in ("real", "shuffled"):
            model, best = self.boosters[run]
            if self.mode == "residual":
                out[run] = final_margin(model, d.X[run], init, best)
            else:
                out[run] = _margin(model, d.X[run], best)
        if self.kind == "rank":
            out = {r: m.reshape(-1, d.group) for r, m in out.items()}
        return out

    def predict(self, exp: _Exp, d: _Design, *, fit_temp: bool,
                age_prior: AgePriorBaseline | None) -> dict[str, list[dict]]:
        margins = self.margins(d)
        preds: dict[str, list[dict]] = {}
        for run in RUNS:
            m = margins[run]
            if exp.kind == "rank":
                if fit_temp:
                    labels = d.y.reshape(-1, d.group).argmax(axis=1)
                    self.temperature[run] = fit_temperature(m, labels)
                probs = _probs("rank", exp.task, m, self.temperature.get(run, 1.0))
            else:
                probs = _probs("binary", exp.task, _sigmoid(m), 1.0)
            preds[run] = [prediction_record(it, p) for it, p in zip(d.items, probs)]
        if age_prior is not None:
            preds["age_prior"] = [prediction_record(it, age_prior.predict_item(it))
                                  for it in d.items]
        return preds


def fit_experiment(exp: _Exp, d_tr: _Design, d_dv: _Design, hp: dict, modes: tuple[str, ...],
                   log=lambda m: None, n_folds: int = OOF_FOLDS) -> dict[str, _Fitted]:
    """Train the models of every requested mode (the controls_only model is shared)."""
    ctrl_model, ctrl_best = _fit(exp.kind, d_tr, d_dv, "controls_only", "controls_only", hp)
    log(f"{exp.name}/controls_only: best_iteration={ctrl_best}")
    fits: dict[str, _Fitted] = {}
    if "standard" in modes:
        boosters = {"controls_only": (ctrl_model, ctrl_best)}
        for run in ("real", "shuffled"):
            boosters[run] = _fit(exp.kind, d_tr, d_dv, "full", run, hp)
            log(f"{exp.name}/standard/{run}: best_iteration={boosters[run][1]}")
        fits["standard"] = _Fitted("standard", exp.kind, exp.task, ctrl_model, ctrl_best, boosters)
    if "residual" in modes:
        init_tr = oof_raw_scores(exp.kind, d_tr, hp, ctrl_best, n_folds)
        init_dv = _margin(ctrl_model, d_dv.X["controls_only"], ctrl_best)
        boosters = {"controls_only": (ctrl_model, ctrl_best)}
        for run in ("real", "shuffled"):
            model, best = _fit(exp.kind, d_tr, d_dv, "full", run, hp, init_tr=init_tr,
                               init_dv=init_dv, lr=RESIDUAL_LR)
            if best > 0:
                cand = final_margin(model, d_dv.X[run], init_dv, best)
                if not _dev_metric_better(exp.kind, d_dv, cand, init_dv):
                    best = 0
            boosters[run] = (model, best)
            log(f"{exp.name}/residual/{run}: best_iteration={best}")
        fits["residual"] = _Fitted("residual", exp.kind, exp.task, ctrl_model, ctrl_best, boosters)
    return fits


# --------------------------------------------------------------------------
# Verdict, summary
# --------------------------------------------------------------------------
def _verdict(experiments: dict[str, dict]) -> dict:
    per_exp = {n: e["gate"]["verdict"] if "gate" in e else "SKIPPED" for n, e in experiments.items()}
    go = [n for n, v in per_exp.items() if v == "GO"]
    nogo = [n for n, v in per_exp.items() if v == "NO_GO"]
    if per_exp.get("task_b_pooled", "SKIPPED") != "SKIPPED":
        overall, basis = per_exp["task_b_pooled"], "task_b_pooled (primary task)"
    else:
        overall, basis = ("GO" if go else "NO_GO"), "any experiment (task_b_pooled not run)"
    return {
        "overall": overall, "overall_basis": basis, "experiments": per_exp, "go": go,
        "no_go": nogo,
        "summary": f"{overall}: {len(go)} of {len(go) + len(nogo)} experiments pass the LLD 5.4 "
                   f"gate on dev ({', '.join(go) if go else 'none'}); overall decided by {basis}.",
    }


def summary_entry(exp_report: dict, best_iterations: dict | None) -> dict | None:
    if "gate" not in exp_report:
        return None
    m = exp_report["primary_metric"]
    ov = exp_report["slices"]["overall"]
    lf = exp_report["slices"].get("is_low_fame=True") or {}
    d = ov["delta"] or {}
    lfd = lf.get("delta") or {}

    def val(run):
        r = ov["runs"].get(run)
        return None if r is None else r.get(m)

    return {
        "n_dev_items": exp_report.get("n_dev_items"), "primary_metric": m,
        "real": val("real"), "shuffled": val("shuffled"),
        "controls_only": val("controls_only"), "age_prior": val("age_prior"),
        "delta": d.get("delta"), "ci_low": d.get("ci_low"), "ci_high": d.get("ci_high"),
        "p_value": d.get("p_value"), "low_fame_delta": lfd.get("delta"),
        "verdict": exp_report["gate"]["verdict"], "best_iterations": best_iterations or {},
    }


def merge_summary(path: str | os.PathLike, tradition: str, meta: dict,
                  modes: dict[str, dict[str, dict]]) -> dict:
    """Update-in-place merge of ``modes[mode][experiment] = entry`` for ``tradition``.

    Experiments of other traditions / modes / tasks already in the file are preserved."""
    p = Path(path)
    data: dict = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    trad = data.setdefault("traditions", {}).setdefault(tradition, {"meta": {}, "modes": {}})
    trad["meta"] = {**trad.get("meta", {}), **to_jsonable(meta)}
    for mode, exps in modes.items():
        trad["modes"].setdefault(mode, {}).update(to_jsonable(exps))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    return data


def format_table(tradition: str, report: dict) -> str:
    rows = [("tradition", "mode", "experiment", "metric", "real", "shuffled", "controls",
             "age_prior", "delta", "ci95", "verdict")]

    def f(v):
        return "-" if v is None else f"{v:.4f}"

    for mode in MODES:
        if mode not in report:
            continue
        for name, e in report[mode]["experiments"].items():
            s = summary_entry(e, None)
            if s is None:
                rows.append((tradition, mode, name, "-", "-", "-", "-", "-", "-", "-",
                             f"SKIPPED ({e.get('skipped')})"))
                continue
            d = "-" if s["delta"] is None else f"{s['delta']:+.4f}"
            ci = "-" if s["ci_low"] is None else f"[{s['ci_low']:+.4f},{s['ci_high']:+.4f}]"
            rows.append((tradition, mode, name, s["primary_metric"], f(s["real"]),
                         f(s["shuffled"]), f(s["controls_only"]), f(s["age_prior"]), d, ci,
                         s["verdict"]))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows]
    for mode in MODES:
        if mode in report:
            lines.append(f"[{mode}] {report[mode]['verdict']['summary']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def run_tradition_probe(
    items_by_task_split: dict[str, dict[str, list[dict]]],
    births: dict[str, BirthRef],
    provider: FeatureProvider,
    *,
    modes: tuple[str, ...] = MODES,
    params: dict | None = None,
    n_resamples: int = 10_000,
    outdir: str | os.PathLike | None = None,
    age_prior: AgePriorBaseline | None = None,
    eval_test: bool = False,
    min_domain_train: int = MIN_DOMAIN_TRAIN,
    feature_cache_dir: str | os.PathLike | None = None,
    n_folds: int = OOF_FOLDS,
    verbose: bool = False,
    workers: int = 1,
    provider_factory=None,
    rebuild_features: bool = False,
    meta_inputs: dict | None = None,
) -> dict:
    """Run the standard and/or residual probe for one provider and return the report dict.

    ``outdir`` is the probe root: the report goes to ``<outdir>/<provider.name>/``, the
    cross-tradition table to ``<outdir>/multi_tradition_summary.json``. The ``test`` split is
    only read (from ``items_by_task_split``) when ``eval_test`` is true.
    """
    for m in modes:
        if m not in MODES:
            raise ValueError(f"unknown mode {m!r}")
    log = _Log(verbose)
    hp = {**DEFAULT_PARAMS, **(params or {})}
    out = Path(outdir) / provider.name if outdir is not None else None
    builder = _FeatureBuilder(
        provider, births,
        cache_dir=feature_cache_dir if feature_cache_dir is not None
        else ((out / "features") if out else None),
        rebuild=rebuild_features, log=log, workers=workers, provider_factory=provider_factory)
    tasks = [t for t in TASKS if t in items_by_task_split]
    wanted = ("train", "dev") + (("test",) if eval_test else ())
    data: dict[str, dict[str, list[dict]]] = {}
    for t in tasks:
        data[t] = {}
        for s in wanted:
            if s not in items_by_task_split[t] and s != "test":
                raise ValueError(f"missing split {s!r} for {t}")
            data[t][s] = _sorted_items(items_by_task_split[t].get(s, []))
        for s in ("train", "dev"):
            for it in data[t][s]:
                if it["split"] != s:
                    raise ValueError(f"item {it['item_id']} has split {it['split']!r} in {s!r}")

    t_start = time.perf_counter()
    experiments: dict[str, dict[str, dict]] = {m: {} for m in modes}
    best_iters: dict[str, dict[str, dict]] = {m: {} for m in modes}
    test_report: dict[str, dict[str, dict]] = {m: {} for m in modes}
    pred_files: list[tuple[str, str, bool, dict]] = []
    trained: dict[str, tuple[_Exp, dict[str, _Fitted]]] = {}
    timings = {"training_seconds": 0.0, "scoring_seconds": 0.0}
    pnames = tuple(provider.names)

    try:
        for task in tasks:
            exps = _experiments(task, data[task]["train"], min_domain_train)
            if not data[task]["train"] or not data[task]["dev"]:
                for e in exps:
                    for m in modes:
                        experiments[m][e.name] = {"task": task, "skipped": "empty train or dev split"}
                continue
            base = {s: {m: builder.base_matrix(task, s, data[task][s], m)
                        for m in ("real", "shuffled")} for s in ("train", "dev")}
            for exp in exps:
                tr_idx = exp.select(data[task]["train"])
                dv_idx = exp.select(data[task]["dev"])
                skip = None
                if len(tr_idx) == 0 or len(dv_idx) == 0:
                    skip = "no train or dev items"
                if skip is None:
                    d_tr = make_design(task, data[task]["train"], base["train"], tr_idx, pnames,
                                       exp.subtype)
                    d_dv = make_design(task, data[task]["dev"], base["dev"], dv_idx, pnames,
                                       exp.subtype)
                    if exp.kind == "binary" and len(np.unique(d_tr.y)) < 2:
                        skip = "single-class train labels"
                if skip is not None:
                    for m in modes:
                        experiments[m][exp.name] = {"task": task, "skipped": skip}
                    continue
                t0 = time.perf_counter()
                fits = fit_experiment(exp, d_tr, d_dv, hp, modes, log, n_folds)
                timings["training_seconds"] += time.perf_counter() - t0
                for m in modes:
                    t0 = time.perf_counter()
                    preds = fits[m].predict(exp, d_dv, fit_temp=True, age_prior=age_prior)
                    res = _score(exp, preds, n_resamples)
                    timings["scoring_seconds"] += time.perf_counter() - t0
                    res.update({
                        "kind": exp.kind, "n_train_items": len(d_tr.items),
                        "n_dev_items": len(d_dv.items),
                        "temperature": dict(fits[m].temperature) if exp.kind == "rank" else None,
                    })
                    experiments[m][exp.name] = res
                    best_iters[m][exp.name] = {
                        "controls_only": fits[m].ctrl_best,
                        "real": fits[m].boosters["real"][1],
                        "shuffled": fits[m].boosters["shuffled"][1],
                    }
                    pred_files.append((m, exp.name, False, preds))
                    pm = PRIMARY_METRIC[task]
                    r = res["slices"]["overall"]["runs"]
                    log(f"{provider.name}/{m}/{exp.name}: {pm} real={r['real'][pm]:.4f} "
                        f"shuffled={r['shuffled'][pm]:.4f} controls={r['controls_only'][pm]:.4f}"
                        f" -> {res['gate']['verdict']}")
                trained[exp.name] = (exp, fits)
            del base

        if eval_test:
            for task in tasks:
                todo = [n for n, (e, _) in trained.items() if e.task == task]
                if not todo or not data[task]["test"]:
                    continue
                base_t = {m: builder.base_matrix(task, "test", data[task]["test"], m)
                          for m in ("real", "shuffled")}
                for name in todo:
                    exp, fits = trained[name]
                    idx = exp.select(data[task]["test"])
                    if len(idx) == 0:
                        continue
                    d_te = make_design(task, data[task]["test"], base_t, idx, pnames, exp.subtype)
                    for m in modes:
                        preds = fits[m].predict(exp, d_te, fit_temp=False, age_prior=age_prior)
                        res = _score(exp, preds, n_resamples)
                        res["n_test_items"] = len(d_te.items)
                        test_report[m][name] = res
                        pred_files.append((m, name, True, preds))
    finally:
        builder.close()

    report: dict = {
        "meta": {
            "tradition": provider.name, "feature_names": list(pnames),
            "feature_version": provider.version, "n_features": len(pnames),
            "inputs": meta_inputs or {}, "modes": list(modes),
            "row_counts": {t: {s: len(v) for s, v in sp.items()} for t, sp in data.items()},
            "hyperparameters": hp,
            "residual": {"learning_rate": RESIDUAL_LR, "early_stopping_rounds": RESIDUAL_ES_ROUNDS,
                         "oof_folds": n_folds},
            "n_resamples": n_resamples, "eval_test": eval_test, "best_iterations": best_iters,
            "timings": {
                **{k: round(v, 3) for k, v in timings.items()},
                "feature_extraction_seconds": round(builder.seconds_extracting, 3),
                "feature_windows_extracted": builder.windows_extracted,
                "feature_cache_hits": builder.cache_hits,
                "total_seconds": round(time.perf_counter() - t_start, 3),
            },
        },
    }
    for m in modes:
        report[m] = {"experiments": experiments[m], "verdict": _verdict(experiments[m])}
    if eval_test:
        report["test"] = {
            "note": "informational only; sealed split, does not affect the verdict",
            **{m: {"experiments": test_report[m]} for m in modes},
        }
    report = to_jsonable(report)

    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "probe_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        for m, name, is_test, preds in pred_files:
            for run, recs in preds.items():
                sub = Path("predictions") / m / ("test" if is_test else "")
                _write_jsonl(out / sub / f"{name}_{run}.jsonl", recs)
        merge_summary(
            Path(outdir) / "multi_tradition_summary.json", provider.name,
            {"feature_version": provider.version, "n_features": len(pnames),
             "eval_test": eval_test},
            {m: {n: s for n, e in experiments[m].items()
                 if (s := summary_entry(to_jsonable(e), best_iters[m].get(n))) is not None}
             for m in modes})
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-tradition Vedic timing probe "
                                 "(standard + residual LightGBM)")
    ap.add_argument("--tradition", choices=TRADITIONS + ("all",), default="all")
    ap.add_argument("--mode", choices=("standard", "residual", "both"), default="both")
    ap.add_argument("--timelines", required=True)
    ap.add_argument("--tasks-dir", default="data/eval/tasks")
    ap.add_argument("--splits", default="data/eval/splits.jsonl")
    ap.add_argument("--outdir", default="data/probe")
    ap.add_argument("--tradition-cache", default="data/eval/cache_traditions.sqlite")
    ap.add_argument("--cache", default="data/eval/cache_astro.sqlite")
    ap.add_argument("--astro-core-path", default=None)
    ap.add_argument("--engine", choices=("swisseph", "astro_core", "mock"), default="swisseph")
    ap.add_argument("--tasks", nargs="+", choices=("a", "b", "c"), default=["a", "b", "c"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=0, help="LightGBM threads (0 = default)")
    ap.add_argument("--n-resamples", type=int, default=10_000)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--rebuild-features", action="store_true")
    return ap


def _load_inputs(args, log: _Log):
    tasks_dir = Path(args.tasks_dir)
    splits = ("train", "dev") + (("test",) if args.eval_test else ())  # test sealed by default
    task_names = [f"task_{t}" for t in args.tasks]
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
    all_items = [i for t in items.values() for v in t.values() for i in v]
    needed = {i["person_id"] for i in all_items} | {i["shuffled_partner_id"] for i in all_items}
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
    log(f"load done: {len(births)} people, age prior fit on {age_prior.n_people} train people")
    return items, births, age_prior, task_names


def _warm_astro(args, items, births, log) -> None:
    from ..eval.astro_core_adapter import make_engine, warm_cache, warm_sky

    try:
        make_engine(args.engine, args.astro_core_path)
    except RuntimeError as exc:
        raise SystemExit(f"error: engine {args.engine!r} unavailable: {exc}") from None
    dates: set[str] = set()
    for task, by_split in items.items():
        for rows in by_split.values():
            for it in rows:
                person, partner = births[it["person_id"]], births[it["shuffled_partner_id"]]
                for k in WINDOW_KEYS[task]:
                    mid = it["windows"][k]["midpoint"]
                    dates.add(mid[:10])
                    dates.add(shifted_date(mid, person, partner))
    triples = [(b.birth_utc_iso, b.lat, b.lon) for b in births.values()]
    log(f"warming {len(triples)} births and {len(dates)} sky dates ({args.workers} workers)")
    kw = dict(cache_path=args.cache, astro_core_path=args.astro_core_path,
              engine_kind=args.engine, workers=args.workers)
    log(f"warm_cache: {warm_cache(triples, **kw)}")
    log(f"warm_sky: {warm_sky(dates, **kw)}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    log = _Log(True)
    traditions = list(TRADITIONS) if args.tradition == "all" else [args.tradition]
    modes = MODES if args.mode == "both" else (args.mode,)
    items, births, age_prior, task_names = _load_inputs(args, log)
    needs_astro = any(t in ("parashari_compact", "all_combined") for t in traditions)
    if needs_astro and args.engine != "mock":
        _warm_astro(args, items, births, log)
    params = {"n_jobs": args.n_jobs} if args.n_jobs > 0 else None
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    for trad in traditions:
        spec = ProviderSpec(trad, tradition_cache=args.tradition_cache, engine=args.engine,
                            astro_core_path=args.astro_core_path, astro_cache=args.cache)
        try:
            provider = build_provider(spec)
        except RuntimeError as exc:
            raise SystemExit(f"error: {exc}") from None
        try:
            log(f"=== tradition {trad}: {len(provider.names)} features ({provider.version})")
            report = run_tradition_probe(
                items, births, provider, modes=modes, params=params,
                n_resamples=args.n_resamples, outdir=args.outdir, age_prior=age_prior,
                eval_test=args.eval_test, verbose=True, workers=args.workers,
                provider_factory=spec, rebuild_features=args.rebuild_features,
                meta_inputs={"timelines": args.timelines, "tasks_dir": args.tasks_dir,
                             "splits": args.splits, "engine": args.engine,
                             "tasks": task_names, "max_items": args.max_items})
        finally:
            provider.close()
        print(format_table(trad, report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
