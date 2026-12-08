"""Scoring library for comparing model runs on the Stage 1 benchmark tasks.

Implements LLD 4.4 (metrics, person-level cluster bootstrap, mandatory slices)
and LLD 5.4 (go/no-go gate). Pure numpy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

LOGLOSS_EPS = 1e-6
HIGHER_IS_BETTER = {"mrr": True, "accuracy": True, "brier": False, "logloss": False}


# --------------------------------------------------------------------------
# Per-item metrics
# --------------------------------------------------------------------------
def _stack(probs, labels) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=int)
    if p.ndim == 1:
        p = p[None, :]
    return p, y


def item_brier(probs, labels) -> np.ndarray:
    """Multi-class Brier: sum over classes of (p - onehot)^2. Shape (n,)."""
    p, y = _stack(probs, labels)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return ((p - onehot) ** 2).sum(axis=1)


def item_logloss(probs, labels) -> np.ndarray:
    """-log of the true-class probability clipped to [1e-6, 1-1e-6]."""
    p, y = _stack(probs, labels)
    pt = np.clip(p[np.arange(len(y)), y], LOGLOSS_EPS, 1.0 - LOGLOSS_EPS)
    return -np.log(pt)


def item_top1(probs, labels) -> np.ndarray:
    """1.0 if argmax is the label; 1/k credit if label is among k tied maxima."""
    p, y = _stack(probs, labels)
    pt = p[np.arange(len(y)), y]
    is_max = p >= p.max(axis=1, keepdims=True)
    k = is_max.sum(axis=1)
    return np.where(pt >= p.max(axis=1), 1.0 / k, 0.0)


def item_reciprocal_rank(probs, labels) -> np.ndarray:
    """Tie-aware RR: rank = 1 + #greater + (#ties excluding self)/2; RR = 1/rank."""
    p, y = _stack(probs, labels)
    pt = p[np.arange(len(y)), y][:, None]
    greater = (p > pt).sum(axis=1)
    equal = (p == pt).sum(axis=1)  # includes the true class itself
    rank = 1.0 + greater + (equal - 1) / 2.0
    return 1.0 / rank


# --------------------------------------------------------------------------
# AUC / ECE
# --------------------------------------------------------------------------
def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    # boundaries of tie groups
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    new_group[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(new_group)
    ends = np.append(starts[1:], n)
    avg = (starts + 1 + ends) / 2.0  # mean of 1-based ranks start+1..end
    group_id = np.cumsum(new_group) - 1
    ranks[order] = avg[group_id]
    return ranks


def roc_auc(scores, labels) -> float:
    """Binary ROC-AUC (labels in {0,1}, positive = 1), tie-aware. nan if a class is absent."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels).astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    u = ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def expected_calibration_error(confidences, correct, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0,1]; confidence 1.0 falls in the last bin."""
    c = np.asarray(confidences, dtype=float)
    a = np.asarray(correct, dtype=float)
    n = len(c)
    if n == 0:
        return float("nan")
    bins = np.minimum((c * n_bins).astype(int), n_bins - 1)
    bins = np.maximum(bins, 0)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        cnt = int(m.sum())
        if cnt:
            ece += cnt / n * abs(float(a[m].mean()) - float(c[m].mean()))
    return float(ece)


# --------------------------------------------------------------------------
# Aggregate metrics
# --------------------------------------------------------------------------
def _arrays(preds: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray([r["probs"] for r in preds], dtype=float)
    labels = np.asarray([r["label"] for r in preds], dtype=int)
    return probs, labels


def compute_metrics(preds: list[dict]) -> dict:
    """Aggregate metrics for one run on one set of items (single task)."""
    n = len(preds)
    people = {r["person_id"] for r in preds}
    out: dict[str, Any] = {
        "n_items": n,
        "n_people": len(people),
        "brier": float("nan"),
        "logloss": float("nan"),
        "accuracy": float("nan"),
        "mrr": None,
        "auc": None,
        "ece": float("nan"),
    }
    if n == 0:
        return out
    probs, labels = _arrays(preds)
    tasks = {r["task"] for r in preds}
    out["brier"] = float(item_brier(probs, labels).mean())
    out["logloss"] = float(item_logloss(probs, labels).mean())
    top1 = item_top1(probs, labels)
    out["accuracy"] = float(top1.mean())
    if "task_b" in tasks:
        out["mrr"] = float(item_reciprocal_rank(probs, labels).mean())
    if tasks & {"task_a", "task_c"} and not (tasks & {"task_b"}):
        if tasks == {"task_a"}:
            out["auc"] = roc_auc(probs[:, 0], (labels == 0).astype(int))
        elif tasks == {"task_c"}:
            out["auc"] = roc_auc(probs[:, 1], (labels == 1).astype(int))
    conf = probs.max(axis=1)
    out["ece"] = expected_calibration_error(conf, top1 >= 1.0)
    return out


# --------------------------------------------------------------------------
# Cluster bootstrap
# --------------------------------------------------------------------------
def _item_values(preds: list[dict], metric: str) -> np.ndarray:
    probs, labels = _arrays(preds)
    if metric == "mrr":
        return item_reciprocal_rank(probs, labels)
    if metric == "accuracy":
        return item_top1(probs, labels)
    if metric == "brier":
        return item_brier(probs, labels)
    if metric == "logloss":
        return item_logloss(probs, labels)
    raise ValueError(f"unsupported metric {metric!r}; expected one of {sorted(HIGHER_IS_BETTER)}")


def cluster_bootstrap_delta(
    real: list[dict],
    shuffled: list[dict],
    metric: str,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """Person-level cluster bootstrap of Delta = Metric(real) - Metric(shuffled).

    Items are matched by ``item_id``; ValueError on any mismatch. The p-value is
    one-sided with "real better" as the alternative: for higher-is-better metrics
    it is the fraction of resampled deltas <= 0, for lower-is-better metrics the
    fraction >= 0, computed as (count + 1) / (n_resamples + 1).
    """
    if metric not in HIGHER_IS_BETTER:
        raise ValueError(f"unsupported metric {metric!r}; expected one of {sorted(HIGHER_IS_BETTER)}")
    ids_r = [r["item_id"] for r in real]
    ids_s = [r["item_id"] for r in shuffled]
    if len(set(ids_r)) != len(ids_r) or len(set(ids_s)) != len(ids_s):
        raise ValueError("duplicate item_id in predictions")
    if set(ids_r) != set(ids_s):
        raise ValueError("real and shuffled predictions cover different item_ids")
    if not ids_r:
        raise ValueError("no items to bootstrap")
    pos_s = {i: k for k, i in enumerate(ids_s)}
    order = np.asarray([pos_s[i] for i in ids_r])
    shuffled = [shuffled[k] for k in order]
    for a, b in zip(real, shuffled):
        if a["person_id"] != b["person_id"]:
            raise ValueError(f"person_id mismatch for item_id {a['item_id']!r}")

    vr = _item_values(real, metric)
    vs = _item_values(shuffled, metric)
    diff = vr - vs
    person_ids = [r["person_id"] for r in real]
    uniq, inv = np.unique(np.asarray(person_ids, dtype=object).astype(str), return_inverse=True)
    n_people = len(uniq)
    sums = np.bincount(inv, weights=diff, minlength=n_people)
    cnts = np.bincount(inv, minlength=n_people).astype(float)
    n_items = len(real)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=float)
    chunk = max(1, min(n_resamples, 4_000_000 // max(n_people, 1)))
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        idx = rng.integers(0, n_people, size=(m, n_people))
        deltas[done : done + m] = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        done += m

    hib = HIGHER_IS_BETTER[metric]
    count = int((deltas <= 0).sum() if hib else (deltas >= 0).sum())
    return {
        "metric": metric,
        "real": float(vr.mean()),
        "shuffled": float(vs.mean()),
        "delta": float(diff.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_value": (count + 1) / (n_resamples + 1),
        "higher_is_better": hib,
        "n_people": int(n_people),
        "n_items": int(n_items),
        "n_resamples": int(n_resamples),
    }


# --------------------------------------------------------------------------
# Slices
# --------------------------------------------------------------------------
def _slice_defs(items: list[dict]) -> dict[str, Any]:
    """Map slice key -> predicate over a record (from reference run's records)."""
    defs: dict[str, Any] = {"overall": lambda r: True}

    def add(field: str, values) -> None:
        for v in values:
            defs[f"{field}={v}"] = (lambda r, f=field, v=v: r.get(f) == v)

    add("rodden_rating", ["AA", "A"])
    add("is_low_fame", [True, False])
    add("has_layer3", [True, False])
    add("date_precision", ["day", "month", "year"])
    for field in ("domain_id", "target_event_type", "subtype"):
        vals = sorted({r.get(field) for r in items if r.get(field) is not None})
        add(field, vals)
    return defs


def slice_breakdown(
    preds_by_run: dict[str, list[dict]],
    *,
    baseline_run: str = "shuffled",
    target_run: str = "real",
    primary_metric: str,
    n_resamples: int = 10_000,
    seed: int = 42,
    min_items: int = 30,
) -> dict:
    """Metrics for every run and bootstrap delta (target - baseline) per slice.

    Fixed slices (overall, rodden_rating, is_low_fame, has_layer3, date_precision)
    are always emitted, even when empty; domain_id / target_event_type / subtype
    slices are emitted for values present in the data. Slices smaller than
    ``min_items`` report metrics but ``delta: None`` and ``skipped: "too_few_items"``.
    """
    if baseline_run not in preds_by_run or target_run not in preds_by_run:
        raise ValueError("preds_by_run must contain both baseline_run and target_run")
    ref = preds_by_run[target_run]
    defs = _slice_defs(ref)
    out: dict[str, Any] = {}
    for key, pred in defs.items():
        # Slice membership is decided from the target run's metadata, by item_id.
        ids = {r["item_id"] for r in ref if pred(r)}
        runs = {
            name: compute_metrics([r for r in recs if r["item_id"] in ids])
            for name, recs in preds_by_run.items()
        }
        entry: dict[str, Any] = {"n_items": len(ids), "runs": runs, "delta": None}
        if len(ids) < min_items:
            entry["skipped"] = "too_few_items"
        else:
            entry["delta"] = cluster_bootstrap_delta(
                [r for r in ref if r["item_id"] in ids],
                [r for r in preds_by_run[baseline_run] if r["item_id"] in ids],
                primary_metric,
                n_resamples=n_resamples,
                seed=seed,
            )
        out[key] = entry
    return out


# --------------------------------------------------------------------------
# Go / No-Go
# --------------------------------------------------------------------------
GO_THRESHOLDS = {"task_a": 0.025, "task_b": 0.020, "task_c": 0.025}
GO_PRIMARY_METRIC = {"task_a": "accuracy", "task_b": "mrr", "task_c": "accuracy"}
GO_P_THRESHOLD = 0.01


def go_no_go(
    *,
    task: str,
    overall_delta: dict,
    low_fame_delta: dict | None,
    sanity_delta: dict | None,
) -> dict:
    """Go/No-Go gate per LLD 5.4.

    Criteria: (1) delta >= +0.020 MRR (task_b) or +0.025 accuracy (task_a);
    task_c is not specified in the LLD and uses the task_a threshold of +0.025
    accuracy. (2) bootstrap ci_low strictly > 0 and p_value < 0.01. (3) low-fame
    delta point estimate > 0 (same sign as the overall positive delta). If the
    low-fame slice is missing or skipped the criterion is None and the verdict is
    NO_GO ("low_fame_slice_unavailable"). (4) sanity: one-sided person-level
    cluster bootstrap test of shuffled - controls_only on the primary metric;
    fails only when shuffled statistically exceeds controls_only (ci_low > 0 for
    higher-is-better, or ci_high < 0 for lower-is-better, AND p_value < 0.01),
    or fails closed ("sanity_check_unavailable") if sanity_delta is None or NaN.
    """
    if task not in GO_THRESHOLDS:
        raise ValueError(f"unknown task {task!r}")
    thr = GO_THRESHOLDS[task]
    reasons: list[str] = []
    delta = overall_delta.get("delta")
    ci_low = overall_delta.get("ci_low")
    pval = overall_delta.get("p_value")

    def _ok(x) -> bool:
        return x is not None and not (isinstance(x, float) and math.isnan(x))

    c_delta = _ok(delta) and delta >= thr
    c_ci = _ok(ci_low) and ci_low > 0.0
    c_p = _ok(pval) and pval < GO_P_THRESHOLD
    if not c_delta:
        reasons.append(f"delta {delta} below threshold +{thr}")
    if not c_ci:
        reasons.append(f"CI lower bound {ci_low} is not > 0")
    if not c_p:
        reasons.append(f"p_value {pval} is not < {GO_P_THRESHOLD}")

    lf = None if low_fame_delta is None else low_fame_delta.get("delta")
    if not _ok(lf):
        c_lf = None
        reasons.append("low_fame_slice_unavailable")
    else:
        c_lf = bool(lf > 0 and _ok(delta) and delta > 0)
        if not c_lf:
            reasons.append(f"low-fame delta {lf} is not positive (same sign as overall)")

    s_delta = None if sanity_delta is None else sanity_delta.get("delta")
    s_ci_low = None if sanity_delta is None else sanity_delta.get("ci_low")
    s_ci_high = None if sanity_delta is None else sanity_delta.get("ci_high")
    s_pval = None if sanity_delta is None else sanity_delta.get("p_value")
    hib = HIGHER_IS_BETTER[GO_PRIMARY_METRIC[task]]
    if sanity_delta is not None and sanity_delta.get("higher_is_better") is not None:
        hib = bool(sanity_delta["higher_is_better"])
    if not (_ok(s_delta) and _ok(s_ci_low) and _ok(s_ci_high) and _ok(s_pval)):
        c_sanity = False
        reasons.append("sanity_check_unavailable")
    else:
        c_ci_pos = (s_ci_low > 0.0) if hib else (s_ci_high < 0.0)
        c_p_sig = s_pval < GO_P_THRESHOLD
        leaked = bool(c_ci_pos and c_p_sig)
        c_sanity = not leaked
        if not c_sanity:
            reasons.append(
                f"sanity check failed: shuffled significantly exceeds controls_only "
                f"(delta={s_delta:+.6f}, ci=[{s_ci_low:+.6f}, {s_ci_high:+.6f}], p={s_pval:.4g})"
            )

    go = bool(c_delta and c_ci and c_p and c_lf is True and c_sanity)
    return {
        "task": task,
        "primary_metric": GO_PRIMARY_METRIC[task],
        "criteria": {
            "delta_threshold": {"value": delta, "threshold": thr, "passed": bool(c_delta)},
            "ci_lower_bound": {"value": ci_low, "threshold": 0.0, "passed": bool(c_ci)},
            "p_value": {"value": pval, "threshold": GO_P_THRESHOLD, "passed": bool(c_p)},
            "low_fame_persistence": {
                "value": lf if _ok(lf) else None,
                "threshold": 0.0,
                "passed": c_lf,
            },
            "sanity_shuffled_vs_controls": {
                "value": s_delta if _ok(s_delta) else None,
                "ci_low": s_ci_low if _ok(s_ci_low) else None,
                "ci_high": s_ci_high if _ok(s_ci_high) else None,
                "p_value": s_pval if _ok(s_pval) else None,
                "threshold_p": GO_P_THRESHOLD,
                "passed": c_sanity,
            },
        },
        "verdict": "GO" if go else "NO_GO",
        "reasons": [] if go else reasons,
    }


# --------------------------------------------------------------------------
# JSON helper
# --------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays to plain Python; nan/inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return obj
