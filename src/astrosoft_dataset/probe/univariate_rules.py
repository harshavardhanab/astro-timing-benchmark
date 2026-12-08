"""Univariate classical-rule suite on Task B (LLD 6.2).

For every textbook rule ``r`` and every applicable Task B item (filtered by the item's
``target_event_type`` / ``target_domain_id`` inputs), the rule's 0/1 activation is evaluated in
each of the 5 candidate windows, in real mode (subject = person, eval_date = midpoint) and in
shuffled mode (subject = the pre-assigned partner, eval_date = ``shifted_date``). Per item::

    d = a[true window] - mean(a[4 decoy windows])

Reported per rule: mean d (real), mean d (shuffled), activation base rate and the paired
difference ``real d - shuffled d`` with a person-level cluster bootstrap (95% percentile CI;
two-sided p = 2 * min(frac<=0, frac>=0) with the (count+1)/(n+1) convention), then
Benjamini-Hochberg FDR across all rules (q < 0.05 flag).

Rules are declarative ``Rule`` records; activation sources are pluggable (``tradition ->
source`` with ``snapshot(subject, eval_date)``) so tests can inject fakes. Parashari rules are
implemented directly on ``eval.swe_utils`` (Lahiri) and need no astro_core.

Snapshots carry no gender. The one gendered rule (BaZi spouse star) therefore has two snapshot
keys (``_m`` / ``_f``) and its activation picks one from ``item["gender"]``, the person's gender
in both modes (equal to the shuffled partner's by the ``splits.jsonl`` pairing).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..eval.astro_protocol import BirthRef
from ..eval.baselines import WINDOW_KEYS, item_label
from ..eval.domains import DOMAIN_PRIMARY_BHAVA, DOMAINS
from ..eval.report import to_jsonable
from .run_tradition_probe import tradition_cache_path, window_subject

FDR_Q = 0.05
_SPLITS_DEFAULT = ("train", "dev")
_JUP_OFFSETS = frozenset({0, 4, 6, 8})   # occupy, 5th, 7th, 9th
_SAT_OFFSETS = frozenset({0, 2, 6, 9})   # occupy, 3rd, 7th, 10th


# --------------------------------------------------------------------------
# Rule definition
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    """``activation(snapshot, item) -> 0/1`` where ``snapshot`` comes from ``sources[tradition]``."""

    name: str
    tradition: str
    description: str
    item_filter: Callable[[dict], bool]
    activation: Callable[[object, dict], int]


def _event(*types: str) -> Callable[[dict], bool]:
    return lambda it: it.get("target_event_type") in types


def _domain(*domains: str) -> Callable[[dict], bool]:
    return lambda it: it.get("target_domain_id") in domains


def _key(k: str) -> Callable[[object, dict], int]:
    return lambda snap, item: int(snap[k])


def _domain_key(base: str) -> Callable[[object, dict], int]:
    """Pooled rule: picks the per-domain activation ``<base>__<target_domain_id>``."""
    return lambda snap, item: int(snap[f"{base}__{item['target_domain_id']}"])


def _bazi_spouse_star(snap, item: dict) -> int:
    """Gender-appropriate spouse star (male: Wealth, female: Officer), by the item's gender."""
    from ..eval.bazi import is_male

    return int(snap["bzr_spouse_star_m" if is_male(item["gender"]) else "bzr_spouse_star_f"])


# --------------------------------------------------------------------------
# Parashari snapshot source (swe_utils only)
# --------------------------------------------------------------------------
class ParashariSwissEphSource:
    """Per (subject, eval_date) snapshot: natal signs, transit Jupiter/Saturn signs, MD/AD."""

    def __init__(self, max_tables: int = 4096) -> None:
        self._tables: dict[str, object] = {}
        self._max = max_tables

    def _table(self, subject: BirthRef, natal: dict):
        from ..eval.swe_utils import VimshottariTable

        t = self._tables.get(subject.person_id)
        if t is None:
            if len(self._tables) >= self._max:
                self._tables.clear()
            t = VimshottariTable(natal["lon"]["Moon"], natal["jd"])
            self._tables[subject.person_id] = t
        return t

    def snapshot(self, subject: BirthRef, eval_date: str) -> dict:
        from ..eval.swe_utils import natal_positions, sign_idx, sky_longitudes

        natal = natal_positions(subject)
        sky = sky_longitudes(eval_date)
        md_ad = self._table(subject, natal).at_date(eval_date)
        return {
            "lagna": natal["lagna_idx"], "natal_sign": natal["sign"],
            "moon_sign": natal["sign"]["Moon"],
            "jup": sign_idx(sky["Jupiter"]), "sat": sign_idx(sky["Saturn"]),
            "dasha": md_ad,
        }

    def close(self) -> None:
        self._tables.clear()


def _hits(target_sign: int, transit_sign: int, offsets) -> bool:
    return (target_sign - transit_sign) % 12 in offsets


def _double_transit(house: int) -> Callable[[dict, dict], int]:
    def act(s: dict, item: dict) -> int:
        from ..eval.swe_utils import SIGN_LORD_BY_IDX

        target = (s["lagna"] + house - 1) % 12
        lord_sign = s["natal_sign"][SIGN_LORD_BY_IDX[target]]
        targets = (target, lord_sign)
        jup = any(_hits(t, s["jup"], _JUP_OFFSETS) for t in targets)
        sat = any(_hits(t, s["sat"], _SAT_OFFSETS) for t in targets)
        return int(jup and sat)
    return act


def _sade_sati(s: dict, item: dict) -> int:
    return int((s["sat"] - s["moon_sign"]) % 12 in (11, 0, 1))


def _dasha_lord_target(s: dict, item: dict) -> int:
    from ..eval.swe_utils import SIGN_LORD_BY_IDX

    if s["dasha"] is None:
        return 0
    house = DOMAIN_PRIMARY_BHAVA[item["target_domain_id"]]
    sign = (s["lagna"] + house - 1) % 12
    lords = set(s["dasha"])
    return int(SIGN_LORD_BY_IDX[sign] in lords
               or any(s["natal_sign"][g] == sign for g in lords))


# --------------------------------------------------------------------------
# Tradition modules (Jaimini / Varshaphal / KP / Western / Hellenistic / BaZi) as sources
# --------------------------------------------------------------------------
_MODULES = {
    "jaimini": ("features_jaimini", "JaiminiFeatures"),
    "varshaphal": ("features_varshaphal", "VarshaphalFeatures"),
    "kp": ("features_kp", "KPFeatures"),
    "western_modern": ("features_western", "WesternFeatures"),
    "hellenistic": ("features_hellenistic", "HellenisticFeatures"),
    "bazi": ("features_bazi", "BaZiFeatures"),
}


class ModuleRuleSource:
    """``snapshot`` = ``XFeatures.rule_activations`` (one call per (subject, date))."""

    def __init__(self, tradition: str, cache_path: str | None = None) -> None:
        mod_name, cls_name = _MODULES[tradition]
        mod = importlib.import_module(f"{__package__}.{mod_name}")
        self._f = getattr(mod, cls_name)(tradition_cache_path(cache_path, tradition))
        self.rule_names = tuple(mod.RULE_NAMES)

    def snapshot(self, subject: BirthRef, eval_date: str) -> dict[str, int]:
        return self._f.rule_activations(subject, eval_date)

    def close(self) -> None:
        self._f.close()


def default_rules() -> list[Rule]:
    rules: list[Rule] = [
        Rule("pa_double_transit_7h7l_marriage", "parashari",
             "K.N. Rao double transit: Jupiter AND Saturn occupy/aspect 7H or the 7L sign "
             "(marriage)", _event("marriage"), _double_transit(7)),
        Rule("pa_double_transit_10h10l_career", "parashari",
             "K.N. Rao double transit on 10H/10L (career_milestone)",
             _event("career_milestone"), _double_transit(10)),
        Rule("pa_sade_sati_health", "parashari",
             "Transit Saturn in 12th/1st/2nd from natal Moon (health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _sade_sati),
        Rule("pa_sade_sati_legal", "parashari",
             "Transit Saturn in 12th/1st/2nd from natal Moon (legal_crisis_6h_12h)",
             _domain("legal_crisis_6h_12h"), _sade_sati),
        Rule("pa_dasha_lord_target_pooled", "parashari",
             "Vimshottari MD or AD lord rules/occupies the domain's primary house (all domains)",
             lambda it: True, _dasha_lord_target),
    ]
    rules += [
        Rule(f"pa_dasha_lord_target_{d}", "parashari",
             f"Vimshottari MD or AD lord rules/occupies the primary house ({d})",
             _domain(d), _dasha_lord_target)
        for d in DOMAINS
    ]
    rules += [
        Rule("jr_marriage_ul_dk", "jaimini",
             "Chara MD/AD on or aspecting UL or DK (marriage)", _event("marriage"),
             _key("jr_marriage_ul_dk")),
        Rule("jr_career_a10_amk", "jaimini",
             "Chara MD/AD on or aspecting A10 or AmK (career_10h)", _domain("career_10h"),
             _key("jr_career_a10_amk")),
        Rule("jr_health_gk_8h", "jaimini",
             "Chara MD/AD on or aspecting GK or 8H (health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("jr_health_gk_8h")),
        Rule("vr_muntha_dusthana_health", "varshaphal",
             "Muntha in 6/8/12 of the Varsha chart (health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("vr_muntha_dusthana")),
        Rule("vr_muntha_dusthana_legal", "varshaphal",
             "Muntha in 6/8/12 of the Varsha chart (legal_crisis_6h_12h)",
             _domain("legal_crisis_6h_12h"), _key("vr_muntha_dusthana")),
        Rule("vr_ithasala_lagna_7l", "varshaphal",
             "Friendly Ithasala Varsha Lagna lord - 7th lord (marriage)", _event("marriage"),
             _key("vr_ithasala_lagna_7l")),
        Rule("vr_ithasala_lagna_10l", "varshaphal",
             "Friendly Ithasala Varsha Lagna lord - 10th lord (career_milestone)",
             _event("career_milestone"), _key("vr_ithasala_lagna_10l")),
        Rule("vr_vivaha_saham", "varshaphal", "Vivaha Saham activation (marriage)",
             _event("marriage"), _key("vr_vivaha_saham")),
        Rule("vr_karma_saham", "varshaphal", "Karma Saham activation (career_milestone)",
             _event("career_milestone"), _key("vr_karma_saham")),
        Rule("kpr_md_ad_2_7_11", "kp", "KP MD and AD both signify {2,7,11} (marriage)",
             _event("marriage"), _key("kpr_md_ad_2_7_11")),
        Rule("kpr_md_ad_2_6_10_11", "kp",
             "KP MD and AD both signify {2,6,10,11} (career_milestone)",
             _event("career_milestone"), _key("kpr_md_ad_2_6_10_11")),
        Rule("kpr_md_ad_6_8_12", "kp",
             "KP MD and AD both signify {6,8,12} (health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("kpr_md_ad_6_8_12")),
    ]
    rules += [
        Rule("wm_saturn_hard_target_health", "western_modern",
             "Transiting Saturn hard aspect (<=3 deg) to natal Sun/Moon/Asc "
             "(health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("wm_saturn_hard_target_health")),
        Rule("wm_outer_hard_7h_marriage", "western_modern",
             "Transiting Uranus/Neptune/Pluto/Saturn hard aspect (<=3 deg) to natal Venus/Desc "
             "(marriage / divorce_separation)",
             _event("marriage", "divorce_separation"), _key("wm_outer_hard_7h_marriage")),
        Rule("wm_jupiter_soft_career", "western_modern",
             "Transiting Jupiter conj/trine/sextile (<=3 deg) natal MC/Sun (career_milestone)",
             _event("career_milestone"), _key("wm_jupiter_soft_career")),
        Rule("wm_prog_sun_moon_hit_pooled", "western_modern",
             "Secondary progressed Sun or Moon within 1.5 deg of the domain target (all domains)",
             lambda it: True, _domain_key("wm_prog_sun_moon_hit")),
        Rule("wm_sa_hard_target_pooled", "western_modern",
             "Solar Arc hard aspect (<=1.5 deg) to natal domain targets (all domains)",
             lambda it: True, _domain_key("wm_sa_hard_target")),
        Rule("wm_sr_angle_on_natal_pooled", "western_modern",
             "Tropical Solar Return Asc/MC within 5 deg of natal Asc/MC (all domains)",
             lambda it: True, _key("wm_sr_angle_on_natal")),
        Rule("hl_prof_target_house_pooled", "hellenistic",
             "Profected house equals the domain's primary house (all domains)",
             lambda it: True, _domain_key("hl_prof_target_house")),
        Rule("hl_zrs_peak_career", "hellenistic",
             "ZR from Spirit L1 & L2 both in Peak Periods (angular from Spirit) (career_10h)",
             _domain("career_10h"), _key("hl_zrs_peak_career")),
        Rule("hl_zrf_peak_health", "hellenistic",
             "ZR from Fortune L2 in Peak Period with out-of-sect malefic in L2 sign "
             "(health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("hl_zrf_peak_health")),
        Rule("hl_zrf_lb_pooled", "hellenistic",
             "Loosing of the Bond active in ZR from Fortune or Spirit (all domains)",
             lambda it: True, _key("hl_zrf_lb")),
    ]
    rules += [
        Rule("bzr_spouse_palace_trigger_marriage", "bazi",
             "Liu Nian branch combines or clashes the Day Branch / Spouse Palace (marriage)",
             _event("marriage"), _key("bzr_spouse_palace_trigger")),
        Rule("bzr_spouse_star_marriage", "bazi",
             "Liu Nian stem or branch main Qi is the gender-appropriate Spouse Star: Wealth for "
             "men, Officer / 7-Killings for women (marriage)",
             _event("marriage"), _bazi_spouse_star),
        Rule("bzr_spouse_palace_clash_divorce", "bazi",
             "Liu Nian branch clashes the Day Branch / Spouse Palace (divorce_separation)",
             _event("divorce_separation"), _key("bzr_spouse_palace_clash")),
        Rule("bzr_officer_star_career", "bazi",
             "Liu Nian stem or branch main Qi is Direct Officer / 7-Killings (career_milestone)",
             _event("career_milestone"), _key("bzr_officer_star")),
        Rule("bzr_day_clash_or_fanyin_health", "bazi",
             "Liu Nian clashes the Day Branch or is Fan Yin with the Day / Month Pillar "
             "(health_mortality_6h_8h)",
             _domain("health_mortality_6h_8h"), _key("bzr_day_clash_or_fanyin")),
        Rule("bzr_clash_or_punish_legal", "bazi",
             "Liu Nian branch clashes or punishes the Day / Month Branch (legal_crisis_6h_12h)",
             _domain("legal_crisis_6h_12h"), _key("bzr_clash_or_punish_day_month")),
    ]
    return rules


# --------------------------------------------------------------------------
# Activation computation
# --------------------------------------------------------------------------
@dataclass
class RuleData:
    item_ids: list[str]
    person_ids: list[str]
    act_real: np.ndarray       # (n_items, 5) 0/1 in W1..W5 order
    act_shuf: np.ndarray
    labels: np.ndarray         # true window index per item

    @staticmethod
    def d(act: np.ndarray, labels: np.ndarray) -> np.ndarray:
        n = len(labels)
        if n == 0:
            return np.zeros(0)
        true = act[np.arange(n), labels]
        return true - (act.sum(axis=1) - true) / (act.shape[1] - 1)


def compute_rule_data(items: list[dict], births: dict[str, BirthRef], rules: list[Rule],
                      sources: dict[str, object]) -> dict[str, RuleData]:
    """One ``snapshot`` call per (tradition, subject, date), shared by that tradition's rules."""
    keys = WINDOW_KEYS["task_b"]
    by_trad: dict[str, list[Rule]] = {}
    for r in rules:
        if r.tradition in sources:
            by_trad.setdefault(r.tradition, []).append(r)
    rows: dict[str, dict[str, list]] = {
        r.name: {"ids": [], "pids": [], "real": [], "shuf": [], "lab": []}
        for rs in by_trad.values() for r in rs
    }
    for item in items:
        label = item_label(item)
        for trad, rs in by_trad.items():
            app = [r for r in rs if r.item_filter(item)]
            if not app:
                continue
            acts = {r.name: {"real": [], "shuffled": []} for r in app}
            for mode in ("real", "shuffled"):
                for k in keys:
                    subject, date = window_subject(item, k, mode, births)
                    snap = sources[trad].snapshot(subject, date)
                    for r in app:
                        acts[r.name][mode].append(int(r.activation(snap, item)))
            for r in app:
                d = rows[r.name]
                d["ids"].append(item["item_id"])
                d["pids"].append(item["person_id"])
                d["real"].append(acts[r.name]["real"])
                d["shuf"].append(acts[r.name]["shuffled"])
                d["lab"].append(label)
    return {
        n: RuleData(d["ids"], d["pids"], np.asarray(d["real"], dtype=float).reshape(-1, 5),
                    np.asarray(d["shuf"], dtype=float).reshape(-1, 5),
                    np.asarray(d["lab"], dtype=np.int64))
        for n, d in rows.items()
    }


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values (monotone, capped at 1), input order preserved."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    raw = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(raw[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(adj, 1.0)
    return q.tolist()


def paired_cluster_bootstrap(diff: np.ndarray, person_ids: list[str], *,
                             n_resamples: int = 10_000, seed: int = 42) -> dict:
    """Person-level bootstrap of mean(diff): percentile 95% CI and two-sided p-value."""
    uniq, inv = np.unique(np.asarray(person_ids, dtype=object).astype(str), return_inverse=True)
    n_people = len(uniq)
    sums = np.bincount(inv, weights=diff, minlength=n_people)
    cnts = np.bincount(inv, minlength=n_people).astype(float)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples)
    chunk = max(1, min(n_resamples, 4_000_000 // max(n_people, 1)))
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        idx = rng.integers(0, n_people, size=(m, n_people))
        deltas[done:done + m] = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        done += m
    le = (int((deltas <= 0).sum()) + 1) / (n_resamples + 1)
    ge = (int((deltas >= 0).sum()) + 1) / (n_resamples + 1)
    return {
        "diff": float(diff.mean()), "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)), "p_value": min(1.0, 2.0 * min(le, ge)),
        "n_people": int(n_people), "n_resamples": int(n_resamples),
    }


def summarize_rule(rule: Rule, data: RuleData | None, n_resamples: int, seed: int = 42) -> dict:
    out = {"name": rule.name, "tradition": rule.tradition, "description": rule.description}
    n = 0 if data is None else len(data.item_ids)
    out["n_items"] = n
    if n == 0:
        out.update(skipped="no applicable items", p_value=None, q_value=None, significant=False)
        return out
    dr = RuleData.d(data.act_real, data.labels)
    ds = RuleData.d(data.act_shuf, data.labels)
    rows = np.arange(n)
    true_real = data.act_real[rows, data.labels]
    boot = paired_cluster_bootstrap(dr - ds, data.person_ids, n_resamples=n_resamples, seed=seed)
    out.update({
        "base_rate": float(data.act_real.mean()),
        "true_window_rate": float(true_real.mean()),
        "decoy_rate": float((data.act_real.sum(axis=1) - true_real).sum() / (4 * n)),
        "shuffled_base_rate": float(data.act_shuf.mean()),
        "real_mean_d": float(dr.mean()), "shuffled_mean_d": float(ds.mean()),
        "paired_diff": boot["diff"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
        "p_value": boot["p_value"], "n_people": boot["n_people"], "q_value": None,
        "significant": False,
    })
    return out


def run_univariate(items: list[dict], births: dict[str, BirthRef], rules: list[Rule],
                   sources: dict[str, object], *, n_resamples: int = 10_000,
                   outdir: str | Path | None = None, meta: dict | None = None) -> dict:
    t0 = time.perf_counter()
    data = compute_rule_data(items, births, rules, sources)
    results = [summarize_rule(r, data.get(r.name), n_resamples) for r in rules
               if r.tradition in sources]
    skipped_trads = sorted({r.tradition for r in rules if r.tradition not in sources})
    tested = [r for r in results if r.get("p_value") is not None]
    for r, q in zip(tested, benjamini_hochberg([r["p_value"] for r in tested])):
        r["q_value"] = q
        r["significant"] = bool(q < FDR_Q)
    report = {
        "meta": {**(meta or {}), "n_items": len(items), "n_rules_tested": len(tested),
                 "fdr_q": FDR_Q, "n_resamples": n_resamples,
                 "skipped_traditions": skipped_trads,
                 "seconds": round(time.perf_counter() - t0, 3)},
        "rules": results,
    }
    report = to_jsonable(report)
    if outdir is not None:
        p = Path(outdir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "univariate_rules.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def format_table(report: dict) -> str:
    rows = [("rule", "n", "base", "real_d", "shuf_d", "diff", "ci95", "p", "q", "FDR")]

    def f(v, fmt="{:+.4f}"):
        return "-" if v is None else fmt.format(v)

    for r in report["rules"]:
        if r.get("skipped"):
            rows.append((r["name"], "0", "-", "-", "-", "-", "-", "-", "-", "skipped"))
            continue
        rows.append((r["name"], str(r["n_items"]), f(r["base_rate"], "{:.3f}"),
                     f(r["real_mean_d"]), f(r["shuffled_mean_d"]), f(r["paired_diff"]),
                     f"[{r['ci_low']:+.4f},{r['ci_high']:+.4f}]", f(r["p_value"], "{:.4f}"),
                     f(r["q_value"], "{:.4f}"), "YES" if r["significant"] else "no"))
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)) for r in rows)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Univariate classical-rule suite (Task B, FDR)")
    ap.add_argument("--timelines", required=True)
    ap.add_argument("--tasks-dir", default="data/eval/tasks")
    ap.add_argument("--splits-file", default="data/eval/splits.jsonl",
                    help="kept for CLI symmetry with the probe runner (not needed to run)")
    ap.add_argument("--splits", nargs="+", default=list(_SPLITS_DEFAULT),
                    choices=("train", "dev", "test"))
    ap.add_argument("--outdir", default="data/probe")
    ap.add_argument("--tradition-cache", default="data/eval/cache_traditions.sqlite")
    ap.add_argument("--n-resamples", type=int, default=10_000)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--eval-test", action="store_true",
                    help="required to read the sealed test split")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    splits = [s for s in args.splits if s != "test" or args.eval_test]
    if args.eval_test and "test" not in splits:
        splits.append("test")
    if "test" in args.splits and not args.eval_test:
        print("note: test split requested but sealed (pass --eval-test); ignoring it",
              file=sys.stderr)
    items: list[dict] = []
    for split in splits:
        path = Path(args.tasks_dir) / split / "task_b.jsonl"
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if args.max_items is not None:
            rows = sorted(rows, key=lambda r: r["item_id"])[: args.max_items]
        items += rows
    needed = {i["person_id"] for i in items} | {i["shuffled_partner_id"] for i in items}
    births: dict[str, BirthRef] = {}
    with Path(args.timelines).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid, birth = rec.get("person_id"), rec.get("birth") or {}
            if pid in needed and birth.get("utc_iso"):
                births[pid] = BirthRef(pid, birth["utc_iso"], float(birth["lat"]),
                                       float(birth["lon"]))
    missing = needed - set(births)
    if missing:
        raise SystemExit(f"{len(missing)} people missing from timelines, e.g. {sorted(missing)[:3]}")

    sources: dict[str, object] = {"parashari": ParashariSwissEphSource()}
    for trad in _MODULES:
        try:
            sources[trad] = ModuleRuleSource(trad, args.tradition_cache)
        except (ModuleNotFoundError, ImportError) as exc:
            print(f"warning: tradition {trad!r} unavailable, its rules are skipped ({exc})",
                  file=sys.stderr)
    try:
        report = run_univariate(
            items, births, default_rules(), sources, n_resamples=args.n_resamples,
            outdir=args.outdir,
            meta={"splits": splits, "timelines": args.timelines, "tasks_dir": args.tasks_dir,
                  "max_items": args.max_items, "eval_test": args.eval_test})
    finally:
        for s in sources.values():
            s.close()
    print(format_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
