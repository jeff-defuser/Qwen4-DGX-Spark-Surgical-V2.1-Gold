"""Statistical confidence intervals, blinded agent-as-judge protocol, and Golden Config selection.

Implements SPEC.md §4.4, §4.5, §5.2, and §5.3:
- wilson_ci: Exact Wilson score 95% CI for binary proportions
- mcnemar_exact_p: Exact two-sided McNemar binomial p-value
- bootstrap_ci: Deterministic percentile bootstrap 95% CI (B=10000, seed=42)
- stratified_paired_bootstrap_ci: Stratified paired bootstrap 95% CI across subsuites
- build_blinded_judge_packets / unblind_judge_verdicts: Hash-blinded pairwise judge protocol
- evaluate_ablation_triggers / select_golden_config: R3 decision logic
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np


RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "accuracy_faithfulness",
    "naturalness_idiom",
    "tone_register",
    "format_completeness",
)

CRITICAL_DEFECT_FLAGS: frozenset[str] = frozenset(
    {
        "factual_error",
        "unwanted_script_mix",
        "repetition_loop",
        "unjustified_refusal",
    }
)


def wilson_ci(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float, float]:
    """Compute (p_hat, ci_low, ci_high) using the Wilson score interval."""
    if n <= 0:
        return (0.0, 0.0, 0.0)
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} must be in [0, n={n}]")

    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return (p_hat, lo, hi)


def mcnemar_exact_p(n10: int, n01: int) -> float:
    """Compute exact two-sided McNemar binomial p-value on discordant pairs."""
    if n10 < 0 or n01 < 0:
        raise ValueError(f"Discordant counts must be non-negative: n10={n10}, n01={n01}")
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)

    if m <= 1020:
        tail = sum(math.ldexp(math.comb(m, i), -m) for i in range(k + 1))
    else:
        log2_m = m * math.log(2.0)
        lg_m1 = math.lgamma(m + 1)
        tail = sum(
            math.exp(lg_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) - log2_m)
            for i in range(k + 1)
        )
    return min(1.0, 2.0 * tail)


def _resolve_stat_name(stat_fn: Callable[[Sequence[float]], float] | str) -> str | None:
    if isinstance(stat_fn, str):
        return stat_fn.strip().lower()
    return None


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[Sequence[float]], float] | str = "mean",
    *,
    B: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap CI returning (estimate, ci_low, ci_high)."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if B <= 0:
        raise ValueError(f"B must be positive, got {B}")

    stat_name = _resolve_stat_name(stat_fn)
    rng = np.random.default_rng(seed)

    if stat_name == "mean":
        est = float(np.mean(arr))
        if n == 1:
            return (est, est, est)
        # Vectorized chunked bootstrap to keep memory bounded even for large n
        chunk = min(B, max(500, 2_000_000 // max(n, 1)))
        boots: list[np.ndarray] = []
        done = 0
        while done < B:
            cur = min(chunk, B - done)
            idx = rng.integers(0, n, size=(cur, n))
            boots.append(np.mean(arr[idx], axis=1))
            done += cur
        boot_dist = np.concatenate(boots)
    elif stat_name in ("p50", "median"):
        est = float(np.percentile(arr, 50))
        if n == 1:
            return (est, est, est)
        idx = rng.integers(0, n, size=(B, n))
        boot_dist = np.percentile(arr[idx], 50, axis=1)
    elif stat_name == "p95":
        est = float(np.percentile(arr, 95))
        if n == 1:
            return (est, est, est)
        idx = rng.integers(0, n, size=(B, n))
        boot_dist = np.percentile(arr[idx], 95, axis=1)
    elif callable(stat_fn):
        est = float(stat_fn(arr.tolist()))
        if n == 1:
            return (est, est, est)
        boot_vals = np.empty(B, dtype=np.float64)
        for b in range(B):
            idx = rng.integers(0, n, size=n)
            boot_vals[b] = float(stat_fn(arr[idx].tolist()))
        boot_dist = boot_vals
    else:
        raise ValueError(f"Unknown stat_fn={stat_fn!r}")

    lo, hi = np.percentile(boot_dist, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return (est, float(lo), float(hi))


def stratified_paired_bootstrap_ci(
    ref_values: Sequence[float],
    cand_values: Sequence[float],
    strata: Sequence[str],
    *,
    B: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Stratified paired bootstrap 95% CI on mean(cand - ref)."""
    if not (len(ref_values) == len(cand_values) == len(strata)):
        raise ValueError(
            f"Length mismatch: ref={len(ref_values)}, cand={len(cand_values)}, strata={len(strata)}"
        )
    n_total = len(ref_values)
    if n_total == 0:
        return (0.0, 0.0, 0.0)
    if B <= 0:
        raise ValueError(f"B must be positive, got {B}")

    diffs = np.asarray(list(cand_values), dtype=np.float64) - np.asarray(list(ref_values), dtype=np.float64)
    obs = float(np.mean(diffs))
    if n_total == 1:
        return (obs, obs, obs)

    strata_groups: dict[str, list[int]] = {}
    for idx, s in enumerate(strata):
        strata_groups.setdefault(str(s), []).append(idx)

    rng = np.random.default_rng(seed)
    boot_sum = np.zeros(B, dtype=np.float64)
    for key in sorted(strata_groups):
        g_idx = np.asarray(strata_groups[key], dtype=np.int64)
        g_diffs = diffs[g_idx]
        n_s = len(g_diffs)
        sample_idx = rng.integers(0, n_s, size=(B, n_s))
        boot_sum += np.sum(g_diffs[sample_idx], axis=1)

    boot_means = boot_sum / float(n_total)
    lo, hi = np.percentile(boot_means, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    return (obs, float(lo), float(hi))


# ---------------------------------------------------------------------------
# Independent Agent-as-Judge Blinding & Unblinding (§4.5)
# ---------------------------------------------------------------------------

def _extract_records_map(run_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = run_doc.get("records")
    if raw is None:
        raw = run_doc.get("requests")
    if raw is None:
        raw = run_doc.get("cases")
    if not isinstance(raw, list):
        raise ValueError("Run document must contain a 'records' (or 'requests'/'cases') list")
    out: dict[str, dict[str, Any]] = {}
    for rec in raw:
        cid = rec.get("case_id") or rec.get("id")
        if cid:
            out[str(cid)] = rec
    return out


def _record_requires_judge(rec: dict[str, Any], case_obj: Any = None) -> bool:
    if case_obj is not None and getattr(case_obj, "requires_judge", None) is not None:
        return bool(case_obj.requires_judge)
    if "requires_judge" in rec:
        return bool(rec["requires_judge"])
    grade = rec.get("grade")
    if isinstance(grade, dict) and "requires_judge" in grade:
        return bool(grade["requires_judge"])
    return False


def _extract_response_text(rec: dict[str, Any]) -> str:
    for key in ("content", "output_text", "output", "response", "output_preview"):
        val = rec.get(key)
        if isinstance(val, str) and val != "":
            return val
    return str(rec.get("content") or rec.get("output_preview") or "")


def _extract_programmatic_status(rec: dict[str, Any]) -> dict[str, Any]:
    grade = rec.get("grade") if isinstance(rec.get("grade"), dict) else rec
    return {
        "ok": bool(rec.get("ok", True)),
        "glitch_free": bool(grade.get("glitch_free", True)),
        "glitch_flags": list(grade.get("glitch_flags") or []),
        "programmatic_passed": bool(grade.get("programmatic_passed", True)),
    }


def _strip_prompt_for_judge(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        cleaned.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
    return cleaned


def build_blinded_judge_packets(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    *,
    seed: int = 42,
    batch_size: int = 25,
    cases_by_id: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create blinded pairwise judge packets and separate key map for requires_judge=True cases."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    meta_a = run_a.get("metadata") if isinstance(run_a.get("metadata"), dict) else {}
    meta_b = run_b.get("metadata") if isinstance(run_b.get("metadata"), dict) else {}
    label_a = str(run_a.get("engine_id") or meta_a.get("engine_id") or run_a.get("label") or meta_a.get("label") or "engine_a")
    label_b = str(run_b.get("engine_id") or meta_b.get("engine_id") or run_b.get("label") or meta_b.get("label") or "engine_b")
    if label_a == label_b:
        label_a = f"{label_a}_a"
        label_b = f"{label_b}_b"

    map_a = _extract_records_map(run_a)
    map_b = _extract_records_map(run_b)
    common_ids = sorted(set(map_a) & set(map_b))

    judge_ids = [
        cid
        for cid in common_ids
        if _record_requires_judge(map_a[cid], (cases_by_id or {}).get(cid))
        or _record_requires_judge(map_b[cid], (cases_by_id or {}).get(cid))
    ]

    packets: list[dict[str, Any]] = []
    key_cases: dict[str, dict[str, str]] = {}

    for cid in judge_ids:
        rec_a = map_a[cid]
        rec_b = map_b[cid]
        case_obj = (cases_by_id or {}).get(cid)

        digest = hashlib.sha256(f"{seed}:{cid}".encode("utf-8")).digest()
        a_is_first = (digest[0] % 2) == 0

        if a_is_first:
            first_rec, second_rec = rec_a, rec_b
            key_cases[cid] = {"Candidate_A": label_a, "Candidate_B": label_b}
        else:
            first_rec, second_rec = rec_b, rec_a
            key_cases[cid] = {"Candidate_A": label_b, "Candidate_B": label_a}

        prompt_msgs = (
            _strip_prompt_for_judge(getattr(case_obj, "messages", None))
            if case_obj is not None
            else _strip_prompt_for_judge(rec_a.get("messages"))
        )
        grader_spec = getattr(case_obj, "grader_spec", None) or rec_a.get("grader_spec") or {}
        expected_lang = getattr(case_obj, "expected_lang", None) or rec_a.get("expected_lang")
        allowlisted_terms = list(
            getattr(case_obj, "allowlisted_terms", None) or rec_a.get("allowlisted_terms") or ()
        )

        packets.append(
            {
                "case_id": cid,
                "suite": getattr(case_obj, "suite", None) or rec_a.get("suite"),
                "subsuite": getattr(case_obj, "subsuite", None) or rec_a.get("subsuite"),
                "expected_lang": expected_lang,
                "allowlisted_terms": allowlisted_terms,
                "prompt_messages": prompt_msgs,
                "grading_criteria": grader_spec.get("rubric_notes")
                or grader_spec.get("criteria")
                or "Evaluate accuracy/faithfulness, naturalness/idiom, tone/register, and format/completeness on the 0-5 rubric.",
                "required_anchors": list(grader_spec.get("required_anchors") or []),
                "Candidate_A": {
                    "text": _extract_response_text(first_rec),
                    "programmatic": _extract_programmatic_status(first_rec),
                },
                "Candidate_B": {
                    "text": _extract_response_text(second_rec),
                    "programmatic": _extract_programmatic_status(second_rec),
                },
            }
        )

    batches = [packets[i : i + batch_size] for i in range(0, len(packets), batch_size)]

    packets_doc = {
        "metadata": {
            "seed": seed,
            "total_pairs": len(packets),
            "batch_size": batch_size,
            "num_batches": len(batches),
            "rubric_dimensions": list(RUBRIC_DIMENSIONS),
            "critical_defect_flags": sorted(CRITICAL_DEFECT_FLAGS),
            "pass_rule": "mean(4 dims) >= 4.0 and min(4 dims) >= 3 and glitch_free and no critical defect_flags",
        },
        "packets": packets,
        "batches": batches,
    }
    key_doc = {
        "engine_a": label_a,
        "engine_b": label_b,
        "seed": seed,
        "total_pairs": len(key_cases),
        "cases": key_cases,
    }
    return {"packets_doc": packets_doc, "key_doc": key_doc}


def write_blinded_judge_files(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    packets_path: Path | str,
    key_path: Path | str,
    *,
    seed: int = 42,
    batch_size: int = 25,
    cases_by_id: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and write separate blinded judge packets JSON and key map JSON."""
    bundle = build_blinded_judge_packets(
        run_a, run_b, seed=seed, batch_size=batch_size, cases_by_id=cases_by_id
    )
    p_path = Path(packets_path)
    k_path = Path(key_path)
    p_path.parent.mkdir(parents=True, exist_ok=True)
    k_path.parent.mkdir(parents=True, exist_ok=True)
    p_path.write_text(json.dumps(bundle["packets_doc"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    k_path.write_text(json.dumps(bundle["key_doc"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bundle


def _extract_candidate_scores(entry: dict[str, Any], label_upper: str) -> dict[str, Any]:
    cand = entry.get(label_upper)
    if cand is None:
        cand = entry.get(label_upper.lower())
    if not isinstance(cand, dict):
        raise ValueError(f"Verdict for {entry.get('case_id')!r} missing {label_upper} dict")

    dims: dict[str, int] = {}
    for dim in RUBRIC_DIMENSIONS:
        if dim not in cand:
            raise ValueError(f"Verdict for {entry.get('case_id')!r} ({label_upper}) missing dimension {dim!r}")
        val = cand[dim]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0 <= float(val) <= 5):
            raise ValueError(
                f"Verdict for {entry.get('case_id')!r} ({label_upper}.{dim})={val!r} must be in [0, 5]"
            )
        dims[dim] = int(val) if float(val).is_integer() else float(val)  # type: ignore[assignment]

    flags = [str(f) for f in (cand.get("defect_flags") or [])]
    return {
        "dims": dims,
        "defect_flags": flags,
        "glitch_free": cand.get("glitch_free"),
        "notes": str(cand.get("notes") or ""),
    }


def _evaluate_judge_candidate_pass(
    dims: dict[str, int | float],
    defect_flags: list[str],
    programmatic_glitch_free: bool,
) -> tuple[bool, float, int | float]:
    vals = [dims[d] for d in RUBRIC_DIMENSIONS]
    mean_score = sum(vals) / 4.0
    min_score = min(vals)
    has_critical = any(f in CRITICAL_DEFECT_FLAGS for f in defect_flags)
    passed = (
        mean_score >= 4.0
        and min_score >= 3
        and programmatic_glitch_free
        and (not has_critical)
    )
    return passed, mean_score, min_score


def unblind_judge_verdicts(
    verdicts: list[dict[str, Any]] | dict[str, Any],
    key_map: dict[str, Any],
    records_by_engine: dict[str, list[dict[str, Any]] | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unblind judge verdicts against key_map, enforce completeness, and compute 95% CIs."""
    verdict_list = verdicts["verdicts"] if isinstance(verdicts, dict) and "verdicts" in verdicts else verdicts
    if not isinstance(verdict_list, list):
        raise ValueError("verdicts must be a list of verdict dicts or {'verdicts': [...]}")

    key_cases = key_map.get("cases")
    if not isinstance(key_cases, dict):
        raise ValueError("key_map must contain a 'cases' mapping")

    if len(verdict_list) != len(key_cases):
        raise ValueError(
            f"Verdict count mismatch: got {len(verdict_list)} verdicts for {len(key_cases)} keyed cases"
        )

    verdict_by_id: dict[str, dict[str, Any]] = {}
    for v in verdict_list:
        cid = str(v.get("case_id") or "")
        if not cid:
            raise ValueError("Every verdict entry must include 'case_id'")
        if cid in verdict_by_id:
            raise ValueError(f"Duplicate verdict for case_id={cid!r}")
        verdict_by_id[cid] = v

    if set(verdict_by_id) != set(key_cases):
        missing = sorted(set(key_cases) - set(verdict_by_id))
        extra = sorted(set(verdict_by_id) - set(key_cases))
        raise ValueError(f"case_id set mismatch: missing={missing[:5]}, extra={extra[:5]}")

    # Index optional programmatic records by engine -> case_id -> glitch_free
    prog_glitch_lookup: dict[str, dict[str, bool]] = {}
    subsuite_lookup: dict[str, str] = {}
    if records_by_engine:
        for eng, recs in records_by_engine.items():
            rec_list = (
                recs.get("records") or recs.get("requests") or []
                if isinstance(recs, dict)
                else recs
            )
            eng_map: dict[str, bool] = {}
            for r in rec_list:
                cid = str(r.get("case_id") or r.get("id") or "")
                if not cid:
                    continue
                grade = r.get("grade") if isinstance(r.get("grade"), dict) else r
                gf = bool(r.get("ok", True)) and bool(grade.get("glitch_free", True))
                eng_map[cid] = gf
                if r.get("subsuite"):
                    subsuite_lookup[cid] = str(r["subsuite"])
            prog_glitch_lookup[eng] = eng_map

    engine_a = str(key_map.get("engine_a") or "")
    engine_b = str(key_map.get("engine_b") or "")
    if not engine_a or not engine_b:
        all_engs = sorted({e for m in key_cases.values() for e in m.values()})
        if len(all_engs) != 2:
            raise ValueError(f"Expected 2 engines in key_map, got {all_engs}")
        engine_a, engine_b = all_engs

    per_case_unblinded: list[dict[str, Any]] = []
    engine_scores: dict[str, list[float]] = {engine_a: [], engine_b: []}
    engine_passes: dict[str, list[int]] = {engine_a: [], engine_b: []}
    engine_dim_scores: dict[str, dict[str, list[float]]] = {
        engine_a: {d: [] for d in RUBRIC_DIMENSIONS},
        engine_b: {d: [] for d in RUBRIC_DIMENSIONS},
    }
    engine_defect_counts: dict[str, dict[str, int]] = {engine_a: {}, engine_b: {}}
    strata: list[str] = []

    wins_a = 0
    wins_b = 0
    ties = 0
    n10 = 0  # A passed, B failed
    n01 = 0  # A failed, B passed

    for cid in sorted(key_cases):
        mapping = key_cases[cid]
        v = verdict_by_id[cid]
        parsed_a = _extract_candidate_scores(v, "Candidate_A")
        parsed_b = _extract_candidate_scores(v, "Candidate_B")

        eng_first = mapping["Candidate_A"]
        eng_second = mapping["Candidate_B"]
        by_engine_raw = {eng_first: parsed_a, eng_second: parsed_b}

        case_eval: dict[str, Any] = {}
        for eng in (engine_a, engine_b):
            raw = by_engine_raw[eng]
            gf = prog_glitch_lookup.get(eng, {}).get(cid)
            if gf is None:
                gf = True if raw["glitch_free"] is None else bool(raw["glitch_free"])
            passed, mean_s, min_s = _evaluate_judge_candidate_pass(raw["dims"], raw["defect_flags"], gf)
            engine_scores[eng].append(mean_s)
            engine_passes[eng].append(1 if passed else 0)
            for d in RUBRIC_DIMENSIONS:
                engine_dim_scores[eng][d].append(float(raw["dims"][d]))
            for flag in raw["defect_flags"]:
                engine_defect_counts[eng][flag] = engine_defect_counts[eng].get(flag, 0) + 1
            case_eval[eng] = {
                "dimensions": raw["dims"],
                "mean_score": round(mean_s, 4),
                "min_score": min_s,
                "defect_flags": raw["defect_flags"],
                "programmatic_glitch_free": gf,
                "passed": passed,
                "notes": raw["notes"],
            }

        # Determine pairwise winner
        explicit_winner = v.get("winner")
        if explicit_winner in ("Candidate_A", "Candidate_B"):
            winner_eng = mapping[explicit_winner]
        elif explicit_winner == "tie":
            winner_eng = "tie"
        else:
            ma = case_eval[engine_a]["mean_score"]
            mb = case_eval[engine_b]["mean_score"]
            if ma > mb:
                winner_eng = engine_a
            elif mb > ma:
                winner_eng = engine_b
            else:
                winner_eng = "tie"

        if winner_eng == engine_a:
            wins_a += 1
        elif winner_eng == engine_b:
            wins_b += 1
        else:
            ties += 1

        pa = case_eval[engine_a]["passed"]
        pb = case_eval[engine_b]["passed"]
        if pa and not pb:
            n10 += 1
        elif pb and not pa:
            n01 += 1

        strata.append(str(v.get("subsuite") or subsuite_lookup.get(cid) or "default"))
        per_case_unblinded.append(
            {
                "case_id": cid,
                "winner": winner_eng,
                "engines": case_eval,
            }
        )

    engines_summary: dict[str, Any] = {}
    for eng in (engine_a, engine_b):
        n_cases = len(engine_passes[eng])
        n_pass = sum(engine_passes[eng])
        p_hat, p_lo, p_hi = wilson_ci(n_pass, n_cases)
        m_hat, m_lo, m_hi = bootstrap_ci(engine_scores[eng], "mean", B=10000, seed=42)
        dim_means: dict[str, float] = {}
        dim_cis: dict[str, list[float]] = {}
        for d in RUBRIC_DIMENSIONS:
            dm, dlo, dhi = bootstrap_ci(engine_dim_scores[eng][d], "mean", B=10000, seed=42)
            dim_means[d] = round(dm, 4)
            dim_cis[d] = [round(dlo, 4), round(dhi, 4)]
        engines_summary[eng] = {
            "n": n_cases,
            "passed": n_pass,
            "pass_rate": round(p_hat, 4),
            "pass_ci_95": [round(p_lo, 4), round(p_hi, 4)],
            "overall_mean": round(m_hat, 4),
            "overall_mean_ci_95": [round(m_lo, 4), round(m_hi, 4)],
            "dimension_means": dim_means,
            "dimension_cis_95": dim_cis,
            "defect_flag_counts": engine_defect_counts[eng],
        }

    pass_diff, pass_diff_lo, pass_diff_hi = stratified_paired_bootstrap_ci(
        engine_passes[engine_a], engine_passes[engine_b], strata, B=10000, seed=42
    )
    score_diff, score_diff_lo, score_diff_hi = stratified_paired_bootstrap_ci(
        engine_scores[engine_a], engine_scores[engine_b], strata, B=10000, seed=42
    )
    n_pairs = len(per_case_unblinded)

    return {
        "engines": engines_summary,
        "pairwise": {
            "engine_a": engine_a,
            "engine_b": engine_b,
            "n_pairs": n_pairs,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "win_rate_a": round(wins_a / n_pairs, 4) if n_pairs else 0.0,
            "win_rate_b": round(wins_b / n_pairs, 4) if n_pairs else 0.0,
            "tie_rate": round(ties / n_pairs, 4) if n_pairs else 0.0,
            "discordant_a_only": n10,
            "discordant_b_only": n01,
            "mcnemar_p": round(mcnemar_exact_p(n10, n01), 6),
            "pass_diff_b_minus_a": round(pass_diff, 4),
            "pass_diff_ci_95": [round(pass_diff_lo, 4), round(pass_diff_hi, 4)],
            "score_diff_b_minus_a": round(score_diff, 4),
            "score_diff_ci_95": [round(score_diff_lo, 4), round(score_diff_hi, 4)],
        },
        "per_case": per_case_unblinded,
    }


# ---------------------------------------------------------------------------
# R3 Ablation Triggers & Golden Config Selection (§5.2 - §5.3)
# ---------------------------------------------------------------------------

def _suite_pass_rate(summary: dict[str, Any], suite_key: str) -> float | None:
    suites = summary.get("suites") or {}
    entry = suites.get(suite_key)
    if not isinstance(entry, dict):
        return None
    val = entry.get("pass_rate")
    if val is None:
        val = entry.get("programmatic_pass_rate")
    return float(val) if val is not None else None


def evaluate_ablation_triggers(
    stock_summary: dict[str, Any],
    surgical_summary: dict[str, Any],
    kl_diff_summary: dict[str, Any] | None = None,
    knob_a_kl_summary: dict[str, Any] | None = None,
    *,
    drop_threshold: float = 0.01,
) -> dict[str, Any]:
    """Evaluate SPEC.md §5.1-5.2 ablation escalation triggers."""
    reasons: list[str] = []
    affected_suites: list[str] = []

    for suite_key in ("suite1", "suite2", "suite3", "suite4"):
        s_ref = _suite_pass_rate(stock_summary, suite_key)
        s_cand = _suite_pass_rate(surgical_summary, suite_key)
        if s_ref is not None and s_cand is not None:
            drop = s_ref - s_cand
            if drop > drop_threshold:
                affected_suites.append(suite_key)
                reasons.append(
                    f"{suite_key} accuracy drop {drop * 100:.2f} pp > {drop_threshold * 100:.1f} pp "
                    f"(stock={s_ref:.4f}, surgical={s_cand:.4f})"
                )

    if kl_diff_summary:
        s = kl_diff_summary.get("summary") if "summary" in kl_diff_summary else kl_diff_summary
        cats = s.get("category_counts") or {}
        if int(cats.get("factual_error", 0)) > 0:
            reasons.append(f"KL probe detected {cats['factual_error']} factual_error divergence(s)")
        if int(cats.get("formatting_error", 0)) > 0:
            reasons.append(f"KL probe detected {cats['formatting_error']} formatting_error divergence(s)")
        if int(cats.get("language_glitch", 0)) > 0:
            reasons.append(f"KL probe detected {cats['language_glitch']} language_glitch divergence(s)")

    glitch_count = int(surgical_summary.get("overall_glitch_count") or 0)
    if glitch_count == 0:
        for s_entry in (surgical_summary.get("suites") or {}).values():
            if isinstance(s_entry, dict):
                glitch_count += int(s_entry.get("glitch_count") or 0)
    if glitch_count > 0:
        reasons.append(f"Detected {glitch_count} automated text glitch(es) in surgical output")

    trigger_knob_c = False
    knob_c_reasons: list[str] = []
    if knob_a_kl_summary:
        ks = knob_a_kl_summary.get("summary") if "summary" in knob_a_kl_summary else knob_a_kl_summary
        kl_mean = ks.get("kl_mean")
        top1_t0 = ks.get("top1_agreement_t0")
        if kl_mean is not None and float(kl_mean) > 0.02:
            trigger_knob_c = True
            knob_c_reasons.append(f"knob_a kl_mean={float(kl_mean):.4f} > 0.02 nats")
        if top1_t0 is not None and float(top1_t0) < 0.95:
            trigger_knob_c = True
            knob_c_reasons.append(f"knob_a top1_agreement_t0={float(top1_t0):.4f} < 0.95")

    recommended_knobs = ["knob_a", "knob_b"]  # Mandatory per SPEC.md §5.1
    if reasons:
        recommended_knobs.append("knob_ab")
    if trigger_knob_c:
        recommended_knobs.append("knob_c")
        reasons.extend(knob_c_reasons)

    return {
        "remediation_triggered": bool(reasons),
        "trigger_knob_c": trigger_knob_c,
        "reasons": reasons,
        "affected_suites": affected_suites,
        "mandatory_knobs": ["knob_a", "knob_b"],
        "recommended_knobs": recommended_knobs,
    }


def select_golden_config(
    candidates: list[dict[str, Any]],
    stock_baseline: dict[str, Any] | None = None,
    *,
    max_quality_drop: float = 0.01,
    min_mem_avail_gib: float = 15.0,
    min_context_tokens: int = 262144,
) -> dict[str, Any]:
    """Select the Quality-First Golden Config per SPEC.md §5.3."""
    qualified: list[dict[str, Any]] = []
    disqualified: list[dict[str, Any]] = []

    stock_suites = (stock_baseline or {}).get("suite_rates") or {}
    if not stock_suites and stock_baseline and isinstance(stock_baseline.get("suites"), dict):
        stock_suites = {
            k: _suite_pass_rate(stock_baseline, k)
            for k in ("suite1", "suite2", "suite3", "suite4")
        }

    for cand in candidates:
        reasons: list[str] = []
        cid = str(cand.get("engine_id") or cand.get("id") or "unknown")

        cand_suites = cand.get("suite_rates") or {}
        if not cand_suites and isinstance(cand.get("suites"), dict):
            cand_suites = {
                k: _suite_pass_rate(cand, k)
                for k in ("suite1", "suite2", "suite3", "suite4")
            }

        for sk, ref_val in stock_suites.items():
            if ref_val is None:
                continue
            cand_val = cand_suites.get(sk)
            if cand_val is None:
                continue
            if float(ref_val) - float(cand_val) > max_quality_drop:
                reasons.append(
                    f"{sk} drop {(float(ref_val) - float(cand_val)) * 100:.2f} pp > {max_quality_drop * 100:.1f} pp"
                )

        if int(cand.get("kl_factual_errors", 0)) > 0:
            reasons.append(f"kl_factual_errors={cand['kl_factual_errors']} > 0")
        if int(cand.get("kl_formatting_errors", 0)) > 0:
            reasons.append(f"kl_formatting_errors={cand['kl_formatting_errors']} > 0")
        if int(cand.get("glitch_count", 0)) > 0:
            reasons.append(f"glitch_count={cand['glitch_count']} > 0")

        mem_avail = float(cand.get("mem_avail_min_gib", 0.0))
        if mem_avail < min_mem_avail_gib:
            reasons.append(f"mem_avail_min_gib={mem_avail:.2f} < {min_mem_avail_gib:.1f}")

        swap_growth = float(cand.get("swap_growth_mib", 0.0))
        if swap_growth > 0.0:
            reasons.append(f"swap_growth_mib={swap_growth:.2f} > 0.0")

        if cand.get("gpu_clock_cap_active") is False:
            reasons.append("gpu_clock_cap_active is False")

        max_ctx = int(cand.get("max_model_len", 0))
        kv_tokens = int(cand.get("gpu_kv_cache_tokens", 0))
        if max_ctx < min_context_tokens:
            reasons.append(f"max_model_len={max_ctx} < {min_context_tokens}")
        if kv_tokens < min_context_tokens:
            reasons.append(f"gpu_kv_cache_tokens={kv_tokens} < {min_context_tokens}")

        if reasons:
            disqualified.append({"engine_id": cid, "reasons": reasons, "candidate": cand})
        else:
            qualified.append(cand)

    if not qualified:
        return {
            "selected": None,
            "qualified_candidates": [],
            "disqualified": disqualified,
            "selection_rationale": "No candidate satisfied all §5.3 quality, memory, swap, and >=256K context constraints.",
        }

    def _rank_key(c: dict[str, Any]) -> tuple[Any, ...]:
        max_ctx = int(c.get("max_model_len", 0))
        kv_tokens = int(c.get("gpu_kv_cache_tokens", 0))
        mem_avail = float(c.get("mem_avail_min_gib", 0.0))
        tok_s = float(c.get("decode_tok_s", 0.0))
        ttft = float(c.get("ttft_ms", 1e9)) if c.get("ttft_ms") is not None else 1e9
        # Higher context tier (1M > 512K > 256K), higher MemAvailable, higher tok/s, lower TTFT
        return (
            1 if max_ctx >= 1_048_576 else 0,
            1 if max_ctx >= 524_288 else 0,
            max_ctx,
            kv_tokens,
            mem_avail,
            tok_s,
            -ttft,
        )

    ranked = sorted(qualified, key=_rank_key, reverse=True)
    winner = ranked[0]
    wid = winner.get("engine_id") or winner.get("id")
    rationale = (
        f"Selected {wid}: passes all quality parity (<=1.0 pp drop, 0 KL errors, 0 glitches) "
        f"and hardware constraints (MemAvailable={winner.get('mem_avail_min_gib')} GiB >= 15.0 GiB, "
        f"swap_growth={winner.get('swap_growth_mib', 0.0)} MiB, "
        f"max_model_len={winner.get('max_model_len')}, kv_tokens={winner.get('gpu_kv_cache_tokens')})."
    )
    return {
        "selected": winner,
        "qualified_candidates": ranked,
        "disqualified": disqualified,
        "selection_rationale": rationale,
    }
