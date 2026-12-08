"""Invariant I3: Z3 Bounded Model Checking of Async Lookahead `_needs_no_more_steps`.

Exact target: `Scheduler._needs_no_more_steps` in `vllm/v1/core/sched/scheduler.py`
(patch `0010-surgical-scheduler-async-lookahead.patch`) paired with `AsyncScheduler`.

Models:
  - Baseline (pre-0010) vs Patched (0010) `_needs_no_more_steps`
  - Arbitrary `(max_tokens, K, acceptance_sequence)` across bounded steps `t = 0..H-1`
  - Mid-draft overshoot (`num_output_tokens + num_output_placeholders > max_tokens`)
  - Early EOS termination (`eos_hit` at arbitrary position inside a step)
"""
from __future__ import annotations

import z3


def _build_bmc(
    *,
    horizon: int,
    use_0010_patch: bool,
    allow_eos: bool,
) -> tuple[z3.Solver, dict]:
    """Build Z3 BMC encoding of the async speculative request state machine."""
    s = z3.Solver()

    max_tokens = z3.Int("max_tokens")
    max_spec = z3.Int("K")
    s.add(max_tokens >= 1, max_tokens <= 32, max_spec >= 0, max_spec <= 8)

    # State at step t in 0..horizon:
    # We allow up to 2 steps in flight (FIFO queue slots q0, q1, with q0 = oldest)
    # p0, p1 = placeholder widths (0 if empty, >= 1 if occupied)
    out = [z3.Int(f"out_{t}") for t in range(horizon + 1)]
    ph = [z3.Int(f"ph_{t}") for t in range(horizon + 1)]
    q0 = [z3.Int(f"q0_{t}") for t in range(horizon + 1)]
    q1 = [z3.Int(f"q1_{t}") for t in range(horizon + 1)]
    fin = [z3.Bool(f"fin_{t}") for t in range(horizon + 1)]
    orphaned = [z3.Int(f"orphaned_{t}") for t in range(horizon + 1)]
    bubbles = [z3.Int(f"bubbles_{t}") for t in range(horizon + 1)]

    # Initial state (decode starts after prefill with 0 outputs, 0 placeholders)
    s.add(
        out[0] == 0,
        ph[0] == 0,
        q0[0] == 0,
        q1[0] == 0,
        z3.Not(fin[0]),
        orphaned[0] == 0,
        bubbles[0] == 0,
    )

    actions = []
    for t in range(horizon):
        # Action choices at tick t:
        #   do_sched: schedule a new step if not finished, not paused, and queue has room
        #   do_complete: complete oldest in-flight step q0[t] (if q0[t] > 0)
        # In async scheduling, a tick can either:
        #   0: schedule only (when q1 == 0)
        #   1: complete q0 only
        #   2: complete q0 AND schedule next (normal steady-state async tick)
        #   3: no-op/paused waiting on q0 (if _needs_no_more_steps)
        act = z3.Int(f"act_{t}")
        spec_cnt = z3.Int(f"spec_{t}")
        acc = z3.Int(f"acc_{t}")
        eos_hit = z3.Bool(f"eos_{t}")
        eos_pos = z3.Int(f"eos_pos_{t}")

        s.add(act >= 0, act <= 2)
        s.add(spec_cnt >= 0, spec_cnt <= max_spec)
        if not allow_eos:
            s.add(z3.Not(eos_hit))

        # Queue invariant helper: in_flight_count in {0, 1, 2}
        n_inflight = z3.If(q0[t] > 0, z3.If(q1[t] > 0, 2, 1), 0)

        if use_0010_patch:
            # 0010: ph > 0 and out + ph >= max_tokens
            paused = z3.And(ph[t] > 0, out[t] + ph[t] >= max_tokens)
        else:
            # pre-0010: ph > 0 and out + 1 + max(1, n_inflight) >= max_tokens
            min_if = z3.If(n_inflight >= 1, n_inflight, 1)
            paused = z3.And(ph[t] > 0, out[t] + 1 + min_if >= max_tokens)

        # If finished, stay finished; remaining in-flight steps become orphaned once drained
        # Here we count orphaned steps AT the moment `fin` transitions False -> True
        # or when a completion occurs on an already-finished request.
        # Specifically:
        # act == 0: schedule only (requires not fin[t], not paused, q1[t] == 0)
        # act == 1: complete q0 only (requires q0[t] > 0)
        # act == 2: schedule first, then complete q0? Wait: in vLLM engine loop,
        #   schedule() runs BEFORE step executes, and previous step output returns
        #   in update_from_output() BEFORE next schedule()!
        #   So realistic engine tick when step is in flight is:
        #     (a) schedule(t) while q0 is in flight -> now q0, q1 in flight
        #     (b) complete(q0) -> update_from_output -> q0 becomes q1, q1 becomes 0.
        #   And when paused at schedule(t): skip schedule, then complete(q0).
        #   We allow BOTH act == 0 (schedule without completing yet), act == 1 (complete q0 without scheduling),
        #   and act == 2 (if not paused and not fin, schedule then complete q0).

        # Preconditions on act:
        s.add(z3.Implies(fin[t], act == 1))
        s.add(z3.Implies(z3.And(z3.Not(fin[t]), paused), act == 1))
        s.add(z3.Implies(act == 0, z3.And(z3.Not(fin[t]), z3.Not(paused), q1[t] == 0)))
        s.add(z3.Implies(act == 1, q0[t] > 0))
        s.add(z3.Implies(act == 2, z3.And(z3.Not(fin[t]), z3.Not(paused), q0[t] > 0, q1[t] == 0)))

        # Step width added if scheduled: p_new = 1 + spec_cnt
        p_new = 1 + spec_cnt

        # Completion of q0 (when act in {1, 2}):
        # q0[t] == 1 + s0, so acc in 0..(q0[t] - 1)
        s.add(acc >= 0, z3.Implies(q0[t] > 0, acc <= q0[t] - 1))
        raw_gen = 1 + acc  # 1 bonus + acc accepted
        s.add(eos_pos >= 1, eos_pos <= raw_gen)
        gen_before_cap = z3.If(eos_hit, eos_pos, raw_gen)
        rem_cap = max_tokens - out[t]
        actual_add = z3.If(
            fin[t],
            z3.IntVal(0),
            z3.If(gen_before_cap <= rem_cap, gen_before_cap, rem_cap),
        )
        new_out_on_comp = out[t] + actual_add
        becomes_fin = z3.Or(fin[t], eos_hit, new_out_on_comp >= max_tokens)

        # Transitions
        # act == 0: schedule only
        s.add(
            z3.Implies(
                act == 0,
                z3.And(
                    out[t + 1] == out[t],
                    ph[t + 1] == ph[t] + p_new,
                    q0[t + 1] == z3.If(q0[t] == 0, p_new, q0[t]),
                    q1[t + 1] == z3.If(q0[t] == 0, z3.IntVal(0), p_new),
                    fin[t + 1] == fin[t],
                    orphaned[t + 1] == orphaned[t],
                    bubbles[t + 1] == bubbles[t],
                ),
            )
        )
        # act == 1: complete q0 only (if paused while not fin and q1 == 0, counts 1 sync bubble)
        is_bubble = z3.And(z3.Not(fin[t]), paused, q1[t] == 0)
        is_orph_comp = fin[t]
        s.add(
            z3.Implies(
                act == 1,
                z3.And(
                    out[t + 1] == new_out_on_comp,
                    ph[t + 1] == z3.If(fin[t], ph[t] - q0[t], ph[t] - q0[t]),
                    q0[t + 1] == q1[t],
                    q1[t + 1] == 0,
                    fin[t + 1] == becomes_fin,
                    orphaned[t + 1] == orphaned[t] + z3.If(is_orph_comp, 1, 0),
                    bubbles[t + 1] == bubbles[t] + z3.If(is_bubble, 1, 0),
                ),
            )
        )
        # act == 2: schedule new step (into q1) AND complete q0
        s.add(
            z3.Implies(
                act == 2,
                z3.And(
                    out[t + 1] == new_out_on_comp,
                    ph[t + 1] == ph[t] + p_new - q0[t],
                    q0[t + 1] == p_new,
                    q1[t + 1] == 0,
                    fin[t + 1] == becomes_fin,
                    orphaned[t + 1] == orphaned[t],
                    bubbles[t + 1] == bubbles[t],
                ),
            )
        )

        actions.append((act, spec_cnt, acc, eos_hit, eos_pos, paused))

    return s, {
        "max_tokens": max_tokens,
        "K": max_spec,
        "out": out,
        "ph": ph,
        "q0": q0,
        "q1": q1,
        "fin": fin,
        "orphaned": orphaned,
        "bubbles": bubbles,
        "actions": actions,
    }


def test_i3_pre_0010_has_orphaned_step_counterexample() -> None:
    """Reproduce exact pre-0010 bug: launches orphaned speculative GPU step without EOS."""
    H = 5
    s, v = _build_bmc(horizon=H, use_0010_patch=False, allow_eos=False)
    s.add(v["max_tokens"] == 8, v["K"] == 6)
    s.add(v["orphaned"][H] > 0)
    assert s.check() == z3.sat, "Expected pre-0010 to allow an orphaned step"
    m = s.model()
    assert m[v["orphaned"][H]].as_long() >= 1


def test_i3_0010_proved_safe_without_eos() -> None:
    """Prove 0010 has 0 orphaned steps, no length overshoot, and queue/placeholder coherence without EOS."""
    H = 6
    s, v = _build_bmc(horizon=H, use_0010_patch=True, allow_eos=False)

    bad = []
    for t in range(H + 1):
        bad.append(v["out"][t] > v["max_tokens"])
        bad.append(v["orphaned"][t] > 0)
        bad.append(v["ph"][t] != v["q0"][t] + v["q1"][t])
        # Never stuck: if not finished, either ph == 0 (can schedule) or q0 > 0 (in flight)
        bad.append(z3.And(z3.Not(v["fin"][t]), v["ph"][t] > 0, v["q0"][t] <= 0))
    s.add(z3.Or(*bad))
    assert s.check() == z3.unsat, f"Unexpected 0010 violation: {s.model()}"


def test_i3_0010_mid_draft_overshoot_pauses_and_resumes_without_stall() -> None:
    """Verify mid-draft overshoot (`out + ph > max_tokens`) pauses safely and resumes on rejection."""
    H = 5
    s, v = _build_bmc(horizon=H, use_0010_patch=True, allow_eos=False)
    s.add(v["max_tokens"] == 10, v["K"] == 6)
    # Require an explicit mid-draft overshoot at some step t followed by full rejection -> resume -> finish
    overshoot_and_resume = z3.Or(
        *[
            z3.And(
                v["out"][t] + v["ph"][t] > v["max_tokens"],
                v["out"][t + 1] < v["max_tokens"],
                v["ph"][t + 1] == 0,
                v["fin"][H],
                v["out"][H] == v["max_tokens"],
            )
            for t in range(1, H - 1)
        ]
    )
    s.add(overshoot_and_resume)
    assert s.check() == z3.sat
    m = s.model()
    assert m[v["out"][H]].as_long() == 10
    assert m[v["orphaned"][H]].as_long() == 0


def test_i3_0010_early_eos_counterexample_trace() -> None:
    """Reproduce exact counterexample where early EOS causes 1 orphaned in-flight step.

    With async lookahead, when `out + ph < max_tokens` (e.g. max_tokens=10, out=0, ph=7),
    `_needs_no_more_steps` returns False so Step 2 is launched asynchronously while Step 1
    is in flight. If Step 1 hits EOS early, Step 2 completes on GPU as an orphaned step and
    is discarded in `update_from_output` (`request.is_finished()`).
    """
    H = 4
    s, v = _build_bmc(horizon=H, use_0010_patch=True, allow_eos=True)
    s.add(v["max_tokens"] == 10, v["K"] == 6)
    s.add(v["orphaned"][H] > 0)
    assert s.check() == z3.sat
    m = s.model()
    # Verify EOS indeed occurred before reaching max_tokens
    assert m[v["fin"][H]]. __bool__() if hasattr(m[v["fin"][H]], "__bool__") else z3.is_true(m[v["fin"][H]])
    assert m[v["out"][H]].as_long() < 10
    assert m[v["orphaned"][H]].as_long() >= 1
