"""The experiment the paper turns on, specified as data.

`results/baseline_comparison.md` records a negative result: a greedy stack of
ThermoMPNN's own best substitutions dominates all 16 members of the search's
Pareto front, costs no compute, and recovers a published mutation every time.
That record also lists three reasons the search might be losing -- budget,
locality, and a novelty objective that pays for mutations regardless of quality
-- and says plainly that none of them has been tested.

Reporting "our search loses" without testing them is a complaint. Reporting
"our search loses, and here is what each of the three obvious defences is worth"
is a result. The difference is four arms and a few hours of GPU time.

Each arm changes exactly one thing against the matched baseline, so a difference
has one candidate cause. Nothing here imports torch, ProteinMPNN or ThermoMPNN:
objectives and the replication driver are injected, which is what lets the whole
thing be tested on a laptop with stubs.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# The configuration every published number in this repository used. Changing it
# invalidates the comparison against results/baseline_comparison.md, so it is
# named once here rather than retyped per arm.
MATCHED = {"pop_size": 40, "n_gen": 25, "max_mutations": 10}

# The axes the baseline is compared on. Both are minimised.
AXES = ("mpnn_nll", "ddg")


@dataclass(frozen=True)
class Arm:
    """One configuration of the search, and the claim it tests."""

    name: str
    hypothesis: str
    change: str
    run_kwargs: dict = field(default_factory=dict)
    objectives: tuple[str, ...] = ("mpnn_nll", "ddg", "neg_n_mutations")
    seed_from_baseline: bool = False

    @property
    def evaluations(self) -> int:
        kw = {**MATCHED, **self.run_kwargs}
        return kw["pop_size"] * kw["n_gen"]


ARMS: tuple[Arm, ...] = (
    Arm(
        name="matched",
        hypothesis=(
            "The published configuration. Reproduces the front that the greedy "
            "baseline already dominates; every other arm is read against this."
        ),
        change="none",
    ),
    Arm(
        name="budget-10x",
        hypothesis=(
            "The search loses because 1,000 evaluations over a 262-position, "
            "20-letter space is a sample, not a search."
        ),
        change="pop_size 40 -> 100, n_gen 25 -> 100 (10,000 evaluations)",
        run_kwargs={"pop_size": 100, "n_gen": 100},
    ),
    Arm(
        name="greedy-seeded",
        hypothesis=(
            "The search loses because its operators are local: starting at wild "
            "type, reaching a specific nine-position combination in 25 "
            "generations is implausible. Started *at* the baseline, the search "
            "either improves on it or cannot."
        ),
        change="initial population seeded from the greedy baseline sequence",
        seed_from_baseline=True,
    ),
    Arm(
        name="no-novelty",
        hypothesis=(
            "neg_n_mutations rewards mutation count regardless of quality, so "
            "part of the front's spread is bought with mutations that do "
            "nothing. Dropping it should concentrate the front."
        ),
        change="objectives reduced to mpnn_nll and ddg",
        objectives=("mpnn_nll", "ddg"),
    ),
)

ARMS_BY_NAME = {a.name: a for a in ARMS}


def arm_objectives(arm: Arm, available: dict) -> list:
    """Pick this arm's objectives out of a name -> ObjectiveSpec mapping.

    Raises rather than silently dropping one: an arm that quietly ran with two
    objectives instead of three would produce a front that looks fine and
    answers a different question.
    """
    missing = [n for n in arm.objectives if n not in available]
    if missing:
        raise KeyError(
            f"arm {arm.name!r} needs objectives {missing}, which were not supplied"
        )
    return [available[n] for n in arm.objectives]


def arm_run_kwargs(arm: Arm, baseline_seq: str | None = None) -> dict:
    """Full keyword arguments for `optimize.run` / `replicate.replicate`."""
    kwargs = {**MATCHED, **arm.run_kwargs}
    if arm.seed_from_baseline:
        if not baseline_seq:
            raise ValueError(
                f"arm {arm.name!r} starts from the greedy baseline, so "
                "baseline_seq is required -- pass greedy_ddg_variant(...).sequence"
            )
        kwargs["seed_seq"] = baseline_seq
    return kwargs


def dominates(a: dict, b: dict, axes: tuple[str, ...] = AXES) -> bool:
    """True if `a` dominates `b`: no worse on every axis, better on at least one.

    The same test the search uses to build its front, applied to the baseline
    against each front member. Both axes are minimised.
    """
    present = [ax for ax in axes if ax in a and ax in b]
    if not present:
        raise KeyError(f"no shared axes between {sorted(a)} and {sorted(b)}")
    return all(a[ax] <= b[ax] for ax in present) and any(
        a[ax] < b[ax] for ax in present
    )


def beats_baseline(front: list[dict], baseline: dict, axes=AXES) -> dict:
    """How an arm's front stands against the greedy baseline.

    `escapes` counts front members the baseline does *not* dominate; those are
    the only ones that could rescue the search. `wins` counts the stronger
    claim, a member that dominates the baseline outright.
    """
    dominated = sum(1 for m in front if dominates(baseline, m, axes))
    wins = sum(1 for m in front if dominates(m, baseline, axes))
    return {
        "front_size": len(front),
        "dominated_by_baseline": dominated,
        "escapes_baseline": len(front) - dominated,
        "dominates_baseline": wins,
        "verdict": (
            "search wins" if wins else
            "baseline dominates the whole front" if dominated == len(front) and front
            else "mixed"
        ),
    }


def run_experiment(
    target,
    objectives_by_name: dict,
    seeds,
    baseline_seq: str | None = None,
    arms: tuple[Arm, ...] = ARMS,
    replicate_fn=None,
    null_rate_per_run: dict | None = None,
    progress: bool = True,
) -> dict:
    """Run every arm over the same seeds and collect the results.

    `replicate_fn` defaults to `replicate.replicate`; it is a parameter so the
    whole driver can be exercised against a stub. Each arm is wrapped so one
    failing configuration does not cost the arms that already ran -- a four-arm
    sweep is hours of GPU time, and losing arm four's crash onto arms one to
    three has happened to better projects than this one.
    """
    if replicate_fn is None:
        from .replicate import replicate as replicate_fn  # noqa: PLC0415

    seeds = list(seeds)
    out = {"seeds": seeds, "matched_config": dict(MATCHED), "arms": {}}
    for arm in arms:
        record = {
            "hypothesis": arm.hypothesis,
            "change": arm.change,
            "objectives": list(arm.objectives),
            "evaluations": arm.evaluations,
        }
        try:
            result = replicate_fn(
                target,
                arm_objectives(arm, objectives_by_name),
                seeds,
                null_rate_per_run=null_rate_per_run,
                progress=progress,
                **arm_run_kwargs(arm, baseline_seq),
            )
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            record["error"] = f"{type(exc).__name__}: {exc}"
        else:
            record["result"] = result
            record["summary"] = summarize_replication(result)
        out["arms"][arm.name] = record
    return out


def summarize_replication(result) -> dict:
    """The few numbers from a `ReplicationResult` that the paper reports."""
    n = result.n_seeds or 1
    sizes = list(result.front_sizes)
    return {
        "n_seeds": result.n_seeds,
        "front_size_mean": round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
        "front_size_range": [min(sizes), max(sizes)] if sizes else [0, 0],
        "diversity_mean": (
            round(sum(result.front_diversity) / len(result.front_diversity), 1)
            if result.front_diversity else 0.0
        ),
        "seeds_with_any_exact": result.seeds_with_any_exact,
        "recovery_rate": round(result.seeds_with_any_exact / n, 3),
    }


def experiment_table(experiment: dict) -> str:
    """The arms as one markdown table, ready to paste into the paper."""
    header = (
        "| Arm | Change | Evals | Front size | Diversity | Seeds recovering a "
        "known mutation |\n|---|---|---|---|---|---|"
    )
    rows = []
    for name, rec in experiment["arms"].items():
        if "summary" not in rec:
            rows.append(f"| `{name}` | {rec['change']} | {rec['evaluations']} | "
                        f"— | — | **failed**: {rec.get('error', 'unknown')} |")
            continue
        s = rec["summary"]
        lo, hi = s["front_size_range"]
        rows.append(
            f"| `{name}` | {rec['change']} | {rec['evaluations']} | "
            f"{s['front_size_mean']} ({lo}–{hi}) | {s['diversity_mean']} | "
            f"{s['seeds_with_any_exact']}/{s['n_seeds']} = "
            f"{s['recovery_rate']:.0%} |"
        )
    return "\n".join([header, *rows])


def write_experiment(
    experiment: dict,
    path: str | Path = "results/arms.json",
    provenance: dict | None = None,
) -> dict:
    """Persist the raw experiment next to its environment.

    `ReplicationResult` objects are dataclasses, so they are written out in
    full: a summary table cannot be re-derived from itself, and the raw data is
    what a reviewer asks for.
    """
    payload = {"provenance": provenance, "seeds": experiment["seeds"],
               "matched_config": experiment["matched_config"], "arms": {}}
    for name, rec in experiment["arms"].items():
        entry = {k: v for k, v in rec.items() if k != "result"}
        if "result" in rec:
            try:
                entry["replication"] = asdict(rec["result"])
            except TypeError:
                entry["replication"] = None
        payload["arms"][name] = entry
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return payload
