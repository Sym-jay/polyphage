"""The four-arm experiment, exercised with stubs.

No GPU, no ProteinMPNN, no ThermoMPNN: the driver takes its objectives and its
replication function as arguments precisely so this file can run on a laptop.
"""

import json

import pytest

from polyphage.experiments import (
    ARMS,
    ARMS_BY_NAME,
    MATCHED,
    Arm,
    arm_objectives,
    arm_run_kwargs,
    beats_baseline,
    dominates,
    experiment_table,
    run_experiment,
    summarize_replication,
    write_experiment,
)


class StubReplication:
    def __init__(self, seeds, sizes, diversity, with_exact):
        self.seeds = list(seeds)
        self.front_sizes = list(sizes)
        self.front_diversity = list(diversity)
        self.recoveries = []
        self.seeds_with_any_exact = with_exact
        self.per_seed_matches = {}

    @property
    def n_seeds(self):
        return len(self.seeds)


OBJS = {"mpnn_nll": "O_fold", "ddg": "O_ddg", "neg_n_mutations": "O_nov"}


# --- arms are specified, not improvised -------------------------------------

def test_every_arm_changes_one_thing_against_matched():
    for arm in ARMS:
        if arm.name == "matched":
            continue
        changed = (
            bool(arm.run_kwargs)
            + bool(arm.seed_from_baseline)
            + (len(arm.objectives) != 3)
        )
        assert changed == 1, f"{arm.name} changes {changed} things at once"


def test_matched_arm_is_the_published_configuration():
    assert arm_run_kwargs(ARMS_BY_NAME["matched"]) == MATCHED


def test_budget_arm_is_ten_times_the_evaluations():
    assert ARMS_BY_NAME["budget-10x"].evaluations == 10 * ARMS_BY_NAME["matched"].evaluations


def test_no_novelty_arm_drops_exactly_the_novelty_objective():
    assert ARMS_BY_NAME["no-novelty"].objectives == ("mpnn_nll", "ddg")


def test_objectives_are_selected_by_name():
    arm = ARMS_BY_NAME["no-novelty"]
    assert arm_objectives(arm, OBJS) == ["O_fold", "O_ddg"]


def test_missing_objective_raises_rather_than_running_a_different_experiment():
    with pytest.raises(KeyError, match="ddg"):
        arm_objectives(ARMS_BY_NAME["matched"], {"mpnn_nll": "O"})


def test_greedy_seeded_arm_requires_the_baseline_sequence():
    with pytest.raises(ValueError, match="baseline_seq"):
        arm_run_kwargs(ARMS_BY_NAME["greedy-seeded"])


def test_greedy_seeded_arm_passes_the_sequence_through():
    kw = arm_run_kwargs(ARMS_BY_NAME["greedy-seeded"], baseline_seq="ACDE")
    assert kw["seed_seq"] == "ACDE"
    assert kw["pop_size"] == MATCHED["pop_size"]


# --- dominance --------------------------------------------------------------

def test_dominates_requires_better_on_one_and_no_worse_on_all():
    better = {"mpnn_nll": 1.0, "ddg": -5.0}
    worse = {"mpnn_nll": 1.1, "ddg": -4.0}
    assert dominates(better, worse)
    assert not dominates(worse, better)


def test_equal_points_do_not_dominate_each_other():
    a = {"mpnn_nll": 1.0, "ddg": -5.0}
    assert not dominates(a, dict(a))


def test_a_tradeoff_is_not_domination():
    a = {"mpnn_nll": 1.0, "ddg": -1.0}
    b = {"mpnn_nll": 1.4, "ddg": -9.0}
    assert not dominates(a, b)
    assert not dominates(b, a)


def test_no_shared_axis_raises():
    with pytest.raises(KeyError):
        dominates({"a": 1}, {"b": 2})


def test_beats_baseline_reproduces_the_published_sweep():
    # The real finding: baseline better on both axes than every front member.
    baseline = {"mpnn_nll": 1.3601, "ddg": -11.971}
    front = [{"mpnn_nll": 1.3607, "ddg": -1.172},
             {"mpnn_nll": 1.3973, "ddg": -3.413}]
    out = beats_baseline(front, baseline)
    assert out["dominated_by_baseline"] == 2
    assert out["escapes_baseline"] == 0
    assert out["verdict"] == "baseline dominates the whole front"


def test_a_front_member_that_escapes_is_counted():
    baseline = {"mpnn_nll": 1.36, "ddg": -11.9}
    front = [{"mpnn_nll": 1.30, "ddg": -2.0}, {"mpnn_nll": 1.40, "ddg": -3.0}]
    out = beats_baseline(front, baseline)
    assert out["escapes_baseline"] == 1
    assert out["verdict"] == "mixed"


def test_a_front_member_that_dominates_is_a_search_win():
    baseline = {"mpnn_nll": 1.36, "ddg": -11.9}
    front = [{"mpnn_nll": 1.30, "ddg": -12.5}]
    assert beats_baseline(front, baseline)["verdict"] == "search wins"


# --- driver -----------------------------------------------------------------

def _stub_replicate(target, objectives, seeds, **kw):
    return StubReplication(seeds, [3, 5, 7], [6.0, 8.0], with_exact=1)


def test_run_experiment_covers_every_arm_with_the_same_seeds():
    exp = run_experiment(
        target=object(), objectives_by_name=OBJS, seeds=[1, 2, 3],
        baseline_seq="ACDE", replicate_fn=_stub_replicate, progress=False,
    )
    assert set(exp["arms"]) == {a.name for a in ARMS}
    assert exp["seeds"] == [1, 2, 3]
    assert exp["arms"]["matched"]["summary"]["n_seeds"] == 3


def test_one_failing_arm_does_not_lose_the_others():
    def flaky(target, objectives, seeds, **kw):
        if kw.get("pop_size") == 100:
            raise RuntimeError("CUDA out of memory")
        return _stub_replicate(target, objectives, seeds, **kw)

    exp = run_experiment(
        target=object(), objectives_by_name=OBJS, seeds=[1],
        baseline_seq="ACDE", replicate_fn=flaky, progress=False,
    )
    assert "CUDA out of memory" in exp["arms"]["budget-10x"]["error"]
    assert "summary" in exp["arms"]["matched"]
    assert "summary" in exp["arms"]["no-novelty"]


def test_summary_reports_rate_not_just_count():
    s = summarize_replication(StubReplication([1, 2, 3, 4], [2, 4], [3.0], 1))
    assert s["recovery_rate"] == 0.25
    assert s["front_size_range"] == [2, 4]


def test_table_has_one_row_per_arm_and_marks_failures():
    exp = run_experiment(
        target=object(), objectives_by_name=OBJS, seeds=[1],
        baseline_seq="ACDE", replicate_fn=_stub_replicate, progress=False,
    )
    exp["arms"]["no-novelty"] = {
        "change": "x", "evaluations": 1, "error": "boom",
    }
    table = experiment_table(exp)
    assert table.count("\n") == len(ARMS) + 1   # header + separator + rows
    assert "**failed**" in table


def test_written_experiment_keeps_the_raw_replication(tmp_path):
    exp = run_experiment(
        target=object(), objectives_by_name=OBJS, seeds=[1, 2],
        baseline_seq="ACDE", replicate_fn=_stub_replicate, progress=False,
    )
    out = tmp_path / "results" / "arms.json"
    write_experiment(exp, out, provenance={"polyphage_sha": "abc1234"})
    saved = json.loads(out.read_text())
    assert saved["provenance"]["polyphage_sha"] == "abc1234"
    assert saved["arms"]["matched"]["summary"]["n_seeds"] == 2
    # the stub is not a dataclass, so it is recorded as unavailable rather
    # than crashing the write
    assert "replication" in saved["arms"]["matched"]
