import pytest

from spaceai_benchmark import protocol, stats


def test_wilson_of_half_and_of_none_by_hand():
    # z = 1.96, n = 10: centre 0.5, half width 0.26341; for 0/10 the centre and half width are both 0.13877.
    lo, hi = stats.wilson(5, 10)
    assert lo == pytest.approx(0.23659, abs=1e-5) and hi == pytest.approx(0.76341, abs=1e-5)
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.27753, abs=1e-5)


def test_wilson_is_symmetric_in_successes_and_failures():
    lo, hi = stats.wilson(3, 10)
    lo2, hi2 = stats.wilson(7, 10)
    assert lo == pytest.approx(1 - hi2) and hi == pytest.approx(1 - lo2)


@pytest.mark.parametrize("b, c, p", [
    (0, 0, 1.0),
    (0, 1, 1.0),            # 2 x 1/2, capped at 1
    (0, 5, 0.0625),         # 2 x 1/32
    (1, 4, 0.375),          # 2 x (1 + 5) / 32
    (4, 1, 0.375),
    (2, 2, 1.0),
    (0, 10, 2 / 1024),
])
def test_mcnemar_exact_by_hand(b, c, p):
    assert stats.mcnemar_exact(b, c) == pytest.approx(p)


def test_mcnemar_refuses_negative_counts():
    with pytest.raises(ValueError):
        stats.mcnemar_exact(-1, 2)


def test_bootstrap_of_equal_outcomes_is_zero_with_no_spread():
    strata = {"train": {f"s{i}": [(i % 2, i % 2)] for i in range(10)}}
    out = stats.paired_bootstrap(strata)
    assert out["diff"] == 0.0 and out["interval"] == [0.0, 0.0] and out["pairs"] == 10


def test_bootstrap_when_a_always_wins_is_one():
    out = stats.paired_bootstrap({"train": {f"s{i}": [(1, 0)] for i in range(7)}})
    assert out["diff"] == 1.0 and out["interval"] == [1.0, 1.0]


def test_bootstrap_draws_start_settings_with_all_their_pairs():
    # Setting x holds two rows that A wins, y one row both fail: xx gives 1, xy 2/3, yy 0, so the interval is [0, 1].
    out = stats.paired_bootstrap({"cell": {"x": [(1, 0), (1, 0)], "y": [(0, 0)]}}, resamples=2000)
    assert out["diff"] == pytest.approx(2 / 3)
    assert out["interval"] == [0.0, 1.0]


def test_bootstrap_keeps_each_cell_at_its_size():
    # One setting per cell: every draw takes both, so the difference is 1/2 in every draw.
    out = stats.paired_bootstrap({"train": {"a": [(1, 0)]}, "ga_p": {"b": [(0, 0)]}})
    assert out["diff"] == 0.5 and out["interval"] == [0.5, 0.5]


def test_bootstrap_uses_the_protocol_draws_and_seed_and_repeats():
    strata = {"train": {f"s{i}": [(int(i % 3 == 0), int(i % 2 == 0))] for i in range(30)}}
    a, b = stats.paired_bootstrap(strata), stats.paired_bootstrap(strata)
    assert a == b
    assert (a["resamples"], a["seed"], a["level"]) == (protocol.BOOTSTRAP_RESAMPLES, protocol.BOOTSTRAP_SEED, 0.95)
    assert a["interval"][0] <= a["diff"] <= a["interval"][1]


def test_bootstrap_needs_pairs():
    with pytest.raises(ValueError):
        stats.paired_bootstrap({"train": {}})


def test_paired_compare_counts_the_discordant_rows():
    pairs = [(1, 0)] * 5 + [(1, 1)] * 3 + [(0, 0)] * 2
    out = stats.paired_compare({"train": {f"s{i}": [p] for i, p in enumerate(pairs)}}, resamples=500)
    assert (out["pairs"], out["k_a"], out["k_b"], out["a_only"], out["b_only"]) == (10, 8, 3, 5, 0)
    assert out["rate_a"] == 0.8 and out["rate_b"] == 0.3
    assert out["mcnemar_p"] == pytest.approx(0.0625)
    assert out["bootstrap"]["diff"] == pytest.approx(0.5)
