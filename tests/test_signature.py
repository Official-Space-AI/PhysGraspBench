import pytest

from spaceai_benchmark import signature as sig

H = "a" * 64


def rollout_parts(**over):
    parts = {
        "task_declaration": {"task": "PG-T2", "time_cap_frames": 870},
        "solver_contact": "b" * 64,
        "scene_and_arm_plans": {"scene": H, "arm_plans": "c" * 64},
        "frozen_set": "d" * 64,
        "gripper": {"model_sha256": H, "width_range_m": [0.0, 0.1285], "speed_cap_m_per_s": 0.1},
        "policy_interface": {"policy_hz": 30, "chunk_execute": 8},
        "reset_and_termination": {"restore": "settled_state", "early_failure": ["dropped"]},
        "force_cards": [H],
        "sensors": {"touch_sigma_n": 0.05},
        "limit_given": {"limit_n": 2.5},
    }
    parts.update(over)
    return parts


def scoring_parts(**over):
    parts = {
        "scorer": {"id": "pg-t2", "version": "1"},
        "judge_constants": {"pad_contact_threshold_n": 0.1},
        "scoring_limits_sha256": "e" * 64,
        "force_cards_sha256": "f" * 64,
    }
    parts.update(over)
    return parts


def test_rollout_signature_is_stable_and_sees_the_given_limit():
    a = sig.rollout_signature(rollout_parts())
    assert sig.is_hex64(a)
    assert a == sig.rollout_signature(dict(reversed(list(rollout_parts().items()))))
    other = rollout_parts(limit_given={"limit_n": 2.6})
    assert sig.rollout_signature(other) != a


def test_new_limits_change_the_scoring_signature_only():
    r = sig.rollout_signature(rollout_parts())
    s1 = sig.scoring_signature(scoring_parts())
    s2 = sig.scoring_signature(scoring_parts(scoring_limits_sha256="1" * 64))
    assert s1 != s2
    assert sig.rollout_signature(rollout_parts()) == r


def test_the_two_signatures_never_coincide():
    # Equal parts under the two kinds still give different hashes, because the kind is hashed.
    assert sig.signature({"signature": "rollout", "version": 1, "parts": {}}) != \
        sig.signature({"signature": "scoring", "version": 1, "parts": {}})


@pytest.mark.parametrize("bad", [
    {"missing": "frozen_set"},
    {"extra": "wall_s"},
    {"solver_contact": "not a hash"},
    {"limit_given": {"limit_n": 2.5, "limits_version": "20261208_b3"}},
    {"limit_given": {"limit_n": -1.0}},
    {"gripper": {"device": "cuda:0"}},
])
def test_rollout_signature_refuses_bad_parts(bad):
    parts = rollout_parts()
    if "missing" in bad:
        del parts[bad["missing"]]
    elif "extra" in bad:
        parts[bad["extra"]] = 1.0
    else:
        parts.update(bad)
    with pytest.raises(ValueError):
        sig.rollout_signature(parts)


def test_scoring_signature_refuses_bad_parts():
    with pytest.raises(ValueError):
        sig.scoring_signature(scoring_parts(scoring_limits_sha256="x"))
    parts = scoring_parts()
    del parts["scorer"]
    with pytest.raises(ValueError):
        sig.scoring_signature(parts)


def test_pg_t3_limit_list_is_accepted():
    parts = rollout_parts(limit_given={"limit_n": [1.0, 2.0, 3.0]})
    assert sig.is_hex64(sig.rollout_signature(parts))
