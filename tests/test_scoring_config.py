"""The shipped scoring configuration is v6, and the protocol agrees with it."""

from spaceai_benchmark import protocol, scoring_config, signature


def test_file_is_the_shipped_copy():
    assert scoring_config.file_sha256() == protocol.SCORING_CONFIG_FILE_SHA256
    assert scoring_config.file_sha256("scoring_config_v3.toml") == (
        "bfe6b64515b84b69d225c39ae6fb9429932c36c42dd64513d17c58a1ffaac9ea")
    assert scoring_config.file_sha256("scoring_config_v4.toml") == (
        "d6b3d4ba415bdc3612101acc992b3955e2a9e9805c05c4fda55cf8b109f78b9c")
    assert scoring_config.file_sha256("scoring_config_v5.toml") == (
        "ed04394ecf4bd0b4bb2ef0e8e44fd3772e842b40df71c8dbc6ec5c3c0de32f04")
    assert scoring_config.values_sha256(scoring_config.load("scoring_config_v5.toml")) == (
        "6b03b89bf564fe2e89fb34d11a53b02711c50d9713d0ce4f6c1c9c1027f4c989")


def test_values_hash_is_what_the_cards_store():
    values = scoring_config.load()
    assert values["version"] == 6
    assert scoring_config.values_sha256(values) == protocol.SCORING_CONFIG_VALUES_SHA256


def test_values_hash_ignores_layout_and_follows_values():
    values = scoring_config.load()
    reordered = dict(reversed(list(values.items())))
    assert scoring_config.values_sha256(reordered) == protocol.SCORING_CONFIG_VALUES_SHA256
    changed = {**values, "contact": {**values["contact"], "kd": 0.2}}
    assert scoring_config.values_sha256(changed) != protocol.SCORING_CONFIG_VALUES_SHA256


def test_protocol_matches_the_configuration():
    assert scoring_config.protocol_mismatches(scoring_config.load()) == []


def test_v4_changes_compare_check_and_the_contact_ke_of_v3():
    v3, v4 = scoring_config.load("scoring_config_v3.toml"), scoring_config.load("scoring_config_v4.toml")
    assert all(v3[k] == v4[k] for k in ("solver", "force", "convergence"))
    others = [{k: v for k, v in c["contact"].items() if k != "ke_n_per_m"} for c in (v3, v4)]
    assert others[0] == others[1]
    assert (v3["contact"]["ke_n_per_m"], v4["contact"]["ke_n_per_m"]) == (1.0e5, 1.0e4)
    names = {m.split(":")[0] for m in scoring_config.protocol_mismatches(v3)}
    assert names == {"DEPTH_ZERO", "DEPTH_BIN_MM", "PASS_THRESHOLD_S", "CONTACT_KE_N_PER_M", "SOLVER_STEPS_PER_FRAME",
                     "SOLVER_ITERATIONS", "JAW_MOTION"}


def test_v5_changes_the_solver_and_the_iteration_variant_of_v4():
    v4, v5 = scoring_config.load("scoring_config_v4.toml"), scoring_config.load("scoring_config_v5.toml")
    assert {k for k in v5 if v4.get(k) != v5[k]} == {"version", "solver", "force", "robustness"}
    assert {k for k in v5["solver"] if v4["solver"].get(k) != v5["solver"][k]} == {"substeps", "iterations",
                                                                                     "record_substeps"}
    assert (v5["solver"]["substeps"], v5["solver"]["iterations"], v5["solver"]["record_substeps"]) == (60, 16, 10)
    assert {k for k in v5["force"] if v4["force"].get(k) != v5["force"][k]} == {"grasp"}
    assert {k for k in v5["robustness"] if v4["robustness"].get(k) != v5["robustness"][k]} == {"iteration_factor"}
    assert v5["robustness"]["iteration_factor"] == protocol.ROBUST_ITERATION_FACTOR == 2.0
    assert tuple(v5["robustness"]["contact_ke_factors"]) == protocol.ROBUST_CONTACT_KE_FACTORS
    names = {m.split(":")[0] for m in scoring_config.protocol_mismatches(v4)}
    assert names == {"SOLVER_STEPS_PER_FRAME", "SOLVER_ITERATIONS", "JAW_MOTION"}


def test_v6_adds_the_jaw_motion_to_v5_and_changes_nothing_else():
    v5, v6 = scoring_config.load("scoring_config_v5.toml"), scoring_config.load()
    assert "jaw" not in v5 and v6["jaw"] == {"motion": protocol.JAW_MOTION,
                                             "speed_cap_m_per_s": protocol.JAW_SPEED_CAP_M_PER_S}
    assert {k: v for k, v in v6.items() if k != "jaw"} == {**v5, "version": 6}
    assert [m.split(":")[0] for m in scoring_config.protocol_mismatches(v5)] == ["JAW_MOTION"]


def test_values_hash_fits_the_rollout_signature():
    assert signature.is_hex64(protocol.SCORING_CONFIG_VALUES_SHA256)


def test_the_solver_and_contact_have_a_hash_of_their_own():
    """The rollout signature names it, so a changed value of [compare] or [check] does not make old rollouts look new."""
    values = scoring_config.load()
    was = scoring_config.solver_contact_sha256()
    assert was == scoring_config.solver_contact_sha256(values) != protocol.SCORING_CONFIG_VALUES_SHA256
    assert scoring_config.solver_contact_sha256({**values, "check": {**values["check"], "s_log10": 0.5}}) == was
    assert scoring_config.solver_contact_sha256({**values, "contact": {**values["contact"], "kd": 0.2}}) != was
