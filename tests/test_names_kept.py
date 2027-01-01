"""Words of the four tofu cards and of their limits file changed on Dec 28, 2026, and no value (docs/eval_protocol.md, section 3).

The values below are those the files held before. A file with these values keeps the name, the sha256, that records, rows, demonstrations and
results files hold; a file with any other value does not.
"""

import json
import re
from pathlib import Path

import pytest

from spaceai_benchmark import limits, release
from spaceai_benchmark.runner import cards

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "frozen/cards/tofu_g2.toml"
# file: (name, E_pa, the name of the card); the other values are the same in all four, and none states a force limit
TOFU = {
    "src/spaceai_benchmark/data/cards/tofu.toml": ("tofu", 10_000.0, "398a544a63668a4a9d43cc3fc4549e68a6c84a2d89fb3d91f89354929ba3cb2c"),
    "frozen/cards/tofu_g1.toml": ("tofu_g1", 5_000.0, "e88a95b20635c2ebd912ba777cfbd0c656cfec648fea146ce604b3742bac9936"),
    "frozen/cards/tofu_g2.toml": ("tofu_g2", 10_000.0, "c35fb01ceadf4de4f4871833b809e7a2952dfc4ff687c6ac07a41c61437ab05c"),
    "frozen/cards/tofu_g3.toml": ("tofu_g3", 10_000.0, "7b5b101e8630ce2ad26e3ba4327b6f0a7d886affcc141a28c223def0477dc173"),
}
NUMBERS = {("tofu", "G1"): 1.0, ("tofu", "G2"): 2.5, ("tofu", "G3"): 3.4}
WAS = "f7133222149717718d99899d52cd32c1a466695276149eb9e933fdc0794a5274"


@pytest.mark.parametrize("file", TOFU)
def test_a_tofu_card_has_the_values_and_the_name_of_before(file):
    name, e_pa, was = TOFU[file]
    card = cards.load_card(ROOT / file)
    assert {k: card[k] for k in cards.VALUES} == {
        "name": name, "E_pa": e_pa, "nu": 0.45, "density_kg_m3": 1140.0, "k_damp": 2.0, "particle_radius_m": 0.0005980580141146442, "mu": 0.5,
        "rot_quat_xyzw": [0.0, 0.0, 0.0, 1.0], "mesh_sha256": "b3cfafbc3faed039adef22344214c62f3a07c818fe6a4e1c262e1acc4f3eb5fb", "flim_n": None}
    assert card["sha256"] == was != cards.file_sha256(ROOT / file)


@pytest.mark.parametrize("file", TOFU)
@pytest.mark.parametrize("old, new", [
    ("E = ", "E = 1"), ("nu = 0.45 ", "nu = 0.46 "), ("density = 1140.0", "density = 1140.1"), ("k_damp = 2.0", "k_damp = 2.1"),
    ("particle_radius = 0.0005980580141146442", "particle_radius = 0.0006"), ("soft_contact_mu = 0.5", "soft_contact_mu = 0.51"),
    ("rot_quat = [0.0, 0.0, 0.0, 1.0]", "rot_quat = [0.0, 0.0, 1.0, 0.0]"), ('name = "tofu', 'name = "rice'),
    ('mesh_sha256 = "b3cf', 'mesh_sha256 = "c3cf'), ("[provisional]", "[force_limit]\nflim_n = 1.0\n\n[provisional]")])
def test_a_tofu_card_with_another_value_has_the_sha256_of_its_file(tmp_path, file, old, new):
    text = (ROOT / file).read_text(encoding="utf-8")
    assert len(re.findall(rf"(?m)^{re.escape(old)}", text)) == 1
    path = tmp_path / "card.toml"
    path.write_text(re.sub(rf"(?m)^{re.escape(old)}", new, text), encoding="utf-8")
    assert cards.load_card(path)["sha256"] == cards.file_sha256(path)
    path.write_text(text + "# other words\n", encoding="utf-8")
    assert cards.load_card(path)["sha256"] == TOFU[file][-1]


def test_the_limits_file_has_the_limits_and_the_name_of_before():
    data, sha = limits.load(ROOT / release.LIMITS_FILE)
    assert {(e["species"], e["grade"]): e["flim_n"] for e in data["entries"]} == NUMBERS
    assert all(limits.scoring_limit(e) == limits.limit_given(e) == e["flim_n"] for e in data["entries"])
    assert sha == WAS != cards.file_sha256(ROOT / release.LIMITS_FILE)


@pytest.mark.parametrize("change", [
    lambda d: d["entries"][0].update(flim_n=1.1), lambda d: d["entries"][1].update(status="provisional", n_specimens=1),
    lambda d: d["entries"].pop(), lambda d: d.update(pilot=True)], ids=["a limit", "a status", "a grade less", "a pilot"])
def test_a_limits_file_that_says_something_else_has_the_sha256_of_its_file(tmp_path, change):
    data = json.loads((ROOT / release.LIMITS_FILE).read_text(encoding="utf-8"))
    path = tmp_path / Path(release.LIMITS_FILE).name
    data["note"] = "other words"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert limits.load(path)[1] == WAS
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert limits.load(path)[1] == cards.file_sha256(path)


@pytest.mark.parametrize("key, old, new", [
    ("[material].E", "E = 10000.0", "E = inf"), ("[contact].particle_radius", "particle_radius = 0.0005980580141146442", "particle_radius = nan"),
    ("[grasp].soft_contact_mu", "soft_contact_mu = 0.5", 'soft_contact_mu = "n/a"'),
    ("[geometry].rot_quat", "rot_quat = [0.0, 0.0, 0.0, 1.0]", "rot_quat = [0.0, 0.0, 0.0, nan]")])
def test_a_card_with_a_value_that_is_no_number_is_refused_by_the_name_of_its_file(tmp_path, key, old, new):
    text = CARD.read_text(encoding="utf-8")
    assert text.count(old) == 1
    path = tmp_path / "tofu.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"^tofu\.toml: {re.escape(key)} is .+, not a finite number$"):
        cards.load_card(path)
