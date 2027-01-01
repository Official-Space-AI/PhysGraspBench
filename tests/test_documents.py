"""The links of the README and the documents lead to files that are here, and the README gives the scores of the results files."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
LINK = re.compile(r"\]\(([^)\s]+)\)")


def headings(page) -> set:
    """The anchors GitHub gives the headings of a page."""
    said = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", re.sub(r"\]\([^)]*\)", "", h).lower()).replace(" ", "-") for h in said}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_link_leads_somewhere(page):
    lost = []
    for link in LINK.findall(page.read_text(encoding="utf-8")):
        path, _, anchor = link.partition("#")
        if re.match(r"[a-z]+:", link):
            continue
        to = (page.parent / path) if path else page
        if not to.exists() or (anchor and to.suffix == ".md" and anchor not in headings(to)):
            lost.append(link)
    assert lost == []


def test_the_korean_guide_has_the_commands_of_the_readme():
    commands = re.compile(r"^```bash\n(.*?)^```", flags=re.S | re.M)
    readme, guide = ((ROOT / f).read_text(encoding="utf-8") for f in ("README.md", "docs/reproduce_ko.md"))
    theirs = commands.findall(readme)
    assert len(commands.findall(guide)) == 6
    assert [c for c in commands.findall(guide) if not any(c in t for t in theirs)] == []


@pytest.mark.parametrize("page", ["README.md", "docs/reproduce_ko.md"])
def test_a_page_says_that_data_are_missing_as_long_as_they_are(page):
    to_come = json.loads((ROOT / "src/spaceai_benchmark/data/release/data.json").read_text(encoding="utf-8")).get("to_come")
    text = (ROOT / page).read_text(encoding="utf-8")
    assert text.count("<!-- to come: begin") == text.count("<!-- to come: end -->") == bool(to_come)


def published(task) -> list:
    """The scores of a task in the order of the README's table: dp-touch, dp-vision, the scripted policy that feels, the one that does not."""
    name = f"results_pg-t{max(task[-1], '2')}.json"  # those of PG-T1 are in the files of PG-T2
    files = [f"tofu_dp_h200_20261229/{name}"] * 2 + [f"tofu_scripts_h200_20261229/{name}"] * 2
    scores = [json.loads((ROOT / "docs/evidence" / f).read_text(encoding="utf-8"))["task_score"] for f in files]
    return [next(s for s in some if (s["task"], s["model"]) == (task, p)) for some, p in zip(scores, ("dp-touch", "dp-vision", "scripted-touch", "scripted-width"))]


@pytest.mark.parametrize("task", [f"PG-T{n}" for n in range(1, 4)])
def test_the_scores_of_the_readme_are_those_of_the_results_files(task):
    section = (ROOT / "README.md").read_text(encoding="utf-8").partition("## Results of our baselines")[2].partition("\n## ")[0]
    cells = re.search(rf"^\| {task} \|(.*)\|$", section, flags=re.M)[1].split("|")
    for cell, said in zip(cells, published(task), strict=True):
        if said["score"] is None:
            assert cell.strip() == "no score"
        else:
            assert [float(x) for x in re.findall(r"\d\.\d{3}", cell)] == pytest.approx([said["score"], *said["interval"]], abs=0.000501)
