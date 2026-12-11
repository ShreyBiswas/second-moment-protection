"""The package's fields, the licence, and the README held against the folder: the scripts it
names, the commands it gives, the sizes it states and the files it links to."""

import ast
import hashlib
import importlib
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from second_moment_protection.model import WIDTH, new_model
from second_moment_protection.results import RESULTS_VARIABLE
from second_moment_protection.task import FULL_VOCABULARY, row_count
from tests.small import experiment

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
# the MIT licence, byte for byte
LICENSE_BYTES = 1_069
LICENSE_SHA256 = "7ebe5be586ef36d4e97ae4c42dbc7683a263d893108105f3f0289a06392f52f1"
# the README's first lines, the paper and the poster, and its last
OPENING = (
    "# Second-moment protection\n\n"
    "Paper: [Recent Training Is Protected by Adam's Second Moment](paper.pdf),"
    " OPT 2026. arXiv pending.\n\n"
    "Poster: [poster.png](poster.png).\n\n"
)
CLOSING = (
    "## Poster\n\n![The poster: Recent training is protected by Adam's second moment](poster.png)\n"
)
SECTIONS = [
    "# Second-moment protection",
    "## Setup",
    "## Tests",
    "## The experiments",
    "## Figures and tables",
    "## Running at full size",
    "## Results",
    "## Citation",
    "## Licence",
    "## Poster",
]
# the experiments in the order they are run: the five that train, then the two that read
ORDER = [
    "gap_decides",
    "remove_the_excess",
    "weaker_second_lesson",
    "without_adam",
    "beta2_sweep",
    "excess_and_decay",
    "write_ratio_law",
]
TRAINING = ORDER[:5]
# the items of the paper, each with the script that draws it
ITEMS = [
    ("Figure 1", "preference_over_training"),
    ("Figure 2, left", "second_moment_at_second_onset"),
    ("Figure 2, right", "decay_of_the_excess"),
    ("Figure 3, left", "readout_by_write_ratio"),
    ("Figure 3, right", "readout_by_gap"),
    ("Figure 4", "readout_by_condition"),
    ("Table in Appendix A", "readout_tables"),
    ("Table in Appendix B", "readout_tables"),
    ("Table in Appendix C", "weaker_second_lesson_table"),
    ("Figure 5", "second_moment_over_one_episode"),
]
CITATION = """```bibtex
@inproceedings{biswas2026recent,
  title = {Recent Training Is Protected by {A}dam's Second Moment},
  author = {Biswas, Shrey},
  booktitle = {OPT 2026: Optimization for Machine Learning (NeurIPS 2026 Workshop)},
  year = {2026}
}
```"""
VERSIONS = ["Python 3.13.12", "numpy 2.5.2", "torch 2.13.0", "matplotlib 3.11.1"]


def flat(text: str) -> str:
    """text with every run of whitespace made one space, so that a wrapped line reads whole."""
    return " ".join(text.split())


def section(heading: str) -> str:
    """The text of the README under heading, up to the next heading of its level or above."""
    return README.read_text().split(f"\n{heading}\n")[1].split("\n## ")[0]


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def table_rows() -> list[dict]:
    """The rows of the README's table of figures, each a dict from column heading to cell."""
    table = [line for line in section("## Figures and tables").splitlines() if line.startswith("|")]
    header = cells(table[0])
    return [dict(zip(header, cells(line), strict=True)) for line in table[2:]]


def asked_for(name: str, tmp_path: Path, *given: str) -> list[list[str]]:
    """The commands figures/<name>.py, given the arguments `given`, gives when nothing is saved,
    each as its words, without the setting of the results folder that comes before it."""
    script = importlib.import_module(name)
    empty, out = tmp_path / "empty", tmp_path / "out"
    with pytest.raises(SystemExit) as stopped:
        script.main([*given, "--results", str(empty), "--out", str(out)])
    assert not out.exists()  # it wrote nothing
    lines = str(stopped.value.code).split("Run first:\n")[1].splitlines()
    given = f"  {RESULTS_VARIABLE}={shlex.quote(str(empty))} "
    assert all(line.startswith(given) for line in lines), lines
    return [shlex.split(line.removeprefix(given)) for line in lines]


def test_the_package_names_its_readme_licence_author_and_build_requirement():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = pyproject["project"]
    assert project["readme"] == "README.md"
    assert project["license"] == "MIT"  # an SPDX expression, which setuptools 77 and later take
    assert project["authors"] == [{"name": "Shrey Biswas"}]
    assert pyproject["build-system"]["requires"] == ["setuptools>=77"]


def test_the_figure_scripts_have_an_extra_and_the_tests_bring_matplotlib_too():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"] == {
        "figures": ["matplotlib"],
        "test": ["pytest", "ruff", "matplotlib"],
    }
    # the library and the experiments never draw, so an install with no extra has no matplotlib
    assert project["dependencies"] == ["numpy>=2", "torch"]


def test_the_code_is_under_the_mit_licence():
    data = (ROOT / "LICENSE").read_bytes()
    assert len(data) == LICENSE_BYTES
    assert hashlib.sha256(data).hexdigest() == LICENSE_SHA256
    assert data.startswith(b"MIT License\n\nCopyright (c) 2026 Shrey Biswas\n")


def test_the_readme_keeps_its_first_lines_and_its_poster_and_has_its_sections_in_order():
    text = README.read_text()
    assert text.startswith(OPENING) and text.endswith(CLOSING)
    assert re.findall(r"^#{1,2} .*$", text, flags=re.MULTILINE) == SECTIONS


def test_the_readme_names_every_script_and_every_script_it_names_exists():
    text = README.read_text()
    for path in (ROOT / "experiments").glob("*.py"):
        assert f"experiments/{path.name}" in text, path.name
    for path in (ROOT / "figures").glob("*.py"):
        if path.name != "style.py":
            assert f"figures/{path.name}" in text, path.name
    assert "run_all.sh" in text and (ROOT / "run_all.sh").is_file()
    for folder, name in re.findall(r"\b(figures|experiments)/(\w+\.py)\b", text):
        assert (ROOT / folder / name).is_file(), f"{folder}/{name}"
    for name in re.findall(r"`(\w+\.py)`", text):
        assert any(
            (ROOT / folder / name).is_file()
            for folder in ("experiments", "figures", "second_moment_protection")
        ), name


def test_each_experiment_is_listed_in_order_with_its_question_as_its_docstring_gives_it():
    listed = re.findall(
        r"^\d+\. `experiments/(\w+)\.py`: (.*?\?)",
        section("## The experiments"),
        flags=re.MULTILINE | re.DOTALL,
    )
    assert [name for name, _ in listed] == ORDER
    for name, question in listed:
        first_line = ast.get_docstring(
            ast.parse((ROOT / "experiments" / f"{name}.py").read_text())
        ).splitlines()[0]
        # as the docstring asks it, with a small first letter and beta2 in code type
        assert flat(question).replace("`", "") == first_line[0].lower() + first_line[1:], name


def test_the_table_of_figures_has_each_item_of_the_paper_once_with_its_script():
    rows = table_rows()
    assert list(rows[0]) == ["Paper", "What it shows", "Runs from", "Drawn by"]
    assert [(row["Paper"], row["Drawn by"]) for row in rows] == [
        (item, f"`figures/{name}.py`") for item, name in ITEMS
    ]
    # every figure script draws at least one item
    assert {name for _, name in ITEMS} == {
        path.stem for path in (ROOT / "figures").glob("*.py")
    } - {"style"}


@pytest.mark.parametrize(("item", "name"), ITEMS)
def test_the_commands_of_a_row_are_those_its_script_asks_for_when_nothing_is_saved(
    item, name, tmp_path
):
    (row,) = [row for row in table_rows() if row["Paper"] == item]
    asked = asked_for(name, tmp_path)
    # the row gives each command at full size, in backticks, in the order the script asks for them
    assert re.findall(r"`([^`]*)`", row["Runs from"]) == [f"python {words[1]}" for words in asked]
    for words in asked:
        # python experiments/<script>.py --vocabulary 524288 --seeds <seed> ...
        script = Path(words[1]).stem
        assert words[0] == "python" and script in ORDER
        assert words[2:5] == ["--vocabulary", str(FULL_VOCABULARY), "--seeds"]
        if script in TRAINING:
            # with no --seeds an experiment runs all its seeds, those asked for among them
            assert {int(seed) for seed in words[5:]} <= set(experiment(script).SEEDS)


def test_the_figure_the_readme_draws_from_a_quick_run_needs_that_quick_run_alone(tmp_path):
    text = README.read_text()
    (name,) = re.findall(
        r"^ *python figures/(\w+)\.py --vocabulary 4096 --seeds 0$", text, flags=re.MULTILINE
    )
    asked = asked_for(name, tmp_path, "--vocabulary", "4096", "--seeds", "0")
    assert asked == [
        ["python", "experiments/gap_decides.py", "--vocabulary", "4096", "--seeds", "0"]
    ]
    # the README says so beside the command
    assert "the quick run of `gap_decides.py` alone" in flat(section("## Figures and tables"))


def test_the_readme_draws_only_into_folders_git_ignores_or_outside_this_one():
    text = README.read_text()
    ignored = [
        line for line in (ROOT / ".gitignore").read_text().splitlines() if line.endswith("/")
    ]
    written = re.findall(r"--out (\S+)", text)
    assert written  # an example gives every option
    assert re.search(r"--vocabulary \S+ --seeds \S+ --results \S+ --out \S+", text)
    for folder in written:
        found = (ROOT / folder).resolve()
        assert not found.is_relative_to(ROOT) or any(
            found.is_relative_to(ROOT / each) for each in ignored
        ), folder


def test_the_readme_says_how_much_the_saved_states_take_and_that_they_can_be_deleted():
    text = flat(section("## Running at full size"))
    # the parameters at full size: a small model's, and WIDTH more for each embedding row more
    small = sum(parameter.numel() for parameter in new_model(0, 256).parameters())
    parameters = small + (row_count(FULL_VOCABULARY) - row_count(256)) * WIDTH
    array = 4 * parameters / 1e9  # GB, in float32
    remove = experiment("remove_the_excess")
    states = len(remove.SEEDS) * len(remove.GAPS)  # one for each seed and gap
    assert f"{parameters / 1e6:.1f} million parameters" in text
    assert f"four arrays of {array:.2f} GB" in text
    # a state holds three arrays: the weights and Adam's two moments
    assert f"three arrays of {array:.2f} GB, {3 * array:.1f} GB a state" in text
    assert states == 12 and "they make twelve, one for each seed and gap" in text
    assert f"{states * 3 * array:.1f} GB in all" in text
    assert "can be deleted" in text and "./run_all.sh" in text


def test_the_example_of_several_machines_runs_the_training_scripts_in_order_with_their_seeds():
    example = re.findall(
        r"^ +python experiments/(\w+)\.py --seeds ([\d ]+)$",
        section("## Running at full size"),
        flags=re.MULTILINE,
    )
    assert [name for name, _ in example] == TRAINING  # in the order the README runs them
    for name, seeds in example:
        # the same seeds for every script that takes them
        taken = set(experiment(name).SEEDS)
        assert {int(seed) for seed in seeds.split()} == {0, 3} & taken, name


def test_the_readme_gives_the_citation_and_the_licence_of_what_it_holds():
    assert section("## Citation").strip() == CITATION
    licence = flat(section("## Licence"))
    assert "The code is under the MIT licence, in [LICENSE](LICENSE)." in licence
    assert "(`paper.pdf`) and the poster (`poster.png`) are not part of the software" in licence
    assert "are not under the MIT licence; their copyright stays with the author." in licence


def test_the_readme_names_the_versions_the_suite_was_run_with():
    text = flat(README.read_text())  # a version may be wrapped onto the next line
    for version in VERSIONS:
        assert version in text


def test_the_readme_links_only_to_files_of_this_folder_and_gives_no_address():
    text = README.read_text()
    links = re.findall(r"\]\(([^)]+)\)", text)
    assert sorted(set(links)) == ["LICENSE", "paper.pdf", "poster.png"]
    for link in links:
        found = (ROOT / link).resolve()
        assert found.is_relative_to(ROOT) and found.is_file(), link
    assert "://" not in text
