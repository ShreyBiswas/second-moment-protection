# Second-moment protection

Paper: [Recent Training Is Protected by Adam's Second Moment](paper.pdf), OPT 2026. arXiv pending.

Poster: [poster.png](poster.png).

A model learns one lesson. Later it is trained on an opposing lesson that uses the same tokens.
Sometimes the second lesson holds, and sometimes the model returns to the first. This folder
holds a library, seven experiment scripts that together ask what decides which happens, and the
scripts that draw the figures and tables of the paper from saved results. The answer under study
is Adam's second moment: the first lesson raises it on the embedding rows it trained, and until it
decays it shrinks the second lesson's updates there.

    second_moment_protection/   the library
        schedule.py             every step number: lesson onsets and exits, the readout, evaluations
        task.py                 the two vocabularies, ordinary examples, lessons, the probe set
        stream.py               the training stream for a schedule
        model.py                the two-layer transformer classifier
        moments.py              Adam's second moment by embedding row, summarised at every step
        training.py             training, the state before the second lesson, continuations
        changes.py              what a continuation changes: the cap, the zero, beta2 during a
                                lesson, a weaker lesson, the resets, the switch to SGD
        write_ratio.py          the one-row simulation of Adam, and the same ratio measured in a run
        statistics.py           the preference, the paired difference, the crossing gap, the
                                threshold on the write ratio, the excess and its decay
        results.py              saving and loading results
        arguments.py            the two command-line arguments every script takes
    experiments/                one script per question, read from top to bottom
    run_all.sh                  every experiment, in order
    figures/                    one script per figure or table of the paper, and the style they
                                share
    tests/
    LICENSE                     the licence of the code
    paper.pdf                   the paper
    poster.png                  the poster

## Setup

Python 3.12 or later. From this folder, make a virtual environment and activate it; then one
command installs the package with numpy and torch, and pytest, matplotlib and ruff for the tests
and the lint:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[test]"

The install must be the editable one (`-e`). The library keeps results and saved states beside
its own folder, in `results/` and `states/`, and records the version of the code in this folder
with every result.

The figure scripts need matplotlib, which the `test` extra installs. Without the tests, the
`figures` extra installs it alone:

    pip install -e ".[figures]"

The library and the experiments do not use matplotlib.

The tests were run with Python 3.13.12, numpy 2.5.2, torch 2.13.0 (its CPU build) and matplotlib
3.11.1. No version is pinned, and there is no lockfile. The tests of the figure scripts check
details of what matplotlib draws: if one of them fails under another version of matplotlib,
install 3.11.1.

## Tests

    python -m pytest -q

The suite takes about three minutes on one CPU thread (`OMP_NUM_THREADS=1`). The tests of the
figure scripts draw from small hand-made runs that each test saves for itself. The code is
formatted and linted with ruff, whose settings are in `pyproject.toml`:

    ruff format --check .
    ruff check .

## The experiments

Each script asks one question, which is the first line of its docstring, and its seeds, steps and
conditions are constants at its top. `--help` prints its docstring and the arguments it takes.
Each takes `--vocabulary` and `--seeds` and prints a table computed from saved results. The five
that train skip every result that is already saved: a script that was stopped and is started
again carries on with the first result not yet saved, and the run it was in the middle of starts
again from its beginning. Full size is 524,288 tokens per vocabulary. A small vocabulary is a
different regime, for tests and quick runs only.

The scripts are run in this order. The first five train; the last two train nothing and read what
the others saved.

1. `experiments/gap_decides.py`: does the gap between two opposing lessons decide which one
   holds? Each run trains a new model for 12,500 steps of 64 examples. The first lesson starts at
   step 1,500 or 6,000, and the second starts 300 or 3,000 steps after the first one started.
   Full size: 24 runs. Quick: 4 runs.
2. `experiments/remove_the_excess.py`: does removing the taught rows' excess second moment let
   the second lesson hold? Eight conditions continue the state of a run just before its second
   lesson, at gaps 300 and 3,000, up to the readout: the untouched continuation, the cap and the
   zero, which remove the excess, `beta2` lowered to 0.99 or 0.9 during the second lesson, and
   three resets of the optimiser. The script also prints whether each untouched continuation's
   per-step loss equals that of `gap_decides.py`'s run. Full size: 96 continuations. Quick: 16.
3. `experiments/weaker_second_lesson.py`: does the cap still let the second lesson hold when the
   second lesson is weaker? The second lesson's loss is scaled by 0.3, 0.1 or 0.03, alone, with
   the cap, or with `beta2` lowered during the lesson. Full size: 144 continuations. Quick: 24.
4. `experiments/without_adam.py`: does the gap between two opposing lessons decide which one
   holds without Adam's second moment? SGD trains from the start at four learning rates, with
   seeds 0, 1 and 2, or takes Adam's place at the second onset at three. A run that diverges is
   saved, and its table says where. The table of switches has a row for Adam, read from
   `remove_the_excess.py`'s untouched continuations. Full size: 24 runs and 36 continuations.
   Quick: 8 runs and 6 continuations.
5. `experiments/beta2_sweep.py`: how does Adam's `beta2` move the gap at which the second lesson
   holds? 18 cells of `beta2` and gap, two of them with lessons four times as long, each trained
   from the start to the readout with seeds 0, 1 and 2. For each `beta2` it gives the gap at
   which the preference falls through one half, or says that the gaps run do not bracket it. Full
   size: 54 runs. Quick: 18 runs.
6. `experiments/excess_and_decay.py`: how much excess second moment do the taught rows carry, and
   does it decay at the rate `beta2` sets? It reads the runs of `gap_decides.py`,
   `remove_the_excess.py` and `beta2_sweep.py`, reads the excess when the second lesson arrives,
   fits the decay as a rate, and says what the first lesson left on the other parameters by the
   second onset.
7. `experiments/write_ratio_law.py`: does the ratio of the two lessons' write sizes predict which
   lesson holds? It fits a threshold of each kind, simulated and measured, on `beta2_sweep.py`'s
   runs and tests them on the runs of the other four training scripts. It leaves out, and counts,
   a run that is one of the sweep's own up to the readout, a run that another script's run has
   already tested, and a run that does not show the ordinary task at the readout.

The quick runs, in that order:

    python experiments/gap_decides.py --vocabulary 4096 --seeds 0
    python experiments/remove_the_excess.py --vocabulary 4096 --seeds 0
    python experiments/weaker_second_lesson.py --vocabulary 4096 --seeds 0
    python experiments/without_adam.py --vocabulary 4096 --seeds 0
    python experiments/beta2_sweep.py --vocabulary 4096 --seeds 0
    python experiments/excess_and_decay.py --vocabulary 4096 --seeds 0
    python experiments/write_ratio_law.py --vocabulary 4096 --seeds 0

On one CPU thread, on a machine that was doing other work, they took 34, 30, 33, 23 and 60
minutes for the five that train, and 2 and 3 seconds for the two that read. The times of
`weaker_second_lesson.py` and `without_adam.py` are with the states already made by
`remove_the_excess.py`. The full-size commands are the same without `--vocabulary` and `--seeds`.

## Figures and tables

Each figure and table of the paper has a script in `figures/` that draws it from saved results. A
script computes nothing but layout and colour: every number it shows is a saved value or the value
of a function of the library. It writes into `figures/out/`, which git ignores, and prints the path
of each file it writes. This command draws Figure 1 from the quick run of `gap_decides.py` alone,
the first of the quick commands above:

    python figures/preference_over_training.py --vocabulary 4096 --seeds 0

Every figure script takes the same four options, as in

    python figures/readout_by_gap.py --vocabulary 4096 --seeds 0 --results results --out figures/out/quick

`--vocabulary` and `--seeds` say which runs to draw, as the experiments take them, by default the
full size and every seed of the experiment the script reads. `--results` names the results folder to
read, in place of the folder that `SECOND_MOMENT_PROTECTION_RESULTS` names or the default
`results/`. `--out` names the folder to write into, and makes it if it is missing. At any vocabulary
but the full one, each file name ends with the vocabulary, as in
`readout_by_gap_vocabulary_4096.png`, and every image says on its face which vocabulary and seeds it
was drawn from. An image is a PNG drawn at the width it is printed at, at 300 dots per inch. A table
is written twice from the same rows: as Markdown, and as a LaTeX `tabular`, which needs the
`booktabs` package. No caption is written.

A script stops and writes nothing when a run it needs is not saved. Its message names each
missing run, the folder it looked in, and the commands that make it, with the vocabulary and the
seeds to give. With `--results`, each command sets `SECOND_MOMENT_PROTECTION_RESULTS` to that
folder, so the experiment saves where the script reads. `decay_of_the_excess.py` and
`readout_by_write_ratio.py` draw a table that a reading script saved; each stops the same way when
that table is not saved, when it does not hold one row for each run it draws, as when the reading
script last ran with other seeds, or when a run it draws was saved after it, as when the sweep was
trained again and the reading script was not run again. `readout_by_write_ratio.py` also stops
when the thresholds saved were not fitted on the table it draws, as when `write_ratio_law.py`
stopped after saving the table and before saving the thresholds.

The table below gives each item of the paper, the commands that make its runs, in the order to
run them, and the script that draws it.

| Paper | What it shows | Runs from | Drawn by |
|---|---|---|---|
| Figure 1 | First-lesson preference over training in four panels, a first lesson at step 1,500 or 6,000 and a gap of 300 or 3,000 steps, with both lessons shaded: each seed's curve and the mean over seeds | `python experiments/gap_decides.py` | `figures/preference_over_training.py` |
| Figure 2, left | The second moment of the 256 taught rows at the second lesson's onset, beside the ordinary rows' median and 5th to 95th percentile, at both gaps and for each seed, with the taught rows' median over the ordinary rows' median | `python experiments/gap_decides.py` | `figures/second_moment_at_second_onset.py` |
| Figure 2, right | The decay time of the excess measured in each run of the sweep, between the lessons and after the second, against the time `beta2` sets | `python experiments/beta2_sweep.py`, then `python experiments/excess_and_decay.py` | `figures/decay_of_the_excess.py` |
| Figure 3, left | First-lesson preference at the readout against the simulated write ratio, every cell of the sweep, each seed and the mean, with the threshold fitted on them | `python experiments/beta2_sweep.py`, then `python experiments/write_ratio_law.py` | `figures/readout_by_write_ratio.py` |
| Figure 3, right | First-lesson preference at the readout against the gap, one curve for each `beta2`, with the gap at which each mean falls through one half | `python experiments/beta2_sweep.py` | `figures/readout_by_gap.py` |
| Figure 4 | First-lesson preference at the readout under each of the eight conditions of `remove_the_excess.py`, at both gaps: each seed and the mean | `python experiments/remove_the_excess.py` | `figures/readout_by_condition.py` |
| Table in Appendix A | The readout of every seed untouched, with the cap, with the zero, and with `beta2` 0.99 or 0.9 during the second lesson, at both gaps, with the mean, the difference from the untouched continuation and the decisive share | `python experiments/remove_the_excess.py` | `figures/readout_tables.py` |
| Table in Appendix B | The same for the untouched continuation and the three resets of the optimiser | `python experiments/remove_the_excess.py` | `figures/readout_tables.py` |
| Table in Appendix C | The readout of every seed with a weaker second lesson: loss scales 0.3, 0.1 and 0.03, each untouched, with the cap, and with `beta2` 0.99 or 0.9, at both gaps | `python experiments/weaker_second_lesson.py` | `figures/weaker_second_lesson_table.py` |
| Figure 5 | The second moment at every step of one episode at gap 300, for the first seed given: the taught rows' median untouched and capped, against the ordinary rows' median and their 5th to 95th percentile | `python experiments/remove_the_excess.py` | `figures/second_moment_over_one_episode.py` |

`readout_tables.py` writes the tables of Appendices A and B together, from one set of runs, so it
needs all eight conditions. The other results of the experiments have no figure script: each
experiment prints its headline numbers and saves them.

## Running at full size

Full size needs one CUDA GPU. Install a CUDA build of torch first, with the command that
PyTorch's installation page gives for the machine, and then this package, which keeps the torch
already installed:

    pip install -e ".[test]"

The scripts that train put the model on the GPU when torch sees one, and their first line says
where they train. A model at full size has 134.6 million parameters: its weights, their gradients
and Adam's two moments are four arrays of 0.54 GB each, with working copies beside them.

`remove_the_excess.py`, `weaker_second_lesson.py` and `without_adam.py` continue the complete
state of a run just before its second lesson. Each state is saved once, in `states/`, for all
three: the weights and both of Adam's moments, three arrays of 0.54 GB, 1.6 GB a state. At full
size they make twelve, one for each seed and gap, 19.4 GB in all. The states can be deleted once
the three scripts have run; a script that needs one again makes it again.

`run_all.sh` runs every experiment in the order above, and passes its arguments on to each script:

    ./run_all.sh
    ./run_all.sh --seeds 0 1 2

With no arguments each script runs at full size with all of its seeds. A run already saved is
skipped, and the two reading scripts make their tables again from what is saved, so `run_all.sh` can
be stopped and started again. `beta2_sweep.py` runs seeds 0, 1 and 2 only, so `run_all.sh --seeds`
takes only those: `run_all.sh` reads its arguments with every script before the first run, and a
seed that one of them does not take stops it there, with that script's message.

The work can be shared among several machines. Give each machine its own seeds, the same for
every script that takes them, and run the five scripts that train one by one, in the order above,
for example on the first of three machines:

    python experiments/gap_decides.py --seeds 0 3
    python experiments/remove_the_excess.py --seeds 0 3
    python experiments/weaker_second_lesson.py --seeds 0 3
    python experiments/without_adam.py --seeds 0 3
    python experiments/beta2_sweep.py --seeds 0

Each machine makes the states of its own seeds. Then copy the `results/` folders of every machine
into one: each result is in a folder of its own, named after its key, and results of different
seeds have different keys, so nothing is overwritten. Run the two reading scripts there, once,
with all the seeds, and then the figure scripts.

## Results

Each result is saved in its own folder under `results/<script>/`. It is found by the plain values
of its key, which `result.json` holds beside the code version and the versions of Python, numpy
and torch; each array is a `.npy` file of its own. Set `SECOND_MOMENT_PROTECTION_RESULTS` to keep
results elsewhere. What each script saves, and the key it saves it under:

    gap_decides           run                     vocabulary, seed, first_onset, gap
    remove_the_excess     run                     vocabulary, seed, gap, condition
    weaker_second_lesson  run                     vocabulary, seed, gap, loss_scale, condition
    without_adam          run                     vocabulary, seed, gap, condition, learning_rate
    beta2_sweep           run, probe_pairs_shown  vocabulary, seed, beta2, gap, lesson_steps
    excess_and_decay      one table per source    vocabulary, table
    write_ratio_law       one table per source,   vocabulary, table
                          and the thresholds with
                          the counts of their test
                          and the digest of the
                          table they were fitted on

A run holds the records of every step and evaluation, the mean second moment of every parameter
tensor at the onsets and exits of both lessons, and in `run.changes` a note of what each change
did to it. A table holds one array per column, one entry per run read. The two reading
scripts replace the table of every source that has runs for the seeds they are given. A source
without such runs keeps the table an earlier call saved, and the script says so. Results are read
back by their key:

    from second_moment_protection.results import load
    from second_moment_protection.schedule import Schedule
    from second_moment_protection.statistics import preference_at

    run = load("remove_the_excess", vocabulary=4096, seed=0, gap=300, condition="cap")["run"]
    print(preference_at(run, Schedule(**run.schedule).readout), run.changes[0]["lowered"])
    table = load("excess_and_decay", vocabulary=4096, table="gap_decides")
    print(table["gap"], table["rate"], table["time_constant"])

`training.state_before_second_lesson` saves the complete state at the second lesson's onset in
`states/`; set `SECOND_MOMENT_PROTECTION_STATES` to keep states elsewhere. A state is found by its
seed, vocabulary, schedule and optimiser settings, so the three scripts that continue a state make
each one once. States are working files and can be deleted.

A saved result or state is found by its settings, not by the code that made it. After changing
the library, delete `results/` and `states/`, or what is saved there is reused. A saved run whose
schedule or optimiser differs from what a script asks for under the same key stops the script,
with a message that names its folder.

## Citation

```bibtex
@inproceedings{biswas2026recent,
  title = {Recent Training Is Protected by {A}dam's Second Moment},
  author = {Biswas, Shrey},
  booktitle = {OPT 2026: Optimization for Machine Learning (NeurIPS 2026 Workshop)},
  year = {2026}
}
```

## Licence

The code is under the MIT licence, in [LICENSE](LICENSE). The paper (`paper.pdf`) and the poster
(`poster.png`) are not part of the software and are not under the MIT licence; their copyright
stays with the author.

## Poster

![The poster: Recent training is protected by Adam's second moment](poster.png)
