"""The two arguments every experiment script takes: the vocabulary and the seeds.

`check_arguments` refuses a vocabulary the task cannot hold and seeds that are not among those a
script runs. `parser` builds the command-line parser of the two, `--vocabulary` and `--seeds`,
whose `--help` shows a script's whole docstring; the figure scripts add their own options to it.
`from_command_line` reads the two with it, and ends the script with a usage message for a value
`check_arguments` refuses.
"""

import argparse
from collections.abc import Sequence

from .task import FULL_VOCABULARY, row_count


def check_arguments(vocabulary: int, seeds: Sequence[int], allowed: Sequence[int]) -> None:
    """ValueError for a vocabulary that is not a multiple of 8 of at least 256, or for seeds that
    are not one or more distinct values from `allowed`, the seeds a script runs."""
    row_count(vocabulary)  # raises ValueError naming the vocabularies allowed
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(allowed):
        raise ValueError(
            f"seeds must be one or more distinct values from {tuple(allowed)}, got {tuple(seeds)}"
        )


def parser(description: str, allowed: Sequence[int]) -> argparse.ArgumentParser:
    """The parser of the two arguments every script takes: --vocabulary, by default the full
    size, and --seeds, one or more of `allowed` and by default all of them.

    `description` is a script's docstring, which --help and -h show whole, as it is written
    (argparse.RawDescriptionHelpFormatter), before the arguments."""
    made = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    made.add_argument(
        "--vocabulary",
        type=int,
        default=FULL_VOCABULARY,
        metavar="V",
        help=f"tokens per vocabulary (default: {FULL_VOCABULARY})",
    )
    made.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(allowed),
        choices=allowed,
        metavar="S",
        help=f"one or more of {', '.join(str(seed) for seed in allowed)} (default: all of them)",
    )
    return made


def from_command_line(description: str, allowed: Sequence[int]) -> tuple[int, list[int]]:
    """The vocabulary and the seeds given on the command line: `--vocabulary`, by default the
    full size, and `--seeds`, one or more of `allowed` and by default all of them.

    `description` is a script's docstring, which --help shows whole. A value `check_arguments`
    refuses ends the script with the usage message and exit status 2."""
    made = parser(description, allowed)
    arguments = made.parse_args()
    try:
        check_arguments(arguments.vocabulary, arguments.seeds, allowed)
    except ValueError as error:
        made.error(str(error))
    return arguments.vocabulary, arguments.seeds
