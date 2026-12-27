#
# Copyright 2019-2026 the kikuchipy developers
#
# SPDX-License-Identifier: BSD-3-Clause
#
"""Print historical line additions per contributor, in descending order.

Notebook files are excluded, co-authors are credited, and contributor
names are merged using .mailmap. Use this to check the order of
``credits`` in src/kikuchipy/__init__.py.

Run with::

    python scripts/git_line_additions.py
"""

from pathlib import Path
import subprocess

REPOSITORY = Path(__file__).resolve().parents[1]


def run_git(*args: str) -> str:
    """Return the output of a git command run in this repository."""
    process = subprocess.run(
        ["git", *args],
        cwd=REPOSITORY,
        capture_output=True,
        check=True,
        encoding="utf-8",
    )
    return process.stdout


def git_line_additions() -> dict[str, int]:
    """Return the number of lines added per contributor in the git
    history.

    Returns
    -------
    additions
        Number of lines added per contributor, sorted in descending
        order.

    Notes
    -----
    Every line added in a commit counts, also if it was later changed or
    removed. All lines in a renamed file count as added. Merge commits,
    notebooks, and binary files are not counted.

    The author and all co-authors of a commit are each credited with all
    lines added, as in GitHub's contributor graph.
    """
    # Contributors to a commit are separated by tabs
    co_authors = "%(trailers:key=Co-authored-by,valueonly,separator=%x09)"
    log = run_git(
        "log",
        "--no-merges",
        "--no-renames",
        "--numstat",
        f"--format=@%an <%ae>%x09{co_authors}",
        "--",
        ":!*.ipynb",
    )

    names = {}
    additions = {}
    contributors = set()
    for line in log.splitlines():
        if line.startswith("@"):
            contributors = set()
            for contact in line[1:].split("\t"):
                if not contact:
                    continue
                if contact not in names:
                    # Git does not apply .mailmap to co-authors in the
                    # log, so look up all names here
                    mapped = run_git("check-mailmap", contact).strip()
                    names[contact] = mapped.rpartition(" <")[0]
                contributors.add(names[contact])
            for name in contributors:
                additions.setdefault(name, 0)
        elif line:
            # Added, deleted and path, separated by tabs. The number of
            # added lines is "-" for binary files.
            added = line.split("\t")[0]
            if added != "-":
                for name in contributors:
                    additions[name] += int(added)

    return dict(sorted(additions.items(), key=lambda item: item[1], reverse=True))


if __name__ == "__main__":
    for contributor, n_lines in git_line_additions().items():
        print(f"{n_lines:>7} {contributor}")
