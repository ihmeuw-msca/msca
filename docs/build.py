"""Build the documentation site, with one copy of the pages per version.

The versions are the latest patch release of every minor series, taken from
the git tags. Each one is checked out and built with the ``conf.py``,
``_templates`` and ``_static`` of the commit this script starts from. Run it from the
``docs`` folder with a clean working tree.

"""

import os
import re
import subprocess
from pathlib import Path

FIRST_VERSION = (0, 1, 0)
"""Oldest version to build, earlier releases have no documentation."""

Version = tuple[int, int, int]


def run(command: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(command, shell=True, check=True, **kwargs)


def get_output(command: str) -> str:
    return run(command, capture_output=True, text=True).stdout.strip()


def get_versions(tags: list[str]) -> list[str]:
    """Latest patch release of every minor series, newest first."""
    latest: dict[tuple[int, int], Version] = {}
    for tag in tags:
        match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag)
        if match is None:
            continue
        version = (int(match[1]), int(match[2]), int(match[3]))
        if version < FIRST_VERSION:
            continue
        latest[version[:2]] = max(version, latest.get(version[:2], version))
    return [
        ".".join(map(str, version))
        for version in sorted(latest.values(), reverse=True)
    ]


def build_doc(version: str, start: str) -> None:
    print(f"Build {version}", flush=True)
    run(f"git checkout --quiet v{version}")
    try:
        run(f"git checkout {start} -- conf.py _templates _static")
        run("make html")
        run(f"mv _build/html pages/{version}")
        run("rm -rf _build")
    finally:
        # the working tree was clean at the start, nothing is lost
        run(f"git checkout --quiet --force {start}")


def build_init_page(version: str) -> None:
    Path("pages/index.html").write_text(
        "<!doctype html>\n"
        f'<meta http-equiv="refresh" content="0; url=./{version}/">'
    )


if __name__ == "__main__":
    if get_output("git status --porcelain --untracked-files=no"):
        raise SystemExit("The working tree has changes, commit or stash them.")

    # the branch, or the commit when on a tag, to take conf.py, _templates
    # and _static from and to return to after each build
    start = get_output("git symbolic-ref --quiet --short HEAD || true")
    start = start or get_output("git rev-parse HEAD")

    versions = get_versions(get_output("git tag --list").split())
    if not versions:
        raise SystemExit("No version tags found, run `git fetch --tags`.")
    print(f"Versions: {versions}", flush=True)

    # versions listed in the sidebar menu, see conf.py
    os.environ["MSCA_DOCS_VERSIONS"] = ",".join(versions)

    run("rm -rf pages _build")
    run("mkdir pages")
    for version in versions:
        build_doc(version, start)

    # initial page redirects to the latest version
    build_init_page(versions[0])
