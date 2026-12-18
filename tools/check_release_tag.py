"""Check a Mizani release tag and the tests on its commit"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

NUMBER = r"(?:0|[1-9][0-9]*)"
TAG = re.compile(rf"v{NUMBER}\.{NUMBER}\.{NUMBER}((?:a|b|rc){NUMBER})?")
REPO = "repos/{owner}/{repo}"
NOTES = Path("release-notes.md")


def check_tag(tag: str) -> bool:
    """Return whether a valid release tag denotes a prerelease"""
    match = TAG.fullmatch(tag)
    if not match:
        raise SystemExit(
            f"Invalid tag {tag!r}. Expected vMAJOR.MINOR.PATCH, optionally "
            "followed by aN, bN or rcN (for example v0.15.0a1)."
        )
    return bool(match[1])


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def check_tests(commit: str) -> None:
    """Require the latest push run on this exact commit to pass in full"""
    runs = json.loads(
        output(
            "gh",
            "run",
            "list",
            "--workflow",
            "testing.yml",
            "--event",
            "push",
            "--commit",
            commit,
            "--limit",
            "1",
            "--json",
            "databaseId,headSha,status,conclusion,url",
        )
    )
    if not runs or runs[0]["headSha"] != commit:
        raise SystemExit(f"No Test run for {commit}. Push it to a branch.")
    run = runs[0]
    print(f"Test run for {commit}: {run['url']}", flush=True)
    if run["status"] != "completed":
        raise SystemExit(f"Tests are {run['status']}. Retry when complete.")

    jobs = json.loads(
        output("gh", "run", "view", str(run["databaseId"]), "--json", "jobs")
    )["jobs"]
    failed = [
        f"{job['name']} ({job['conclusion'] or job['status']})"
        for job in jobs
        if job["status"] != "completed" or job["conclusion"] != "success"
    ]
    # The Python versions change as the supported range advances.
    required = {
        "unittests (lowest-direct)",
        "unittests (highest)",
        "lint-and-format",
        "typecheck",
    }
    names = {
        re.sub(
            r" \(3\.\d+(?:, (.+))?\)$",
            lambda m: f" ({m[1]})" if m[1] else "",
            job["name"],
        )
        for job in jobs
    }
    failed.extend(f"{name} (missing)" for name in sorted(required - names))
    if failed or run["conclusion"] != "success":
        raise SystemExit(f"Test run {run['conclusion']}: {', '.join(failed)}")


def check_remote(tag: str, commit: str) -> None:
    """Resolve the remote tag to its commit, including annotated tags"""
    print(f"Checking {tag} at {commit}", flush=True)
    remote = output(
        "gh", "api", f"{REPO}/commits/refs/tags/{tag}", "--jq", ".sha"
    )
    if remote != commit:
        raise SystemExit(f"Remote {tag} points to {remote}, expected {commit}")
    check_tests(commit)


def check_event(tag: str, prerelease: bool) -> None:
    if os.environ["GITHUB_REF"] != f"refs/tags/{tag}":
        raise SystemExit(f"Expected a tag ref for {tag}")
    event = os.environ["GITHUB_EVENT_NAME"]
    if event == "release":
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
        release = payload["release"]
        if payload["action"] != "published" or release["tag_name"] != tag:
            raise SystemExit(f"Expected a published release for {tag}")
        if release["prerelease"] is not prerelease:
            raise SystemExit(f"GitHub prerelease flag disagrees with {tag}")
    elif event != "workflow_dispatch":
        raise SystemExit(f"Unexpected publication event {event}")
    check_remote(tag, os.environ["GITHUB_SHA"])


def draft(tag: str, prerelease: bool) -> None:
    """Preserve a maintainer's edits if the release already exists"""
    existing = output(
        "gh",
        "api",
        "--paginate",
        f"{REPO}/releases?per_page=100",
        "--jq",
        f'.[] | select(.tag_name == "{tag}") | [.draft,.html_url] | @tsv',
    )
    if existing:
        is_draft, url = existing.split("\t", 1)
        if is_draft != "true":
            raise SystemExit(f"Already published: {url}")
        print(f"Existing draft: {url}")
        return
    if not NOTES.is_file() or not NOTES.read_text().strip():
        raise SystemExit(f"Write the release notes in {NOTES} first.")
    args = [
        "gh",
        "release",
        "create",
        tag,
        "--draft",
        "--verify-tag",
        "--title",
        tag,
        "--notes-file",
        str(NOTES),
    ]
    if prerelease:
        args.append("--prerelease")
    subprocess.run(args, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--release", action="store_true")
    action.add_argument("--test-release", action="store_true")
    action.add_argument("--ci", action="store_true")
    args = parser.parse_args()
    tag = args.tag
    prerelease = check_tag(tag)
    if args.ci:
        check_event(tag, prerelease)
    elif args.release or args.test_release:
        commit = output(
            "git", "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"
        )
        check_remote(tag, commit)
        if args.release:
            draft(tag, prerelease)
        else:
            subprocess.run(
                ["gh", "workflow", "run", "release.yml", "--ref", tag],
                check=True,
            )
            print(
                f"Requested TestPyPI upload for {tag}. Check the Release run."
            )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
