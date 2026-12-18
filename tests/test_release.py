from __future__ import annotations

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from tools import check_release_tag as release
from tools.check_changelog import check_changelog
from tools.check_dist import check_dist

SHA = "c" * 40
TAG = "v0.15.0a1"


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    monkeypatch.chdir(tmp_path)
    Path("release-notes.md").write_text("Changes for users")
    github = Mock()
    github.existing = ""
    github.run_info = {
        "databaseId": 123,
        "headSha": SHA,
        "status": "completed",
        "conclusion": "success",
        "url": "https://github.com/example/run",
    }
    github.jobs = [
        {"name": name, "status": "completed", "conclusion": "success"}
        for name in (
            "unittests (3.11, lowest-direct)",
            "unittests (3.15, highest)",
            "lint-and-format (3.14)",
            "typecheck (3.14)",
        )
    ]

    def read(*args: str) -> str:
        if args[:2] == ("git", "rev-parse"):
            return SHA
        if args[:3] == ("gh", "api", "--paginate"):
            return github.existing
        if args[:2] == ("gh", "api"):
            return SHA
        if args[:3] == ("gh", "run", "list"):
            assert args[args.index("--commit") + 1] == SHA
            assert args[args.index("--event") + 1] == "push"
            assert "--status" not in args
            return json.dumps([github.run_info])
        if args[:3] == ("gh", "run", "view"):
            return json.dumps({"jobs": github.jobs})
        raise AssertionError(args)

    monkeypatch.setattr(release, "output", read)
    monkeypatch.setattr(release.subprocess, "run", github)
    return github


@pytest.mark.parametrize("suffix", ["", "a1", "b2", "rc1"])
def test_draft_and_test_upload(
    suffix: str, github: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    tag = f"v0.15.0{suffix}"
    monkeypatch.setattr(sys, "argv", ["check", tag, "--release"])
    release.main()
    command = github.call_args.args[0]
    assert command[:4] == ["gh", "release", "create", tag]
    assert {"--draft", "--verify-tag", "--notes-file"} <= set(command)
    assert ("--prerelease" in command) == bool(suffix)

    Path("release-notes.md").unlink()
    monkeypatch.setattr(sys, "argv", ["check", tag, "--test-release"])
    release.main()
    github.assert_called_with(
        ["gh", "workflow", "run", "release.yml", "--ref", tag], check=True
    )


@pytest.mark.parametrize(
    "tag",
    [
        "",
        "main",
        "0.15.0",
        "v0.15",
        "v01.2.3",
        "v0.15.0rc01",
        "v0.15.0-alpha.1",
        "v0.15.0.dev1",
        "v0.15.0.post1",
        "v0.15.0\n",
    ],
)
def test_invalid_tag(tag: str) -> None:
    with pytest.raises(SystemExit, match="Invalid tag"):
        release.check_tag(tag)


def test_release_notes(
    github: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["check", TAG, "--release"])
    Path("release-notes.md").write_text("  \n")
    with pytest.raises(SystemExit, match="release-notes.md"):
        release.main()
    github.existing = "true\thttps://example.org/draft"
    release.main()
    assert "https://example.org/draft" in capsys.readouterr().out
    github.existing = "false\thttps://example.org/published"
    with pytest.raises(SystemExit, match="Already published"):
        release.main()
    github.assert_not_called()


@pytest.mark.parametrize("action", ["--release", "--test-release"])
def test_required_tests(
    action: str, github: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["check", TAG, action])
    github.run_info["headSha"] = "d" * 40
    with pytest.raises(SystemExit, match="No Test run"):
        release.main()
    github.run_info.update(headSha=SHA, status="in_progress")
    with pytest.raises(SystemExit, match="in_progress"):
        release.main()
    github.run_info.update(status="completed", conclusion="failure")
    with pytest.raises(SystemExit, match="failure"):
        release.main()
    github.run_info.update(conclusion="success")
    job = github.jobs.pop()
    with pytest.raises(SystemExit, match="typecheck.*missing"):
        release.main()
    github.jobs.append(job)
    job["conclusion"] = "skipped"
    with pytest.raises(SystemExit, match="typecheck.*skipped"):
        release.main()
    github.assert_not_called()
    job["conclusion"] = "success"
    release.main()
    github.assert_called_once()


@pytest.mark.parametrize("tag, prerelease", [(TAG, True), ("v0.15.0", False)])
def test_actions_validates_release(
    tag: str, prerelease: bool, github: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["check", tag, "--ci"])
    monkeypatch.setenv("GITHUB_EVENT_NAME", "release")
    monkeypatch.setenv("GITHUB_EVENT_PATH", "event.json")
    monkeypatch.setenv("GITHUB_SHA", SHA)
    monkeypatch.setenv("GITHUB_REF", f"refs/heads/{tag}")
    with pytest.raises(SystemExit, match="tag ref"):
        release.main()
    monkeypatch.setenv("GITHUB_REF", f"refs/tags/{tag}")
    for flag in (not prerelease, prerelease):
        Path("event.json").write_text(
            json.dumps(
                {
                    "action": "published",
                    "release": {"tag_name": tag, "prerelease": flag},
                }
            )
        )
        if flag != prerelease:
            with pytest.raises(SystemExit, match="prerelease flag"):
                release.main()
        else:
            release.main()
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_SHA", "d" * 40)
    with pytest.raises(SystemExit, match="Remote"):
        release.main()
    github.assert_not_called()


@pytest.mark.parametrize("bad", ["wheel", "source"])
def test_distribution_metadata(tmp_path: Path, bad: str) -> None:
    stem = "mizani-0.15.0"
    good = b"Name: mizani\nVersion: 0.15.0\n"
    fallback = b"Name: mizani\nVersion: 999\n"
    with zipfile.ZipFile(tmp_path / f"{stem}-py3-none-any.whl", "w") as z:
        z.writestr(
            f"{stem}.dist-info/METADATA", fallback if bad == "wheel" else good
        )
    with tarfile.open(tmp_path / f"{stem}.tar.gz", "w:gz") as tar:
        metadata = fallback if bad == "source" else good
        info = tarfile.TarInfo(f"{stem}/PKG-INFO")
        info.size = len(metadata)
        tar.addfile(info, io.BytesIO(metadata))
    with pytest.raises(SystemExit, match="999"):
        check_dist(tmp_path, "0.15.0")


def test_incomplete_history(tmp_path: Path) -> None:
    (tmp_path / "changelog").mkdir()
    (tmp_path / "changelog/index.html").touch()
    url = "https://github.com/has2k1/mizani/releases/tag/"
    (tmp_path / "changelog.html").write_text(
        f'<a href="{url}v0.15.0">GitHub</a>'
    )
    with pytest.raises(SystemExit, match="v0.9.3"):
        check_changelog(tmp_path, {url + "v0.9.3", url + "v0.15.0"}, "v0.15.0")
