---
name: prepare-release
description: Prepare Mizani release notes and a draft GitHub release for an explicit version. Use for stable releases, alphas, betas and release candidates. Leave publication to the maintainer.
---

# Mizani release preparation

## Target

1. Confirm the version, for example `0.15.0a1`. Prefix it with one `v`
   and run `make check-tag TAG="$tag"`. Ask for a missing version.
2. Fetch the tags and `origin/main`. Resolve the requested commit or the
   tip of `origin/main` to a full SHA and use it throughout. Confirm that
   the repository selected by `gh` matches the push destination.
3. Check that the release workflow on both the target and the default
   branch publishes on GitHub release publication. Stop if a tag push
   could publish a package.
4. Inspect the exact local and remote tag, any existing release and any
   draft. Stop on a conflicting tag or a published release. Preserve the
   maintainer's draft and local edits.

## Comparison

List GitHub releases with `gh api --paginate 'repos/{owner}/{repo}/releases?per_page=100'`.
Exclude drafts. Consider only earlier versions whose commits are ancestors
of the target. A pushed tag alone says nothing about publication.

- Compare a final release or the first prerelease with the preceding
  stable release. Include all changes since that stable version.
- Compare a later prerelease with the last published prerelease of the
  same major, minor and patch version.

Review the diff, commits, tests, linked issues and pull requests in that
range. Check dependency and Python requirements. For the first 0.15 release
also consult the upcoming section in
`git show 4d42c80:docs/changelog/index.qmd`. Verify each item against the
diff, including the minimum supported Python version.

## Notes and review

Write `release-notes.md` in the repository root. Explain the effects on
users and give migration advice for breaking changes. Use standard
Markdown with inline code and absolute links. Group entries under
`## API Changes`, `## Enhancements` and `## Bug Fixes` as needed.
Omit empty sections, the version heading and the date. Credit
contributors and link relevant issues.

Show the proposed tag, full SHA, comparison range, notes and outstanding
concerns. Check the latest push runs of `testing.yml` and `docs.yml` with
`gh run list --event push --commit "$sha"`. Use the documentation run's
preview artefact with `uv run --no-sync great-docs preview --run ID --use-gh`.
Report missing or unsuccessful checks and stop before preparing a remote
draft if required tests have not passed.

## Draft

Only perform the remote actions the maintainer has authorised.

1. Sign the tag with `git tag -s "$tag" "$sha" -m "Version $version"`
   or verify an existing signed tag points to the reviewed commit.
   Push only that tag with `git push origin "refs/tags/$tag"`. Never move
   an existing tag.
2. Run `make test-release TAG="$tag"` only when a TestPyPI upload is
   requested. Check the dispatched run and report its outcome.
3. Run `make release TAG="$tag"` to create the draft. Confirm the tag,
   notes and prerelease flag on GitHub. Return the draft URL and leave
   **Publish release** to the maintainer.
