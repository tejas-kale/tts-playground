# CI on GitHub Actions

`.github/workflows/ci.yml` runs `uv sync --locked` and `uv run pytest -q` on Python 3.12 (Ubuntu) for every push to
`main` and every pull request (docs-only changes are skipped).

## Merge gate

`.github/workflows/merge-gate.yml` sets a commit status named `merge-gate` on every PR; the `protect-main` ruleset
requires it. Every PR event runs `.github/workflows/pr-event.yml`; when it or CI finishes, `merge-gate` starts through
`workflow_run`, which always runs `.github/scripts/merge-gate.sh` from `main`, never code from the PR.

| PR | `merge-gate` |
|---|---|
| Any branch other than `agent/<agent>/issue-<n>` | success within a minute: merge by hand |
| From a fork | none (`workflow_run` gets no PR for forks): land with the command below |
| `agent/…` without `review-addressed` | pending |
| `agent/…` with `review-addressed` | squash-merges when review trail, paths, and CI pass; otherwise failure, `needs-human`, and an @-mention |

To land a PR the gate stopped, after reading it: `gh workflow run merge-gate -R tejas-kale/tts-playground -f pr=<n>`.
