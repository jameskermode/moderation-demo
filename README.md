# moderation-demo

A score-moderation utility for a cohort's raw marks. Supports two target
distributions:

- **`(mean, std)`** — linear affine rescale.
- **Empirical CDF** — quantile map against a reference sample (e.g. a
  prior cohort).

Both are wrapped in a piecewise-linear interpolator anchored at
`(0, 0)` and `(100, 100)`, so rank order is preserved, the map is
monotone non-decreasing across the full mark range, and endpoints
stay pinned when requested. Ships with Moodle-CSV I/O, Q-Q +
histogram-overlay diagnostics, and a `moderate` CLI.

## Why this repo exists

Companion code for the *"Here's one I made earlier"* slide of
**AI-assisted coding, assessment design, and the agentic AI era**
(Oxford Brookes · AI & Data Analysis Network, 6 May 2026). The whole
package was built live in a single ~14-minute Claude Code session
(Opus 4.7, 1M context) with red/green TDD and a single up-front
clarifying round for design choices — the slide pulls out which
decisions the agent negotiated up front vs. made itself, and the
session's token / cost / energy numbers.

## Quickstart

```bash
uv sync --extra dev
uv run pytest             # 30 tests, all green
uv run moderate --help
```

Example — moderate a gradebook to a target `(mean, std)`, emit
diagnostics:

```bash
uv run moderate tests/fixtures/moodle_sample.csv \
    --target-mean 55 --target-std 12 \
    --output out.csv --plots-dir plots/
```

Or match a reference cohort's empirical CDF:

```bash
uv run moderate tests/fixtures/moodle_sample.csv \
    --target-sample tests/fixtures/prior_cohort.csv \
    --target-column Grade --output out.csv
```

## Spec invariants (all enforced by the test suite)

1. Spearman rank correlation between raw and moderated marks is
   exactly `1.0`.
2. `|moderated.mean() - target_mean| <= 0.1`.
3. Endpoints fixed when configured: `0 -> 0`, `100 -> 100`.
4. Monotone non-decreasing on a 1001-point grid across `[0, 100]`.
