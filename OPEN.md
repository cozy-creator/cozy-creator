# Open Release Candidate

**Open RC branch:** `rc/0.1.0`
**Target release:** `v0.1.0` (workspace dev version: `0.1.0-dev`, rolling prerelease: `rc-0.1.0`)

> Owner decision (2026-12-28): "I htink we're going to just have one release, which is v0.1.0 that we're working on right now", "I also think we should get v0.30 out (as v0.1.0) as soon as possible."
> Owner decision (2026-12-20): "What should have happened is that each RC was merged into master, and a release was cut off of that, not from its own separate branches. We've got to fix this up."

## Release Flow

Only one release candidate branch (`rc/X.Y.Z`) is open at a time. There are **no `release/*` branches**.

1. **Feature work (`feature -> rc/X.Y.Z`):**
   - All feature and fix PRs target the open `rc/X.Y.Z` branch, never `master`.
   - PR CI runs the fast build + lint checks; pushes to `rc/X.Y.Z` run `rc-dev.yaml` (publishing `vX.Y.Z-rc.N` onto the rolling `rc-X.Y.Z` prerelease) and D5 verification.
2. **Release cut (`rc/X.Y.Z -> master -> tag vX.Y.Z`):**
   - Open one `rc/X.Y.Z -> master` PR that runs the full qualification suite (including GPU journeys).
   - Once merged into `master`, tag `vX.Y.Z` directly on `master`.
   - Dispatch `.github/workflows/cozy-publish.yaml` from `refs/tags/vX.Y.Z` to publish the release candidate prerelease, then promote it via `.github/workflows/cozy-promote.yaml`.
3. **Roll to the next RC (`master -> rc/X.Y+1.0`):**
   - Immediately open `rc/X.Y+1.0` from `master` with workspace versions set to `X.Y+1.0-dev` (and SDKs to `X.Y+1.0`).
   - Update this `OPEN.md` to name `rc/X.Y+1.0` as the single open RC branch.
   - Delete the old `rc/X.Y.Z` branch.
4. **Hotfixes (`tag -> hotfix/* -> master -> open RC`):**
   - Branch `hotfix/*` from the shipped `vX.Y.Z` tag on `master`, merge into `master`, tag `vX.Y.(Z+1)` on `master`, publish/promote from that tag, and merge `master` into the open `rc/*` branch.

## Enforced Code Guards

- `.github/workflows/rc-dev.yaml`:
  - Refuses building `X.Y.Z-rc.N` once release tag `vX.Y.Z` exists.
  - Atomically reserves `refs/tags/vX.Y.Z-rc.N` in `changed` before `build` starts (idempotent per commit SHA, retrying `N+1` on 422 races) and verifies the tag in `publish`.
  - Verifies the full binary `--version` string matches `${VER}-rc.${RC_NUMBER}+g${SHA:0:8}` so `Cargo.toml` vs branch mismatches fail immediately.
- `.github/workflows/cozy-publish.yaml` & `.github/workflows/cozy-promote.yaml`:
  - Refuse publishing or promoting any versioned release tag whose commit is not an ancestor of `master`.
