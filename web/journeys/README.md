# Canvas video smoke test

Use a running Calcifer with its development web UI, a ready remote GPU you control, and the normal `cozy` CLI. Install the pinned dependencies with `pnpm --dir web/journeys install --frozen-lockfile` and download Chromium once with `pnpm --dir web/journeys exec playwright install chromium`.

Run from the repository root with the name from `cozy machine ls`.

```sh
COZY_JOURNEY_MACHINE=your-remote-machine COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke
```

The test uses an existing GPU and can incur costs. It does not rent or terminate a machine. It creates an encrypted scratch project, pins it to that one machine, and adds an empty video card through the CLI. Chromium pans the board, opens the card, turns off speculative rewriting, types the prompt and clicks Render. A fresh seed exercises actual generation. The test checks run placement and execution, clicks Play, measures video time and pixel variation, and fails on console errors, uncaught exceptions and HTTP 5xx responses.

Screenshots are in `web/journeys/artifacts/screenshots/canvas-smoke/`. The JSON Playwright report includes the run receipt. Set `COZY_JOURNEY_ARTIFACTS` to an absolute directory to keep evidence for separate runs. The scratch project is locked and removed on exit. The command is separate from the regular test matrix so running the other specs will not start this paid smoke.

## Rapid typing check

Run `COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke:typing` to check the shared keyboard and draft-save path without inference. It tests both a plain text card and an empty video card in Focus, whose prompt is sent as it's written, with zero key delay, and verifies the saved values through `cozy get`. A third case makes a range on a video's timeline and types at once, which needs `ffmpeg`.

This guards against React's update-depth limit: an effect that sets state on every typed character once made `CanvasStore.notify` throw after 50 of them.

## Rewrite drawer check

`COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke:rewrite` checks a box's rewritten prompt in Focus: it's only read, one box can skip it, it goes when anything it was written from changes, each model has its own, and it waits for a mentioned box that isn't made. The rewriter's answers are stubbed, so nothing runs on a machine. It needs `ffmpeg`.

## On GitHub, for a branch

`gh workflow run journeys.yaml --ref rc/<x.y.z> -f ref=<branch>` runs the journeys that need no GPU, and `gh workflow run ci.yaml --ref rc/<x.y.z> -f ref=<branch>` the whole suite. They go on the RC and test the branch as it is pushed, so they read the RC's caches: a run on the branch can't, and takes 5 minutes longer or so. Only a change to one of the two workflows itself needs `--ref <branch>`, without `ref`.
