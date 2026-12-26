# Canvas video smoke test

Use a running Calcifer with its development web UI, a ready remote GPU you control, and the normal `cozy` CLI. Install the pinned dependencies with `pnpm --dir web/journeys install --frozen-lockfile` and download Chromium once with `pnpm --dir web/journeys exec playwright install chromium`.

Run from the repository root with the name from `cozy machine ls`.

```sh
COZY_JOURNEY_MACHINE=your-remote-machine COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke
```

The test uses an existing GPU and can incur costs. It does not rent or terminate a machine. It creates an encrypted scratch project, pins it to that one machine, and adds an empty video card through the CLI. Chromium pans the board, opens the card, turns off speculative rewriting, types the prompt and clicks Render. A fresh seed exercises actual generation. The test checks run placement and execution, clicks Play, measures video time and pixel variation, and fails on console errors, uncaught exceptions and HTTP 5xx responses.

Screenshots are in `web/journeys/artifacts/screenshots/canvas-smoke/`. The JSON Playwright report includes the run receipt. Set `COZY_JOURNEY_ARTIFACTS` to an absolute directory to keep evidence for separate runs. The scratch project is locked and removed on exit. The command is separate from the regular test matrix so running the other specs will not start this paid smoke.

## Rapid typing check

Run `COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke:typing` to check the shared keyboard and draft-save path without inference. It tests both a plain text card and an empty video card in Focus with `Off (Raw)` and zero key delay (plus copying and continuing to type), and verifies the saved values through `cozy get`. A third case makes a range on a video's timeline and types at once, which needs `ffmpeg`.

This guards against the React maximum-update-depth regression seen during early zero-delay video smoke runs, where `CopyPromptButton`'s `useEffect([text])` scheduled a `DefaultLane` `setCopied(false)` update on each `SyncLane` `CanvasStore.setDraft` commit until React's 50-update depth guard threw inside `CanvasStore.notify`.

## Rewrite drawer check

`COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke:rewrite` checks a box's rewritten prompt in Focus: it's only read, one box can skip it, it goes when anything it was written from changes, and it waits for a mentioned box that isn't made. The rewriter's answers are stubbed, so nothing runs on a machine. It needs `ffmpeg`.
