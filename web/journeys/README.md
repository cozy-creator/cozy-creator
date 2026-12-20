# Canvas video smoke test

Use a running Calcifer with its development web UI, a ready remote GPU you control, and the normal `cozy` CLI. Install the pinned dependencies with `pnpm --dir web/journeys install --frozen-lockfile` and download Chromium once with `pnpm --dir web/journeys exec playwright install chromium`.

Run from the repository root with the name from `cozy machine ls`.

```sh
COZY_JOURNEY_MACHINE=your-remote-machine COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke
```

The test uses an existing GPU and can incur costs. It does not rent or terminate a machine. It creates an encrypted scratch project, pins it to that one machine, and adds an empty LTX-2.5 video card through the CLI. Chromium pans the board, opens the card, turns off speculative rewriting, types the prompt and clicks Render. A fresh seed exercises actual generation. The test checks run placement and execution, clicks Play, measures video time and pixel variation, and fails on console errors, uncaught exceptions and HTTP 5xx responses.

Screenshots are in `web/journeys/artifacts/screenshots/canvas-smoke/`. The JSON Playwright report includes the run receipt. Set `COZY_JOURNEY_ARTIFACTS` to an absolute directory to keep evidence for separate runs. The scratch project is locked and removed on exit. The command is separate from the regular test matrix so running the other specs will not start this paid smoke.

## Rapid typing check

Run `COZY_UI_URL=http://127.0.0.1:8818 agent-run --mem 3G -- pnpm --dir web/journeys smoke:typing` to check the shared keyboard and draft-save path without inference. It types the same 104 characters into a new plain text card with no key delay and verifies the saved value through `cozy get`.

An early video smoke attempt with zero key delay hit React's maximum update depth in Focus after choosing Off (Raw) and typing the whole prompt, before Render. The stack went through the draft callback in AssetEdit, then CanvasStore.setDraft, applyOverlayEvent and notify. The plain text control passed on the same setup. Video with 65 ms key spacing passed. The unpaced video issue remains open. To reproduce it on a dedicated remote machine, use the same empty LTX-2.5 card and Off (Raw) control, send the original prompt through Playwright keyboard.type without a delay, and inspect the console and page errors before rendering.
