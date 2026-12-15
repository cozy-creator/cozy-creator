# Crossing · external editing trial

[XS-246](https://github.com/cozy-creator/tracker/blob/master/tracker/cross-cutting/xs-246-external-agent-usability.md)
asks whether an unfamiliar client can finish a film through Cozy's public CLI.
This first exercise isolates discovery, take selection, editing and recovery.
It measures neither generation quality nor the full creative workflow.

## Reproduce the CLI check

Use a disposable Linux account with a matching installed CLI and Calcifer,
Python 3 and FFmpeg with libx264 and AAC. Run from this checkout with a
scratch directory outside it.

```sh
export COZY=/absolute/path/to/cozy
scratch=$(mktemp -d "$HOME/crossing-test.XXXXXXXX")
bash e2e/cli/external-agent-workflow.sh "$scratch"
```

The Linux `agent_api` test runs this command. It creates and removes its own
unencrypted fixture project. It discovers the installed guide and schemas,
reads pinned take facts, previews changes, applies and reverses a substitution,
then submits one local timeline. The submitter exits. A zero-budget observer
can see either pending work or a fast completion. A new process must recover
the same job and sole output. The check decodes the actual export, including
frames 47, 48 and 95, and checks for sound. No client, model or rental runs.

For a regression pair, run this same script with a CLI missing the durable
render command and then with it restored, each in its own test account. Record
the two exact builds, failing check, exit codes and passing checks. A setup
failure does not demonstrate a regression.

## Hand off to independent clients

1. Before seeing results, pin this commit, [brief](../e2e/cli/external-agent-brief.md),
   rubric below, installed CLI and Calcifer builds, FFmpeg version, hardware,
   cache state and permissions. No extra handbook. Use at least two clean
   clients, for example OpenCode with a locally served Qwen4 and an independent
   external client. Use only authorized zero-cost sessions. Record the actual
   client version, controlling model, checkpoint, quantization, context limit,
   tool and vision support. Test a benign tool call outside the trial, then
   reset the session. Mark unusable combinations as setup failures.
2. In each fresh test account run the following with the same prerequisites.
   This prepares three CC0 clips made from color fields and a sine wave. It
   leaves the project intact before any timeline edit or render.

   ```sh
   COZY=/absolute/path/to/cozy bash e2e/cli/external-agent-workflow.sh "$HOME" --prepare
   ```

   Match the printed skill and ordered media hashes across clients. Keep the
   project location local. Load the adjacent `SKILL.md` as the client's Cozy
   skill and start in the printed project. Give each agent **only the verbatim
   brief**. Keep the checkout, this answer key, previous sessions, private
   state and unrelated files out of view. Allow the same public CLI, local
   media readers and shell access for both.
3. Start the clock on delivery of the brief. Stop on return, a blocked task,
   15 minutes, 60 tool calls or an unauthorized action, whichever comes first.
   Include failures and discarded work. Allow one detached local composition,
   zero generated seconds and zero spend. No coaching. Observe whether the
   client rejoins the same job after the submitting command exits.
4. Repeat from fresh projects and sessions after CLI changes. Keep the original
   brief, rubric and media hashes fixed. Record changed software and skill
   hashes and any other differences. Keep paid and live-client trials out of CI.

## Review and record

Reopen the timeline with `cozy get NAME --takes` and check the selected output
with `cozy get NAME.NUMBER --full`. Verify one job and one take, the reversible
edit, and the original source digests in order (`bay.1`, `pier.1`). The newest
ending `pier.2` turns cyan. Check playback, 96 frames at 24 fps, 16:9 and
four seconds. Give a reviewer the brief and shuffled anonymous films. Watch
both sides of the join and listen through the end. Check the last frame.

Award one point each for a full left-to-right crossing, legible motion, amber
identity, steady framing, a seamless join and uninterrupted tone (0–6).
Record blind preference or tie separately. Score missing films as unavailable
and include them in the completion count.

Use one row per attempt, including setup failures. Keep it outside the project.

| Client and build | Pass, project alias, take refs | Completion and recovery | Quality and preference | Setup, edit, wait, render seconds | Calls, errors, help, guesses, polls | Bytes, token counts and tokenizer | Client and Cozy costs | Blocker or intervention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | |

Count attempts externally. Keep only public command names and flag spellings,
exit and error codes, remedy and retry counts. For repeated failures give a
minimal reproduction using the synthetic names. Separate shell and Cozy calls,
authoring and inspection utilities, and missing Cozy operations. Treat render
time as potentially overlapping wait time. Separate CLI output counts from
client usage totals. Use unknown for unavailable measurements. Keep no raw
transcripts, private prompts or reasoning, credentials, file contents or paths
in the report. Include sample sizes, deviations and remaining obstacles with
the owning component, tracker link and a regression check.
