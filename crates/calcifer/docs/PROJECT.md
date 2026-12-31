# A project: boxes, mentions and renders

A project is its `project.db` (`PROJECT-DB.md`); the page and the CLI change it through Calcifer's HTTP API (`CALCIFER-API.md`). There is no project file to edit: `cozy get` writes boxes out as YAML, and `cozy apply` merges them back in. The reasons are in `tracker/design/project-format-ui.md` and `tracker/design/tools.md`.

## The idea

A project is a folder of files plus a graph that says how each file was made.

- **Asset:** a stable name holding one main file: a name, what it is, how it's made, the file you approved, and words for whatever mentions it.
- **Edge:** you don't write edges: `<name>` in any input reads that asset. The only rule is no cycles. `<name.2>` reads that one version, and is no edge; `<name.word>` an extra output of its version, and `<name:48-120>` frames 48 up to 120 of a video.
- **File:** bytes by hash, in `files/<sha256>.<ext>`.
- **Version**, or **take** if it has a video: one result of an asset's tool, recorded in `project.db`, with the words that made it where they changed from the version before.

Calcifer owns all of this. It knows no inputs and no packages by name.

## The folder

| Path | Holds |
|---|---|
| `project.db` | Everything the project says and has made: its boxes and fields, where each sits, versions and takes, what was measured of each file, what a render owes, its history and request keys. Calcifer alone writes it, one transaction per action |
| `files/` | Every file, by hash |
| `<edit_name>.mp4`, `.otio` | Each edit |
| `.runs/` | Where a run's outputs land on their way into `files/` |

## Boxes

A box is a name and its fields, as `POST /v1/projects/{id}/assets` writes them and `GET /v1/projects/{id}` reads them:

| Box | Fields |
|---|---|
| `style`, a text asset: its words go wherever it's mentioned | `{"text": "High-quality Unreal Engine graphics, realistic and detailed."}` |
| `kyogre_art`, a dropped file: a hidden hash, and words for what mentions it | `{"approved": "65b436d4f9a3", "description": "The original art of Kyogre."}` |
| `kyogre`, made and approved: it holds that file | `{"tool": "qwen-image-2", "prompt": "<style> <kyogre_art> as a realistic creature, front and back on one sheet.", "aspect_ratio": "3:2", "approved": "2aee8c40753d"}` |
| `clash`, a shot | `{"tool": "minimax-h3", "lora": [{"ref": "hf://someone/wushu", "strength": 0.8}], "prompt": "<style>\n[summary]\n<kyogre> and <groudon> fight on <coast>.\n\n[detailed_description]\n<groudon> slams the ground as in <stomp:48-120>.", "duration_s": 14, "first_frame": "<coast.2>"}` |
| `edit`, free, with no machine | `{"tool": "cozy/edit", "fps": 24, "timeline": {"tracks": [{"clips": [{"clip": "<awaken>"}, {"clip": "<erupt>", "in": 12, "out": 132}, {"clip": "<title_card>", "frames": 48}]}]}}` |

## What the platform reads

| Key | Is |
|---|---|
| `tool` | A model, `minimax-h3`, whose words say which function runs (see Keywords), or one function, in full, in `cozy run`'s grammar: `org/package/function[@release]`, `package/function`, or local code by its path, `./dir/function`, keyed by its directory's name, so moving to the published package re-renders nothing. No `@release` uses what its machine has installed. With none, it's a dropped file, and what it is comes from the file |
| `approved` | The file it holds, by a prefix of its hash. A choice: an upstream change never edits the box. A number-shaped hash is its text |
| `description` | What it is. It reaches whatever mentions it, and never its own tool. A `<name>` in it stays text, with a warning |
| `starred` | `true`: a person starred it, and the page's Files lists it first. No input, and no approval |
| `models`, `lora` | Go on its function's first call |

Every other key is a **field** of its tool: the binder gives it to the function by its type, and it counts in the key. A tool's struct is its box. An unknown key warns at render. A pickup is one too, where a draft goes on from a take: `{take: "<shot_1.3>", out_frame: 240}`. A render's own goes before it.

**Text assets.** `text:` with no `tool` is an asset of words alone. `<name>` of one, in any input, is replaced by its words where it stands, before a package sees it, so a function has no `style` input and nothing is prepended: a style goes only where it's mentioned. Its text may mention others, and what it mentions is read by whatever mentions it. A cycle stays plain text, with a warning. Editing it changes what reaches it at its next render, and what's approved stays approved. One deleted is no change to what was made with it. It can't go by a tag of a package the project uses.

**Names** hold letters, digits, `_` and `-`, never `.`, which selects inside a box, and match in any case, with `_` and `-` alike: `<Style>` and `<sTYLE>` are one asset, and it keeps the spelling it was written with. Two names in a project that are one are refused. A `.` is a character like any other: `<Amy.original>` is one name, with nothing above it, and a model reads it as `<Amy original>`. Anything else is refused when the project is read, in one line with the fix. `all` is what `cancel all` means, and warns as a name.

## Defaults

A project's `defaults` section (nothing writes it now; a project that had one keeps it) holds `image`, `video` and `audio`, and fills what an asset with a tool doesn't say, by what its tool's interface says it makes, never by what a version is: inputs, `models` and `lora`, and `null` in the asset takes one back. Not its tool, and not what Calcifer makes itself, an edit or a frame. A style edit changes every asset it reaches at its next render, a background removal too.

## First-party inputs

| Tool | Inputs |
|---|---|
| A shot, `minimax-h3/generate` | `prompt`, `duration_s` (from 5; more than 15 in several goes, up to 907; alias `duration`), `aspect_ratio`, `first_frame`, `last_frame`, `turbo` (on unless it says `false`), `quality` (`fast`, `standard`, `full`), `generate_audio`, `hear_source_audio`, `steps`, `carried_frames` |
| An edit of a video, `minimax-h3/edit` | `plate` (the video), `edit` (`vfx_edit`, `character_swap`, `head_swap`, `style_transfer`, `motion_transfer`), `prompt`, `duration_s`, `composite`, `turbo`, `quality`, `generate_audio`, `hear_source_audio` |
| An upscale, `minimax-h3/upscale` | `video`, `to` (`1080p`, `1440p`, `2160p`), `prompt`, `denoise` |
| A picture, `qwen-image-2/image` | `prompt`, `aspect_ratio`, `megapixels`, `turbo` |
| An edit or a frame, `cozy/edit`, `cozy/frame` | See below |

**A shot's `prompt`** accepts plain prose or MiniMax H3's official template sections (`[summary]`, `[detailed_description]`, `[overall_soundscape]`, `[non_diegetic_music]`). When `[non_diegetic_music]` is omitted, H3 emits `non_diegetic_music: N/A` so it never hallucinates unwanted music. A single shot is at most 15 s (`duration_s`). A package chooses its own internals, such as how many context frames H3 keeps.

## Keywords

A word before a mention asks a model for more than a new picture or video. A package declares its own; `GET /v1/tools` lists them (`workflows`), and the page offers them while `<` is typed.

| In a box of `minimax-h3` | Is |
|---|---|
| `<Edit:Clip>` | The clip itself, changed as the words say |
| `<Motion:Clip> <Mia>` | Mia makes the clip's movements |
| `<Style:Clip>` | The whole clip in another look, told in words or shown by a picture |
| `<Swap:Clip> <Mia>` | Mia in the place of the person in the clip |

In any model's box: `<Upscale:Clip>`, `<Cutout:Photo>` (no background), `<Orbit:Mia>` (once round), `<Caption:Photo>`. The model's own function does it, else the best ranked built-in package that can, else an installed one that declares the word, which the project then keeps on that computer. A word that nothing knows is refused. `<Clip>` alone is a reference for something new. The range and the version stay: `<Edit:Clip.3:0-240>`. Two different keywords in one prompt are refused, and so is one without what it needs beside it. A project's state says what each box runs (`runs`).

## Mentions

`<name>` in any input makes that asset an input.

**By version.** `<name>` is what it stands on, approved else newest, and moves with it. `<name.2>` is version 2, whatever else happens to it. `<self.2>` is a version of the asset whose text it is, which is how a box edits its own picture. A version number is never reused, so one stays what it says when others go. Neither is a dependency: nothing waits for it and it closes no cycle. `<self>` alone is refused (`input_missing`): it would change its own input with every render. A version deleted or never made is refused like any name that names nothing; `reclaim` keeps every file a `<name.N>` names. Names match in any case, and a name can't end in `.` and digits or be `self`: one already in a project goes on working, and `<foo.2>` reads the asset called that.

- **A package's own tags:** its tool declares them (`with_tool_reserved`). In the text of an asset that function makes, each stays text in any case, and reaches it unchanged. A project naming something the same is warned at the name, and `<d>` is the tag.
- **What can't be a name** is text, with no warning, as `<Picture 1>` and `</d>` are.
- **A name that doesn't work** is refused before anything is queued (`reference_broken`), and its box says so at rest (`runs.refused`), with what helps: a name that names nothing (`Image-1 was deleted. Take it out of the prompt, or bring it back with Undo.`, `There's no kyogr in this project. Did you mean kyogre?`), a file of a kind that isn't taken there, a box that has nothing yet and isn't being made, a part that a video doesn't have, and more files than the model takes. What a rewriter chooses to leave out isn't, but a name that it uses and nothing goes by is. After a rename, what was rewritten uses the new name too. A chat, and a model that takes only words, is sent a word in angle brackets that never was a name (`<div>`) as it stands. A shot of a timeline is checked as it's made. An approved asset runs nothing unless you name it. An edit leaves out a clip it can't read. Bare `<self>` (without a fixed version) is refused with `input_missing`.
- **A cycle:** a mention that closes one stays plain text, with a warning, and both still render.

**What a reader gets of what it mentions:** in a prompt, its file and `description`, under the key the mention spells (`Amy`, `Amy.2`, `page.cleaned`, `walk:48-120`), in the prompt's own `references`; in a slot, its file, with its `description` and its version's extras (`latents`) when the slot takes them and the same package made it. Whatever tool made it, a reader sees only that. What made it, its `prompt`, is for its maker alone, and never crosses a mention.

## How rendering decides

**An asset's state** is the first of these that applies:
1. `approved`: that file, and with it the whole file set of the version it is. Naming one with a tool makes a version to look at, its state unmoved.
2. Its newest version.
3. Nothing: it has no version yet.

Nothing is out of date (cl-1192, Paul 11-18): a box stands on its state whatever changed since it was made, and rendering a box renders it alone, reading each box it mentions as that stands. One it reads with no version yet fails it in one line, `Render coast first: it has no picture yet`; nothing renders that on its behalf.

An asset that is only a `description`, with no tool and no file, stands as words: what mentions it reads them.

**A box with no tool.** A box is its words, an optional tool, and its versions. With versions and no `tool:` it's a box of pictures: one primary (`approved`, else its newest) and a description, and dropping another file on the box in the browser adds the next version. Taking a tool off takes its fields with it (Undo puts them back); its versions, numbers, `approved` and `description` stay.

Putting a tool on a text asset moves its `text` to `prompt`. On a picture, the tool starts from the version shown, approved else newest: `<self.N>` in its first required picture slot, else at the start of its first prompt. A tool approves nothing.

**The key** is blind to names: eight hex digits of its tool (no release, no root namespace), `models`, `lora` and its fields after defaults, each box they mention replaced by its number in order of first mention (`<Amy.2>` is `<#0.2>`), then twelve for each of those boxes: its `description` and the files of each version read, or a text box's words. So a rename changes no key, and editing a box's description changes its readers', `<Abr.2>`'s too. Inputs plus the seed never run twice: a seed in its fields, or a function with no seed, has one result per key.

**Not in the key:** its own `description`; a pickup; package and cozy updates; the machine or card. An update never re-renders anything. A hit reuses the stored file, whatever another card would make.

**Seed:** Calcifer draws it when the function takes one, and records it.

## Working with a project

```sh
cozy new garden
cd garden
cozy open
cozy status
cozy get
```

`cozy get` lists the boxes, one a line. `cozy get shot_2 -o shot_2.yaml` writes one whole into a file, and `cozy apply -f shot_2.yaml` merges your changes in; `cozy diff -f shot_2.yaml` only shows them.

`cozy new <directory>` accepts a relative or absolute path. Use `.` for the current directory.
`cozy open`, `cozy run` and `cozy status` use an existing project for the current directory.

The browser does everything: import, new boxes, their fields, renders, approval, history and Undo. The command line makes, changes, deletes and renders boxes. The browser and other API clients use the project endpoints described in `CALCIFER-API.md`, and edits appear in connected views.

## Queueing

A project has one walker, and each render adds to it. The browser follows the work while it runs.

- **A render uses the project as it was when you asked, so keep editing.** Each ask keeps a snapshot of the project's boxes in `project.db` until it is done, so a restart resumes it, and an edit, `approve` or `unpin` touches nothing of it. Each plans on its own snapshot, and independent work goes at once across all of them. When you delete an asset, what a render still owes of it stops: queued, it isn't made and its row says so; running, it's canceled so billing stops, and lands nothing. Putting it back brings back the asset, not a canceled render.
- **Placement:** each render's work goes to its selected machines. With several machines, a job goes to the one where the plan has it ending soonest, once that has its GPUs free.
- **Everything at once, up to 32 jobs per render going:** what doesn't read each other goes side by side, each sent, installed and made on its own. What fails stops what reads it, there and then, and nothing else. How wide a job goes, how many GPUs of its machine, comes from how long things took there: it never changes once a job has started.
- **Ahead of its turn,** a machine fetches the code and weights of what's queued for it, behind whatever a run is waiting on: its `tool`'s function, and for one that loads nothing itself, only what all its package's internal functions load. It's a guess, so a wrong one costs bytes, and it stops when its last job's run begins. It holds no GPU, doesn't show in `cozy run ls`, and a machine with no room for it stays as it is, saying so in one line. `status` and the render's view show it; Cancel All stops it.
- **A render makes only what it names.** A box it names that reads another it names waits for that take; anything else it reads is read as it stands when its turn comes, and one with no version yet waits only for a take of it already on its way.

## An asset's files

An asset has one main file; any other files are what the same run left, such as a video's latents, or `image-2` from a function that returned several. **What a result declares `Latents` stays on the machine that made it**: the project records the hash and that machine, and a pickup or an upscale reads it there by hash, or fetches it while it lives; once that machine is gone, the box warns before Render and the call goes without it. Any other file comes here.

`approved` freezes files, not text: editing an approved asset's inputs changes its next render, and `description` changes what reads it.

## Import

Dropping a picture, video or sound onto the browser canvas is one act: the file in `files/`, a box under its name, its hash never handled. With no name it takes the file's, lower-cased: `Kyogre Art (1).png` is `kyogre_art_1`. A name cozy picks gets `_2` if the project has it. One you typed that the project has is refused, naming what has it. The same file twice is two assets and one file.

**A take lifted out** is a plain asset, a file and its words, with no `tool` and no link to what made it. The project import API accepts an existing file hash with its new name and description.

## Orphans

An asset no longer named in the project keeps its versions and files until `reclaim`. Deleted from the page or through the API, its name is free: a later asset of that name starts with no versions, and the browser's Rename or Undo still finds the old ones. What it made stands.

## Discarded takes

Discarding a take takes it off its asset at once. Nothing runs and no bytes go: it stays on record, discarded, until `reclaim`, and undo brings it back (Undo and history in the browser). Its number is never given again, so a list can have gaps.

- **The approved take:** its `approved:` goes with it, and the asset stands on its newest take left. Undo brings both back, unless another take has been approved since.
- **The last take:** the asset stays, with no take, and a render makes it again like anything with no state.
- **A running take** isn't a take yet: Cancel in the browser stops it.
- **What read it** reads what the asset stands on now. A take that picked up from this one stands, and still says which take it picked up from.
- **`reclaim`** ends Undo and deletes the files (refused for now, `leftovers_kept`), except a file another version names, or that a clip of an Edit's version cut.

## Storyboards

A storyboard is a picture drawn before the video exists:

In the browser, render four versions of `clash_board`, approve version 3, then render `clash`.

## Functions

A box is a call of its tool, by one binder, the same for the browser's Render and `cozy run`. A tool is a function its package declares as one (`with_tool`), taking one struct: its fields are the box (`tracker/design/tools.md`). Each written field goes by its type:

- **Words** (`str`): as written, each text box in place as its words; a box with a file it mentions goes as its name, with a warning.
- **A prompt** (`Prompt`, or `Prompt[Image]`): its text as written, each mention spelled as its box spells itself, with the boxes it mentions as its own references, in the order first mentioned. What it doesn't take (a video in a `Prompt[Image]`) goes as its name, with a warning.
- **A slot** (`ImageFile`, `VideoFile`, `AudioFile`, or `Image`, `Video`, `Audio` with the description): only what's written in it, `<coast.2>`, or a hash of a project file. One of the wrong kind is left empty for that render, with a warning.
- **A range** of a video, `<take3:48-336>`, is cut here, frame-accurate, with cozy's ffmpeg, and sent as that clip.
- **A group** (a struct of these, or a list of them with `Count`): its members the same way, as deep as it nests.
- **A number, choice, shape or list** past what it takes is clamped to it, with a warning. A required field left empty, or one of a type this cozy can't fill, fails the box before anything is sent, free, naming the fix.
- **A pickup** (`Pickup`), `{take, out_frame, …}`, is what a draft or one render goes on from, on the frames its `Snap` allows. A sound that the take was made with is heard on from where it is: its reference says at which second of the take it began (`began_s`). Any other sound begins with the new part.
- **A length** past what its function makes in one go isn't clamped if the function says how it goes on (`goes_on`): one run makes it in as many segments as it takes.

The declaration says the rest: its name in the tool list, what a box of it is called (`shot_1`), and its model's own tags. A box is always drawn from its declared fields. Markers on a field (`Range`, `Count`, `Total`, `Ratios`, `Snap`, `Spans`, `Label`, `Placeholder`, `Advanced`) tell the box how to draw it.

## A long chat

Before a chat no longer fits its model, the model sums up the older messages and goes on from that and the latest ones (cl-1543). It does so after an answer, in the background: a line says how far it is and stops it, and other runs go first. You can go on meanwhile; a question waits for the summary only when it wouldn't fit without. Every message stays in the box. A line shows from where the model reads the summary, opens it, and says which pictures and files the model no longer sees; mention one again and it does. Answering again, or editing a question, from before that line uses the full conversation there. An answer you delete is still in the summaries made from it. Nothing is asked and there is nothing to set.

## A chat that works on its project

The model of every chat box, if it can call functions, has Cozy's: it reads, changes, looks at, deletes and renders the project's boxes (cl-1486, cl-1744). It's told where it is before the box's own System text, and the names and kinds of the boxes with a question, whenever they have changed since the last. Every render waits for its person's yes, a box is deleted or its words written over only if the person's own words ask for that, which the model is asked by itself, but for what the chat made for the very message it's answering (cl-1758), all it changes for one message is one step of Undo, and a chat changes no other chat's box. An app's own functions stand in the box's `tools: {functions: [...]}`, written out, and wait for that app. The same functions are open to any program at `/v1/projects/<id>/functions` (`CALCIFER-API.md`).

## Edits and frames

The package `cozy` is reserved: Calcifer runs it itself, free, with no machine, when it is rendered by name. An edit reads what each asset stands on, and leaves out one with no version yet. Approving one of its versions puts that film at the root. The same edit isn't rendered again: it says `(unchanged)`, and a deleted `.mp4` or `.otio` comes back at the next render. Each different edit is a version, holding its film, its timeline and the clips that made it.

- **`cozy/edit`:** `timeline: {tracks: [{main?, clips}]}`, its rows from the lowest. A clip's place in the list is its place in the row, and `at` a frame it doesn't begin before. Where two rows have a clip, the higher one's is seen. The film's own row is the lowest, or the one that says `main: true`. A clip is `{clip: <name>}`, all of it; with `in: 12, out: 132`, frames at its `fps` (24 by default) counted from 0, `out` exclusive; or a still, `{clip: <name>, frames: 48}`, 3 s with no `frames`. Sound comes with each clip of the film's own row; the others are silent. It writes `<name>.mp4` and `<name>.otio` at the root. A clip that can't be had, has no version yet, or names nothing is left out with a warning; the rest is cut, and the next render cuts it whole. A clip here that ffprobe can't read fails the edit, and the film that stands stays.
- **The canvas:** `aspect_ratio` and `resolution: 1440p` on it, with no `aspect_ratio` the common ratio nearest its first clip's. A clip of another shape lies in it by `framing`: `fill`, center-cropped, when it says nothing, or `fit`, whole with black beside it. A clip's own `framing` (`{clip: <name>, framing: fit}`) stands before the canvas's. None is stretched, and one of its shape but for a model's rounding fills it either way. A still's transparency goes to black. In the page an empty one is 16:9, its first clip gives it its `aspect_ratio` once, and after that only its corner does. A take at another rate is retimed. With no `resolution`, it's the first take's own size when that is the aspect but for a model's rounding, so such takes join with no encode.
- **`cozy/frame`:** one frame of a video, `{tool: cozy/frame, video: <clash>, at: 3}`. It's for projects that have one: `cozy apply` makes no new one.

## Runs

`cozy run` uses the existing project for the current directory. Create a project with `cozy new <directory>` before running it. `cozy open` prints that project's authenticated local URL for asset editing in the browser.

- **Outputs** land in `files/` by hash, listed as the run's, and `cozy run` ends with one line per file, by its path from where it was called: `Saved: files/65b436….webp`. Of an encrypted project it names only the project: the files there are readable only while it's open. There's no memo.
- **Use one:** `--file image=65b436d4f9a3` names a file by its hash, and approving that file for `kyogre` in the browser makes it what `kyogre` holds.
- **`reclaim`** lists a run's files once nothing names them.

## Storage

A project is its native CRDT `project.db`. A folder without one is not a project, whatever else it holds (an old
`project.yaml` or `project.lock` too). From that folder, `cozy new --unencrypted .` makes one there and leaves the other files as they are.
An encrypted project starts in an empty folder.
