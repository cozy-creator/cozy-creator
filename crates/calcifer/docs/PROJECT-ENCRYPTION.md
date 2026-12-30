# Optional local project encryption

All projects use canonical Automerge state inside `project.db`; media stay separate files.
New projects are encrypted by default. Encryption remains optional: explicitly choose ordinary
storage with `cozy new --unencrypted <directory>` or by unticking “Encrypt this project” in the WebUI. Ordinary
projects need no account, password or mount driver. Existing projects keep their current storage.
Multiplayer, encrypted hosted backup and trusted collaboration hosting are later phases.

## Basic use

Create the encrypted project before importing or generating private data. Give a relative or absolute path
to a new or empty directory. Use `.` when you are already in that directory.

```sh
cozy new /absolute/path/MyProject --recovery-out /separate/device/recovery.txt
cd /absolute/path/MyProject
cozy vault status
cozy vault lock
cozy vault unlock
```

The vault commands use the current project directory unless you give `--directory`.
On Windows, run encryption, decryption and full rekey from outside the project with `--directory`;
close other applications and shells that are holding the project directory.

The CLI prompts locally for a passphrase and confirmation. Noninteractive creation requires
`--passphrase-file FILE` or stdin (`-`), or the explicit `--unencrypted` opt-out. No unknown
password is generated. Never pass a literal secret argument. Recovery output must be a new file, created with owner-only
access before its first secret write. `unlock --recovery-file FILE` uses the independent saved
recovery secret. The WebUI offers local copy, download, print and QR. Save recovery off-device;
TensorHub never receives it. Recovery also needs a copy of the encrypted project/keybag: a
secret alone cannot recreate lost files.

Creation and unlock report a temporary readable view. Use that path in Explorer/Finder, a media
player, or as the working directory for writing private source/request files;
Calcifer and the WebUI resolve it automatically. The registered project folder holds encrypted
backing and a wrapped keybag. Do not edit backing files directly.

## Locking and copies

The first `project.db` is initialized inside the encrypted mount. New encrypted creation leaves
no plaintext starter database or conversion source. To encrypt an existing ordinary project,
use `cozy vault encrypt` and save its recovery secret. The conversion removes the original
plaintext once the encrypted replacement is verified, on disk and opened. It leaves nothing else:
its stage (`.cozy-vault-stage-*`), the moved-aside original (`.cozy-project-source-*`), its receipt
(`.cozy-vault-<hash>.transaction.json`) and its mounts' folders under `~/.cozy/calcifer/vaults/` all go.
Calcifer never opens a `.cozy-*` folder as a project. Existing independent plaintext inputs/copies
remain outside this protection.

Unlock defaults to 30 minutes of UI/CLI inactivity. `--idle SECONDS` changes it (zero disables
idle expiry); `--max-duration SECONDS` adds an absolute limit. A project's runs and renders are
activity: the vault stays unlocked while any goes on, and a limit reached meanwhile locks it when the
last ends. Only an explicit lock ends them. Polling and hover previews never renew it. Intentional WebUI playback does; external native players do not.

Lock blocks new WebUI/CLI reads and viewing streams, then drains work and normally unmounts.
Active work, native handles or a slow disk can leave it **locking/busy**; `cozy vault status` says what it waits for. Finish/cancel work or close native
apps and retry. A project whose folder moves while it's unlocked locks: unlock it where it is now. A readable owned mount is never acknowledged as locked. Normal Calcifer
shutdown also closes views and refuses while they are busy.

Earlier independent plaintext copies, backups, source inputs, ordinary shared-cache copies and external apps' caches are not erased. Deleting the verified conversion source does not securely erase disk sectors, filesystem snapshots or external backups.

The receipt is written before the stage. It then records that the replacement was read back and matches the original. Stopped before the replacement is in place, a conversion puts the original back and removes the stage, at once or at the next start or open. Stopped after, the cleanup finishes when the project is next open, and the original goes then; a locked project keeps it until then, and `cozy vault status` and the project's page say where it is and that unlocking removes it, or to keep it when unlocking can't (the folder was copied or put back since, or the project's database can't be read). A project that an earlier Cozy left partway without that check, and that was used since, can't be compared any more: its next unlock moves the original out beside the project, as `<name>-unencrypted-copy` (`<name>-old-keys-copy` for a key change). `cozy vault status` and the project's page name that copy until you delete it, and deleting the project names it once more. The old passphrase and recovery secret still open an `old-keys` copy.

Hosted encrypted backup is not implemented in this local phase. Copy the backing and keybag
while locked when you need a ciphertext backup.

## What the system and other programs keep

Cozy doesn't prevent these. With the whole disk encrypted (LUKS, FileVault, BitLocker), none of them can be read while the computer is off.

- **A shell's history** keeps each command as you typed it, with the prompt in it. Put the prompt into a file in the unlocked project instead and name the file: `cozy run minimax-h3/generate --input shot.yaml`. Or write it into a box on the page.
- **A file manager or viewer** can keep thumbnails, names and a list of recent files of its own for what you open in the unlocked project.
- **Swap, hibernation and sleep:** swap and hibernation write the memory of running programs to the disk (macOS encrypts its swap), and when the computer goes to sleep, NVIDIA's driver can save the card's memory to a file.
- **A deleted original:** after `cozy vault encrypt`, special tools can still read the unencrypted files until the disk reuses their space. A normal browser window in which the project was open before keeps pictures in its cache: clear that browser's cache and its data for Cozy.
- **A computer you joined** forgets the runs it made before the project was encrypted. That begins right after encrypting, or once it answers while the project is open. `cozy vault status` names the runs that are still there. A computer that you removed, or removed and joined again, can't be asked any more. It needs the same Cozy as this computer, or a newer one. What its runs worked out on the way, such as an encoded prompt (numbers, not words), and pictures sent ahead for a box that was never rendered can stay there longer.

## Turning encryption off

Unlock the project, then decrypt it in place:

```sh
cozy vault --directory /absolute/path/MyProject unlock
cozy vault --directory /absolute/path/MyProject decrypt
```

`decrypt` returns the existing project folder to ordinary, unencrypted storage. It keeps the
same project identity, state, history and media; it does not create another project or ask for
an output folder. Close other applications and shells using its readable view first. On
Windows, run it from outside the project as shown above. The project no longer locks or needs
an unlock credential until you enable encryption again.

An independently registered copy of the ordinary folder receives its own project identity when
the original remains registered. That copy can be encrypted as its own project.

## Recovery changes and rekey

`vault passphrase` rewraps the passphrase slot. `vault recovery --recovery-out NEWFILE` replaces
the saved recovery credential. Neither changes file encryption or revokes independent older
copies. `vault rotate --recovery-out NEWFILE` prompts for a new passphrase and rewrites retained
files/history with a fresh project key. Close native apps first; old managed ciphertext is
retired only after replacement verification. Save the new recovery code. If interrupted before
receiving it, use the new passphrase to reopen the replacement and replace recovery again.
A durable receipt recovers interrupted directory cutover. Nested projects and unknown symlinks
refuse conversion rather than risk unrelated data.

## Platform and execution boundaries

Linux/Windows use pinned bundled securefs. Linux encryption needs FUSE (`/dev/fuse` and `fusermount3` or `fusermount`);
its securefs is static, musl and libfuse linked in. Ordinary
CLI requirements remain unchanged. Windows needs WinFsp 2.1 and the Microsoft Visual C++ x64
runtime; Windows 11 emulates the filesystem and ffmpeg/ffprobe helpers on ARM64.
macOS uses built-in encrypted APFS images,
without a kernel extension. Logical state/media are portable, but raw APFS backing needs macOS;
raw securefs backing needs its compatible provider. Cross-format moves currently require an
decoded transfer: decrypt the project before copying its ordinary folder, then enable encryption
on the destination if wanted. APFS does not claim authenticated per-file encryption semantics.

Do not browse intermediate Windows conversion drives: this provider does not enforce read-only
mounts. Forcibly killing both controller and native guardian can leave an APFS image attached
until ejected or the OS restarts. Normal lock verifies complete cleanup.

Private local execution protects source, inputs, outputs, logs, caches and temporary files.
Encrypted projects use the declared controls for local tools. Published tool components still
use the normal browser module path.
Only kernel IPC sockets use an owner-protected temporary endpoint: the encrypted regular-file
provider cannot host them, and their message bytes are not stored in the socket inode.
Unsupported private local model-file imports and warm sets refuse shared-cache operations.
An encrypted project's runs go only to this computer and to machines your account rents, never to a computer you joined. On a rental its records and results are encrypted, and its working files are in memory only; one that could write its memory to its disk takes no such run. A rental receives neither the project's storage key nor its recovery secret.
