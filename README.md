# antigravity-image

Hermes `image_generate` backend that uses the Google Antigravity CLI (`agy`) and
its built-in image-generator subagent, so images come out of your Antigravity
subscription quota with no API key.

Hardened fork of the `companion/` image provider in
[himanusia/hermes-antigravity-multiaccount](https://github.com/himanusia/hermes-antigravity-multiaccount)
(upstream commit `72612839`, MIT). The first commit of this repo is the upstream
code verbatim, so `git diff HEAD~N` shows every change.

## Install

```bash
cp -r . ~/.hermes/plugins/antigravity-image     # or: hermes plugins install <git url>
hermes plugins enable antigravity-image
hermes config set image_gen.provider antigravity
```

Requires `agy` on PATH and signed in (`agy -p "ok"` must answer). On Linux the
login lives in the keyring, so the gateway needs a D-Bus session.

## Settings (environment, optional)

| Variable | Default | Purpose |
|---|---|---|
| `ANTIGRAVITY_IMAGE_MODEL` | `gemini-4-neon-low` | Orchestrating model passed to `agy --model` (see `agy models`). |
| `ANTIGRAVITY_AGY_PATH` | `agy` on PATH | agy executable. |
| `ANTIGRAVITY_IMAGE_SANDBOX` | `bwrap` | `off` disables the sandbox (not recommended). |

## Changes from upstream

- **Minimal child environment**: agy no longer inherits the Hermes process env (API keys).
- **No permission bypass**: agy runs headless without `--dangerously-skip-permissions`; it cannot run shell commands or write files.
- **Reference URLs** go through Hermes' SSRF-safe downloader (no LAN/loopback/metadata hosts) with a 25 MB cap.
- **Local reference files** pass Hermes' read guard (`.env`, credential stores, `~/.ssh` refused) and must be real PNG/JPEG/WebP/GIF by magic bytes, so a prompt-injected "reference" cannot upload a secret.
- Unusable references fail loudly instead of being silently skipped.
- The output must be a real image created during this call (magic bytes, mtime, no symlinks).
- agy runs in its own process group; the whole group is killed on timeout.
- Dropped: multi-account rotation (which imported code from another plugin's directory), the `hermes antigravity` CLI and speech-to-text.
- Default model updated to one current accounts actually offer.

## Sandbox (Linux, required)

Headless `agy` (1.5.x, default Auto mode) **reads** files outside its workspace without
asking, and neither `allowNonWorkspaceAccess: false` nor `permissions.deny` `read_file(...)`
rules passed via `--settings` stop it. So this plugin runs agy inside
[bubblewrap](https://github.com/containers/bubblewrap) (`sudo apt install bubblewrap`):

- `$HOME`, `/tmp` and `/run` are empty; only `~/.gemini` (agy's own state and generated
  images), `~/.config/antigravity` and the per-call workspace are mounted back.
- `/usr` and `/etc` are read-only; network, the D-Bus session socket (keyring login) and
  systemd-resolved (DNS) are available.
- If `bwrap` is missing the call fails. `ANTIGRAVITY_IMAGE_SANDBOX=off` runs agy unsandboxed
  and is not recommended.

Still visible to agy inside the sandbox: its own past conversations in `~/.gemini`, and the
D-Bus session bus. agy cannot run shell commands headless, so the bus is not reachable
through its file tools. In addition, agy's reply text and raw errors are never returned to
Hermes. Only an image or a fixed error message comes back. macOS is not supported (no bwrap).

## Privacy

Prompts and reference images are sent to Google through agy and count against
your Antigravity quota. Using a subscription through a third-party harness may
be outside Google's terms; check before relying on it.
