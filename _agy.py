"""Run the official ``agy`` CLI headlessly and collect its stream-json events.

Hardening over upstream:
- agy gets a minimal allow-listed environment, never the Hermes process env
  (which holds provider API keys loaded from ``~/.hermes/.env``).
- No ``--dangerously-skip-permissions``: headless agy auto-denies shell and
  file-write tools, so the image subagent can only generate.
- agy runs in its own process group and the whole group is killed on timeout.
- No multi-account rotation and no importing code from other plugin dirs.
- agy runs inside a bubblewrap (bwrap) sandbox: headless agy READS files outside
  its workspace and no agy setting stops it, so the sandbox hides everything in
  $HOME except agy's own state dirs and the per-call workspace. Without bwrap the
  call is refused unless ANTIGRAVITY_IMAGE_SANDBOX=off is set explicitly.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

# The orchestrating model only routes the request to agy's image-generator
# subagent, so the cheapest Gemini tier is enough. Override with
# ANTIGRAVITY_IMAGE_MODEL (see `agy models`).
DEFAULT_MODEL = "gemini-4-neon-low"

# Variables agy needs to run, find its login (keyring over D-Bus) and use a proxy.
_ENV_ALLOW = (
    "HOME", "USER", "LOGNAME", "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
)


def sandbox_mode() -> str:
    """``bwrap`` (default) or ``off`` (only when explicitly requested)."""
    return "off" if os.environ.get("ANTIGRAVITY_IMAGE_SANDBOX", "").strip().lower() == "off" else "bwrap"


def bwrap_path() -> Optional[str]:
    return shutil.which("bwrap")


def sandbox_argv(cmd: List[str], workdir: Path, *, home: Optional[Path] = None,
                 bwrap: str = "bwrap", uid: Optional[int] = None) -> List[str]:
    """Wrap *cmd* in bwrap so agy sees only system dirs, its own state and *workdir*.

    $HOME, /tmp and /run are empty tmpfs mounts; agy's state (~/.gemini, which holds
    its conversations and generated images, and ~/.config/antigravity) and the
    workspace are bound back in. The D-Bus session socket is bound so agy can read
    its login from the keyring, and systemd-resolved's dir so DNS works.
    """
    home = home or Path.home()
    uid = os.getuid() if uid is None else uid
    exe = str(Path(cmd[0]).resolve())
    run_user = f"/run/user/{uid}"
    argv = [
        bwrap, "--unshare-all", "--share-net", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/etc", "/etc",
        "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--tmpfs", "/run", "--tmpfs", "/home",
        *([] if str(home).startswith("/home/") else ["--tmpfs", str(home)]),
        "--dir", str(home),
        "--bind", str(home / ".gemini"), str(home / ".gemini"),
        "--bind", str(home / ".config" / "antigravity"), str(home / ".config" / "antigravity"),
        "--ro-bind", exe, exe,
        "--bind", str(workdir), str(workdir),
        "--ro-bind-try", f"{run_user}/bus", f"{run_user}/bus",
        "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
        "--setenv", "TMPDIR", "/tmp",
        "--chdir", str(workdir),
        "--", exe, *cmd[1:],
    ]
    return argv


def agy_path() -> Optional[str]:
    override = os.environ.get("ANTIGRAVITY_AGY_PATH", "").strip()
    if override:
        return override if os.path.isfile(override) and os.access(override, os.X_OK) else None
    found = shutil.which("agy")
    if found:
        return found
    local = Path.home() / ".local/bin/agy"
    return str(local) if local.is_file() else None


def resolve_model() -> str:
    return os.environ.get("ANTIGRAVITY_IMAGE_MODEL", "").strip() or DEFAULT_MODEL


def child_env() -> Dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOW if os.environ.get(k)}
    env.setdefault("HOME", str(Path.home()))
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    return env


def scratch_dir(prefix: str) -> Path:
    root = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _fail(error: str) -> Dict[str, Any]:
    return {"ok": False, "error": error, "conversation_id": "", "response": "", "subagent_ids": []}


def parse_stream(stdout: str) -> Dict[str, Any]:
    conv, response, status, subs = "", "", "", []
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("event")
        if kind == "init":
            conv = ev.get("conversation_id") or conv
        elif kind == "step_update":
            info = (ev.get("step_update") or {}).get("subagent_info") or {}
            for sa in info.get("subagents") or []:
                cid = (sa or {}).get("conversation_id")
                if cid and cid not in subs:
                    subs.append(cid)
        elif kind == "result":
            res = ev.get("result") or {}
            conv = res.get("conversation_id") or conv
            response, status = res.get("response", ""), res.get("status", "")
    return {"conversation_id": conv, "response": response, "status": status, "subagent_ids": subs}


def run_agy(prompt: str, *, cwd: Path, model: Optional[str] = None, timeout: float = 300.0) -> Dict[str, Any]:
    """One headless turn. Returns ``{ok, conversation_id, response, subagent_ids, error}``."""
    exe = agy_path()
    if not exe:
        return _fail("agy binary not found on PATH (install the Antigravity CLI or set ANTIGRAVITY_AGY_PATH)")
    cmd = [exe, "-p", prompt, "--model", model or resolve_model(), "--output-format", "stream-json",
           "--print-timeout", f"{int(timeout)}s"]
    if sandbox_mode() == "bwrap":
        bw = bwrap_path()
        if not bw:
            return _fail("sandbox unavailable: install bubblewrap (bwrap), or set "
                         "ANTIGRAVITY_IMAGE_SANDBOX=off to run agy unsandboxed (agy can then read your files)")
        home = Path.home()
        for d in (home / ".gemini", home / ".config" / "antigravity"):
            d.mkdir(parents=True, exist_ok=True)
        cmd = sandbox_argv(cmd, Path(cwd), home=home, bwrap=bw)
    try:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=child_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
    except OSError as exc:
        return _fail(f"cannot start agy: {exc}")
    try:
        stdout, stderr = proc.communicate(timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.communicate()
        return _fail(f"agy timed out after {int(timeout)}s")
    parsed = parse_stream(stdout or "")
    ok = parsed["status"] == "SUCCESS"
    err = "" if ok else ((stderr or stdout or "").strip()[-400:] or f"agy status={parsed['status'] or 'none'}")
    return {"ok": ok, "conversation_id": parsed["conversation_id"], "response": parsed["response"],
            "subagent_ids": parsed["subagent_ids"], "error": err}


_KNOWN_ERRORS = (
    ("timed out", "timed out"),
    ("not logged in", "not signed in (run `agy` once to sign in)"),
    ("not authenticated", "not signed in (run `agy` once to sign in)"),
    ("resource_exhausted", "quota exhausted"),
    ("quota", "quota exhausted"),
    ("not eligible", "account not eligible for Antigravity"),
    ("invalid model", "invalid model (check ANTIGRAVITY_IMAGE_MODEL against `agy models`)"),
    ("binary not found", "agy binary not found"),
    ("cannot start agy", "agy could not be started"),
    ("sandbox unavailable", "sandbox unavailable: install bubblewrap (bwrap) or set ANTIGRAVITY_IMAGE_SANDBOX=off"),
    ("bwrap:", "sandbox (bwrap) failed to start"),
)


def classify_error(error: str) -> str:
    """Map agy's raw error text to a fixed message so no free-form agy output reaches Hermes."""
    low = (error or "").lower()
    for needle, message in _KNOWN_ERRORS:
        if needle in low:
            return message
    return "unknown error (see agy's log at ~/.gemini/antigravity-cli/cli.log)"


def brain_files(conversation_ids: List[str], suffixes: tuple, *, newer_than: float = 0.0,
                home: Optional[Path] = None) -> List[Path]:
    """Regular files agy saved as artifacts for these conversations, newest first."""
    root = (home or Path.home()) / ".gemini" / "antigravity-cli" / "brain"
    found: List[Path] = []
    for cid in conversation_ids:
        # Conversation ids come from agy's own output; refuse anything path-like.
        if not cid or "/" in cid or "\\" in cid or cid in (".", ".."):
            continue
        d = root / cid
        if not d.is_dir() or d.is_symlink():
            continue
        for p in d.iterdir():
            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in suffixes:
                continue
            if p.stat().st_mtime >= newer_than:
                found.append(p)
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)
