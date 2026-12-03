"""antigravity-image: agy runner and image provider (agy is mocked).

Run with the Hermes interpreter so ``agent.*`` imports resolve:
    $HERMES_PY -m pytest tests -q
"""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

PLUGIN_DIR = Path(__file__).resolve().parent.parent
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

import _agy  # noqa: E402
import image_provider as ip  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


def ok(conv="conv1", response="done", subs=()):
    return {"ok": True, "conversation_id": conv, "response": response, "subagent_ids": list(subs), "error": ""}


class FakeHome:
    """Temp HOME with an agy brain dir; patches _agy.brain_files to look there."""

    def __enter__(self):
        self.td = tempfile.TemporaryDirectory()
        self.home = Path(self.td.name)
        real = _agy.brain_files
        self.patch = patch.object(_agy, "brain_files",
                                  side_effect=lambda ids, sfx, newer_than=0.0, home=None: real(
                                      ids, sfx, newer_than=newer_than, home=self.home))
        self.patch.start()
        return self

    def brain(self, cid):
        d = self.home / ".gemini/antigravity-cli/brain" / cid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def __exit__(self, *a):
        self.patch.stop()
        self.td.cleanup()


class ChildEnvTest(unittest.TestCase):
    def test_secrets_are_not_passed_to_agy(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-secret", "ANTHROPIC_API_KEY": "x",
                                     "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1/bus"}):
            env = _agy.child_env()
        self.assertNotIn("OPENROUTER_API_KEY", env)
        self.assertNotIn("ANTHROPIC_API_KEY", env)
        self.assertEqual(env["DBUS_SESSION_BUS_ADDRESS"], "unix:path=/run/user/1/bus")
        self.assertIn("HOME", env)

    def test_model_override(self):
        with patch.dict(os.environ, {"ANTIGRAVITY_IMAGE_MODEL": "claude-sonnet-5-5-low"}):
            self.assertEqual(_agy.resolve_model(), "claude-sonnet-5-5-low")
        with patch.dict(os.environ, {"ANTIGRAVITY_IMAGE_MODEL": ""}):
            self.assertEqual(_agy.resolve_model(), _agy.DEFAULT_MODEL)

    def test_no_permission_bypass_flag(self):
        captured = {}

        class P:
            pid = 1

            def __init__(self, cmd, **kw):
                captured["cmd"], captured["kw"] = cmd, kw

            def communicate(self, timeout=None):
                return json.dumps({"event": "result", "result": {"conversation_id": "c", "status": "SUCCESS",
                                                                  "response": "r"}}), ""

        with patch.object(_agy, "agy_path", return_value="/bin/agy"), patch.object(_agy.subprocess, "Popen", P):
            res = _agy.run_agy("hi", cwd=Path("."))
        self.assertTrue(res["ok"])
        self.assertNotIn("--dangerously-skip-permissions", captured["cmd"])
        self.assertTrue(captured["kw"]["start_new_session"])
        self.assertNotIn("OPENROUTER_API_KEY", captured["kw"]["env"])


class SandboxTest(unittest.TestCase):
    def argv(self, home="/home/u"):
        return _agy.sandbox_argv(["/opt/agy/agy", "-p", "hi"], Path("/home/u/.hermes/cache/scratch/agy-img-1"),
                                 home=Path(home), bwrap="/usr/bin/bwrap", uid=1000)

    def test_home_is_hidden_and_only_agy_state_and_workspace_are_bound(self):
        a = self.argv()
        joined = " ".join(a)
        self.assertEqual(a[0], "/usr/bin/bwrap")
        self.assertIn("--tmpfs /home", joined)
        self.assertIn("--unshare-all", a)
        binds = [(a[i], a[i + 1]) for i, x in enumerate(a) if x in ("--bind", "--ro-bind", "--bind-try", "--ro-bind-try")]
        sources = {s for _, s in [(f, src) for f, src in binds]}
        self.assertEqual(sources, {"/usr", "/etc", "/home/u/.gemini", "/home/u/.config/antigravity", "/opt/agy/agy",
                                   "/home/u/.hermes/cache/scratch/agy-img-1", "/run/user/1000/bus",
                                   "/run/systemd/resolve"})
        self.assertNotIn("/home/u", sources)
        self.assertEqual(a[a.index("--") + 1:], ["/opt/agy/agy", "-p", "hi"])
        # every bind must come after the tmpfs that hides $HOME
        self.assertLess(a.index("/home"), a.index("/home/u/.gemini"))

    def test_home_outside_slash_home_is_also_hidden(self):
        self.assertIn("/root", [a for i, a in enumerate(self.argv("/root")) if i and self.argv("/root")[i - 1] == "--tmpfs"])

    def _run(self, env, bwrap):
        captured = {}

        class P:
            pid = 1

            def __init__(self, cmd, **kw):
                captured["cmd"] = cmd

            def communicate(self, timeout=None):
                return "", ""

        with patch.dict(os.environ, env), patch.object(_agy, "agy_path", return_value="/bin/true"), \
             patch.object(_agy, "bwrap_path", return_value=bwrap), patch.object(_agy.subprocess, "Popen", P):
            res = _agy.run_agy("hi", cwd=Path("."))
        return res, captured.get("cmd")

    def test_refuses_without_bwrap(self):
        res, cmd = self._run({"ANTIGRAVITY_IMAGE_SANDBOX": ""}, None)
        self.assertFalse(res["ok"])
        self.assertIsNone(cmd)
        self.assertIn("sandbox unavailable", _agy.classify_error(res["error"]))

    def test_sandboxed_by_default_and_off_only_when_explicit(self):
        _, cmd = self._run({"ANTIGRAVITY_IMAGE_SANDBOX": ""}, "/usr/bin/bwrap")
        self.assertEqual(cmd[0], "/usr/bin/bwrap")
        _, cmd = self._run({"ANTIGRAVITY_IMAGE_SANDBOX": "off"}, "/usr/bin/bwrap")
        self.assertEqual(cmd[0], "/bin/true")


class ParseStreamTest(unittest.TestCase):
    def test_collects_conversation_and_subagents(self):
        lines = [
            {"event": "init", "conversation_id": "main"},
            {"event": "step_update", "step_update": {"subagent_info": {"subagents": [{"conversation_id": "sub1"}]}}},
            {"event": "step_update", "step_update": {"subagent_info": {"subagents": [{"conversation_id": None}]}}},
            {"event": "step_update", "step_update": {"subagent_info": {"subagents": [{"conversation_id": "sub1"}]}}},
            {"event": "result", "result": {"conversation_id": "main", "status": "SUCCESS", "response": "ok"}},
        ]
        out = _agy.parse_stream("\n".join(json.dumps(x) for x in lines) + "\nnot json\n[1]")
        self.assertEqual(out, {"conversation_id": "main", "response": "ok", "status": "SUCCESS",
                               "subagent_ids": ["sub1"]})


class BrainFilesTest(unittest.TestCase):
    def test_skips_symlinks_old_files_and_path_like_ids(self):
        with FakeHome() as h:
            d = h.brain("c1")
            (d / "new.png").write_bytes(PNG)
            old = d / "old.png"
            old.write_bytes(PNG)
            os.utime(old, (time.time() - 3600, time.time() - 3600))
            (d / "link.png").symlink_to(d / "new.png")
            files = _agy.brain_files(["c1", "../c1", ".."], (".png",), newer_than=time.time() - 60)
        self.assertEqual([p.name for p in files], ["new.png"])


class ImageProviderTest(unittest.TestCase):
    def gen(self, *a, **k):
        return ip.AntigravityImageGenProvider().generate(*a, **k)

    def test_returns_artifact_from_subagent_brain_dir(self):
        with FakeHome() as h:
            def run(prompt, **kw):
                (h.brain("sub1") / "pic.jpg").write_bytes(JPG)
                return ok("main", subs=["sub1"])
            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy", side_effect=run), \
                 patch.object(ip, "save_b64_image", return_value=Path("/cache/x.jpg")) as save:
                out = self.gen("a cat", "portrait")
        self.assertTrue(out["success"], out)
        self.assertEqual(out["image"], "/cache/x.jpg")
        self.assertEqual(save.call_args.kwargs["extension"], "jpg")
        self.assertEqual(base64.b64decode(save.call_args.args[0]), JPG)

    def test_non_image_artifact_is_not_returned(self):
        with FakeHome() as h:
            def run(prompt, **kw):
                (h.brain("main") / "fake.png").write_bytes(b"<html>not an image</html>")
                return ok("main", response="sorry")
            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy", side_effect=run):
                out = self.gen("a cat")
        self.assertFalse(out["success"])
        self.assertEqual(out["error_type"], "no_image")

    def test_no_file_is_an_error_not_a_fake_success(self):
        with FakeHome():
            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy", return_value=ok("main", "sorry")):
                out = self.gen("a cat")
        self.assertFalse(out["success"])
        self.assertEqual(out["error_type"], "no_image")

    def test_agy_reply_and_raw_error_never_reach_hermes(self):
        secret = "OPENROUTER_API_KEY=sk-leaked"
        with FakeHome():
            for res in (ok("main", response=secret),
                        {"ok": False, "conversation_id": "main", "response": secret,
                         "subagent_ids": [], "error": "boom " + secret},
                        {"ok": False, "conversation_id": "", "response": "", "subagent_ids": [],
                         "error": secret}):
                with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                     patch.object(_agy, "run_agy", return_value=res):
                    out = self.gen("a cat")
                self.assertFalse(out["success"])
                self.assertNotIn("sk-leaked", json.dumps(out))

    def test_known_errors_are_mapped(self):
        self.assertEqual(_agy.classify_error("RESOURCE_EXHAUSTED (code 429)"), "quota exhausted")
        self.assertIn("unknown error", _agy.classify_error("random text with sk-123"))
        self.assertNotIn("sk-123", _agy.classify_error("random text with sk-123"))

    def test_empty_prompt_rejected(self):
        self.assertFalse(self.gen("  ")["success"])

    def test_missing_agy(self):
        with patch.object(_agy, "agy_path", return_value=None):
            out = self.gen("a cat")
        self.assertEqual(out["error_type"], "auth_required")

    def test_secret_file_reference_is_refused_before_agy_runs(self):
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env"
            env_file.write_text("OPENROUTER_API_KEY=sk-secret\n")
            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy") as run:
                out = self.gen("edit this", image_url=str(env_file))
        self.assertFalse(out["success"])
        self.assertEqual(out["error_type"], "invalid_argument")
        run.assert_not_called()

    def test_non_image_local_file_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            notes = Path(td) / "notes.png"
            notes.write_text("password=hunter2")
            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy") as run:
                out = self.gen("edit this", image_url=str(notes))
        self.assertFalse(out["success"])
        self.assertIn("not a PNG", out["error"])
        run.assert_not_called()

    def test_private_url_reference_is_refused(self):
        with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
             patch.object(_agy, "run_agy") as run:
            out = self.gen("edit this", image_url="http://192.168.1.1/admin.png")
        self.assertFalse(out["success"])
        self.assertIn("cannot download reference image", out["error"])
        run.assert_not_called()

    def test_unsupported_scheme_is_refused(self):
        with patch.object(_agy, "agy_path", return_value="/bin/agy"):
            out = self.gen("edit this", image_url="file:///etc/passwd")
        self.assertFalse(out["success"])

    def test_valid_local_and_data_references_are_staged(self):
        with FakeHome() as h, tempfile.TemporaryDirectory() as td:
            src = Path(td) / "photo.bin"
            src.write_bytes(PNG)
            data_url = "data:image/jpeg;base64," + base64.b64encode(JPG).decode()
            seen = {}

            def run(prompt, cwd, **kw):
                seen["prompt"], seen["files"] = prompt, sorted(p.name for p in Path(cwd).iterdir())
                (h.brain("main") / "out.png").write_bytes(PNG)
                return ok("main")

            with patch.object(_agy, "agy_path", return_value="/bin/agy"), \
                 patch.object(_agy, "run_agy", side_effect=run), \
                 patch.object(ip, "save_b64_image", return_value=Path("/cache/y.png")):
                out = self.gen("restyle", "square", image_url=str(src), reference_image_urls=[data_url])
        self.assertTrue(out["success"], out)
        self.assertEqual(out["modality"], "image")
        self.assertEqual(seen["files"], ["ref0.png", "ref1.jpg"])
        self.assertIn("source image to edit", seen["prompt"])
        self.assertIn("square 1:1", seen["prompt"])


if __name__ == "__main__":
    unittest.main()
