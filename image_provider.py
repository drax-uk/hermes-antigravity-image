"""``image_gen.provider: antigravity`` -- images from agy's built-in image-generator subagent.

Hardening over upstream:
- Reference URLs download through Hermes' SSRF-safe fetcher (no LAN / loopback /
  cloud-metadata targets, redirects re-validated, 25 MB cap).
- Local reference paths go through Hermes' read guard (credential stores,
  ``.env`` files, ``~/.ssh`` ... are refused) and must be real images by magic
  bytes, so a prompt-injected "reference image" cannot ship a secret to Google.
- An unusable reference fails the call instead of being silently dropped.
- The returned artifact must be a real image created during this call.
"""
from __future__ import annotations

import base64
import binascii
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO, ImageGenProvider, error_response, resolve_aspect_ratio, save_b64_image,
    success_response)

try:
    from . import _agy
except ImportError:  # loaded as a top-level module (tests)
    import _agy  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

PROVIDER = "antigravity"
MODEL_ID = "agy-image-generator"
MAX_REFERENCES = 3
MAX_IMAGE_BYTES = 25 * 1024 * 1024
_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_RATIO_TEXT = {"landscape": "landscape 16:9", "portrait": "portrait 9:16", "square": "square 1:1"}


class ReferenceError_(ValueError):
    """A reference image could not be used safely."""


def sniff_image(data: bytes) -> Optional[str]:
    """Image extension from magic bytes, or ``None`` if *data* is not a supported image."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def _read_capped(path: Path) -> bytes:
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ReferenceError_(f"{path.name} is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    return path.read_bytes()


def _local_reference(ref: str) -> bytes:
    from agent.file_safety import get_read_block_error

    raw = Path(ref).expanduser()
    blocked = get_read_block_error(str(raw))
    if blocked:
        raise ReferenceError_(blocked)
    src = raw.resolve()
    if str(src) != str(raw) and get_read_block_error(str(src)):
        raise ReferenceError_(get_read_block_error(str(src)) or "path is blocked")
    if not src.is_file():
        raise ReferenceError_(f"reference image not found: {ref}")
    return _read_capped(src)


def _url_reference(ref: str) -> bytes:
    from agent.image_gen_provider import save_url_image

    try:
        cached = save_url_image(ref, prefix="antigravity-ref", timeout=30.0, max_bytes=MAX_IMAGE_BYTES)
    except Exception as exc:  # noqa: BLE001 - network, SSRF refusal, HTTP or size error
        raise ReferenceError_(f"cannot download reference image: {exc}") from exc
    try:
        return _read_capped(cached)
    finally:
        cached.unlink(missing_ok=True)


def _data_reference(ref: str) -> bytes:
    header, _, payload = ref.partition(",")
    if ";base64" not in header:
        raise ReferenceError_("only base64 data: URLs are supported")
    if len(payload) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ReferenceError_("data: URL image is too large")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReferenceError_(f"invalid base64 image: {exc}") from exc


def stage_reference(ref: str, workdir: Path, idx: int) -> Path:
    """Copy one reference image into *workdir*; raise :class:`ReferenceError_` if unsafe or not an image."""
    ref = ref.strip()
    if ref.startswith(("http://", "https://")):
        data = _url_reference(ref)
    elif ref.startswith("data:"):
        data = _data_reference(ref)
    elif "://" in ref:
        raise ReferenceError_(f"unsupported reference URL scheme: {ref.split('://', 1)[0]}")
    else:
        data = _local_reference(ref)
    ext = sniff_image(data)
    if ext is None:
        raise ReferenceError_("reference is not a PNG, JPEG, WebP or GIF image")
    dest = workdir / f"ref{idx}.{ext}"
    dest.write_bytes(data)
    return dest


def build_prompt(prompt: str, aspect: str, staged: List[Path], editing: bool) -> str:
    text = f"Generate an image ({_RATIO_TEXT[aspect]}): {prompt.strip()}\n"
    if staged:
        role = "the source image to edit" if editing else "style/composition references"
        text += f"Use these images as {role}: " + ", ".join(str(p) for p in staged) + "\n"
    text += "Do not run any commands. Only generate the image and reply with its absolute file path."
    return text


class AntigravityImageGenProvider(ImageGenProvider):
    @property
    def name(self) -> str:
        return PROVIDER

    @property
    def display_name(self) -> str:
        return "Antigravity (agy subscription)"

    def is_available(self) -> bool:
        return _agy.agy_path() is not None

    def list_models(self) -> List[Dict[str, Any]]:
        return [{"id": MODEL_ID, "display": "agy image-generator subagent", "speed": "~20-120s",
                 "strengths": "Uses your Antigravity subscription quota; no API key"}]

    def default_model(self) -> Optional[str]:
        return MODEL_ID

    def get_setup_schema(self) -> Dict[str, Any]:
        return {"name": self.display_name, "badge": "subscription",
                "tag": "Runs the signed-in agy CLI; no API key", "env_vars": []}

    def capabilities(self) -> Dict[str, Any]:
        return {"modalities": ["text", "image"], "max_reference_images": MAX_REFERENCES}

    def generate(self, prompt: str, aspect_ratio: str = DEFAULT_ASPECT_RATIO, *, image_url: Optional[str] = None,
                 reference_image_urls: Optional[List[str]] = None, **kwargs: Any) -> Dict[str, Any]:
        aspect = resolve_aspect_ratio(aspect_ratio)

        def fail(msg: str, kind: str = "provider_error") -> Dict[str, Any]:
            return error_response(error=msg, error_type=kind, provider=PROVIDER, model=MODEL_ID,
                                  prompt=prompt if isinstance(prompt, str) else "", aspect_ratio=aspect)

        if not isinstance(prompt, str) or not prompt.strip():
            return fail("Prompt is required and must be a non-empty string", "invalid_argument")
        if not self.is_available():
            return fail("agy binary not found; install the Antigravity CLI and sign in", "auth_required")

        refs = [r for r in ([image_url] if image_url else []) + list(reference_image_urls or [])
                if isinstance(r, str) and r.strip()]
        if len(refs) > MAX_REFERENCES:
            refs = refs[:MAX_REFERENCES]

        workdir = _agy.scratch_dir("agy-img-")
        try:
            try:
                staged = [stage_reference(r, workdir, i) for i, r in enumerate(refs)]
            except ReferenceError_ as exc:
                return fail(f"Reference image rejected: {exc}", "invalid_argument")

            started = time.time() - 1
            timeout = float(kwargs.get("timeout") or 300)
            res = _agy.run_agy(build_prompt(prompt, aspect, staged, bool(image_url)), cwd=workdir,
                               timeout=timeout)
            if not res["conversation_id"]:
                return fail("agy failed: " + _agy.classify_error(res["error"]), "provider_error")
            files = _agy.brain_files([res["conversation_id"], *res["subagent_ids"]], _SUFFIXES,
                                     newer_than=started)
            for path in files:
                if path.stat().st_size > MAX_IMAGE_BYTES * 2:
                    continue
                data = path.read_bytes()
                ext = sniff_image(data)
                if ext is None:
                    continue
                saved = save_b64_image(base64.b64encode(data).decode("ascii"), prefix=PROVIDER, extension=ext)
                return success_response(image=str(saved), model=MODEL_ID, prompt=prompt, aspect_ratio=aspect,
                                        provider=PROVIDER, modality="image" if staged else "text",
                                        extra={"agy_conversation_id": res["conversation_id"]})
            # Never echo agy's reply text back to Hermes: headless agy can read files outside
            # its workspace, so a prompt-injected reply could carry file contents into the chat.
            if res["ok"]:
                detail = "agy finished but produced no image"
            else:
                detail = "agy failed: " + _agy.classify_error(res["error"])
            return fail(detail, "no_image")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
