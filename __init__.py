"""Antigravity image backend: registers ``image_gen.provider: antigravity``.

A standalone plugin because Hermes never calls ``register(ctx)`` on
``kind: model-provider`` plugins, so the Antigravity chat provider cannot
register an image backend itself.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    try:
        from .image_provider import AntigravityImageGenProvider
    except Exception as exc:  # never break plugin load
        logger.warning("antigravity-image: cannot import provider: %s", exc)
        return
    if not hasattr(ctx, "register_image_gen_provider"):
        logger.warning("antigravity-image: register_image_gen_provider unavailable in this Hermes build")
        return
    ctx.register_image_gen_provider(AntigravityImageGenProvider())
