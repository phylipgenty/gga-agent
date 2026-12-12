"""Lightweight frame diffing, HUD/score change detection, and image cropping."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]


@dataclass(slots=True)
class PerceptionResult:
    """Compact summary extracted from an observation without retaining raw JPEGs."""
    image_hash: str
    frame_diff: float
    intra_step_diff: float
    history_diff: float
    ui_diff: float
    is_frozen: bool
    ui_changed: bool
    mean_luma: float


class Perception:
    """Computes fast visual change metrics across obs.image, obs.frames, and obs.history."""

    def __init__(
        self,
        downsample_width: int = 160,
        downsample_height: int = 90,
        frame_diff_threshold: float = 1.5,
        ui_region_top_ratio: float = 0.15,
        ui_change_threshold: float = 2.0,
    ) -> None:
        self.downsample_width = max(16, int(downsample_width))
        self.downsample_height = max(16, int(downsample_height))
        self.frame_diff_threshold = float(frame_diff_threshold)
        self.ui_region_top_ratio = min(0.5, max(0.05, float(ui_region_top_ratio)))
        self.ui_change_threshold = float(ui_change_threshold)

        self._prev_gray: Any = None
        self._prev_hash: str | None = None

    def reset(self) -> None:
        """Clear cached frame state between episodes."""
        self._prev_gray = None
        self._prev_hash = None

    def _decode_gray(self, jpeg_bytes: bytes) -> Any:
        """Decode image bytes to a tiny float32 grayscale array, or None if unreadable."""
        if not jpeg_bytes or Image is None or np is None:
            return None
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                gray = img.convert("L").resize(
                    (self.downsample_width, self.downsample_height),
                    Image.Resampling.BILINEAR,
                )
                return np.asarray(gray, dtype=np.float32)
        except Exception:
            return None

    @staticmethod
    def _mean_abs_diff(a: Any, b: Any) -> float:
        if a is None or b is None or np is None:
            return 0.0
        if a.shape != b.shape:
            return 255.0
        return float(np.mean(np.abs(a - b)))

    def analyze(self, obs: Any) -> PerceptionResult:
        """Compute frame diffing and UI change signals for the current observation."""
        image_bytes = getattr(obs, "image", b"") or b""
        image_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
        curr_gray = self._decode_gray(image_bytes)

        if curr_gray is not None and self._prev_gray is not None:
            frame_diff = self._mean_abs_diff(curr_gray, self._prev_gray)
            top_rows = max(1, int(curr_gray.shape[0] * self.ui_region_top_ratio))
            ui_diff = self._mean_abs_diff(curr_gray[:top_rows, :], self._prev_gray[:top_rows, :])
        elif self._prev_hash is None:
            # First frame of an episode is not considered frozen yet
            frame_diff = self.frame_diff_threshold + 1.0
            ui_diff = 0.0
        else:
            # Fallback when images are synthetic/non-JPEG bytes (e.g. unit tests)
            frame_diff = 0.0 if image_hash == self._prev_hash else 10.0
            ui_diff = frame_diff

        intra_step_diff = 0.0
        obs_frames = getattr(obs, "frames", None) or []
        if len(obs_frames) >= 2:
            first_bytes = obs_frames[0][1]
            last_bytes = obs_frames[-1][1]
            if first_bytes == last_bytes:
                intra_step_diff = 0.0
            else:
                g0 = self._decode_gray(first_bytes)
                g1 = curr_gray if last_bytes == image_bytes else self._decode_gray(last_bytes)
                intra_step_diff = (
                    self._mean_abs_diff(g0, g1) if (g0 is not None and g1 is not None) else 10.0
                )

        history_diff = 0.0
        obs_history = getattr(obs, "history", None) or []
        if len(obs_history) >= 2:
            h0_bytes = obs_history[0][1]
            h1_bytes = obs_history[-1][1]
            if h0_bytes != h1_bytes:
                hg0 = self._decode_gray(h0_bytes)
                hg1 = self._decode_gray(h1_bytes)
                history_diff = (
                    self._mean_abs_diff(hg0, hg1) if (hg0 is not None and hg1 is not None) else 10.0
                )

        mean_luma = float(np.mean(curr_gray)) if (curr_gray is not None and np is not None) else 0.0

        self._prev_gray = curr_gray
        self._prev_hash = image_hash

        effective_motion = max(frame_diff, intra_step_diff)
        is_frozen = effective_motion < self.frame_diff_threshold
        ui_changed = ui_diff >= self.ui_change_threshold

        return PerceptionResult(
            image_hash=image_hash,
            frame_diff=round(frame_diff, 3),
            intra_step_diff=round(intra_step_diff, 3),
            history_diff=round(history_diff, 3),
            ui_diff=round(ui_diff, 3),
            is_frozen=is_frozen,
            ui_changed=ui_changed,
            mean_luma=round(mean_luma, 2),
        )

    @staticmethod
    def crop_jpeg(
        jpeg_bytes: bytes,
        box: tuple[int, int, int, int],
        quality: int = 80,
    ) -> bytes:
        """Crop (left, top, right, bottom) from JPEG bytes, clamping to image bounds."""
        if not jpeg_bytes or Image is None:
            return jpeg_bytes
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            w, h = img.size
            x0 = max(0, min(w - 1, int(box[0])))
            y0 = max(0, min(h - 1, int(box[1])))
            x1 = max(x0 + 1, min(w, int(box[2])))
            y1 = max(y0 + 1, min(h, int(box[3])))
            cropped = img.crop((x0, y0, x1, y1))
            buf = io.BytesIO()
            cropped.convert("RGB").save(buf, format="JPEG", quality=quality)
            return buf.getvalue()

    @staticmethod
    def resize_jpeg(
        jpeg_bytes: bytes,
        max_width: int = 640,
        max_height: int = 360,
        quality: int = 75,
    ) -> bytes:
        """Downscale JPEG bytes for low-latency VLM prompts."""
        if not jpeg_bytes or Image is None:
            return jpeg_bytes
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            img.thumbnail((max_width, max_height), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
