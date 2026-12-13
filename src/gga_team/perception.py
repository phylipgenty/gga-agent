"""Generalist vision primitives: frame diffing, motion/entity tracking, UI candidates, and VLM overlays."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


@dataclass(slots=True)
class PerceptionResult:
    """Compact visual telemetry extracted from an observation without retaining raw JPEGs."""
    image_hash: str
    frame_diff: float
    intra_step_diff: float
    history_diff: float
    ui_diff: float
    is_frozen: bool
    ui_changed: bool
    mean_luma: float
    active_area_ratio: float = 0.0
    scene_changed: bool = False
    motion_centroid: tuple[int, int] | None = None
    motion_vector: tuple[float, float] = (0.0, 0.0)
    motion_bbox: tuple[int, int, int, int] | None = None
    button_candidates: list[tuple[int, int]] = field(default_factory=list)


class Perception:
    """Computes fast visual change, motion, scene-transition, and clickable-UI signals."""

    def __init__(
        self,
        downsample_width: int = 160,
        downsample_height: int = 90,
        frame_diff_threshold: float = 1.5,
        ui_region_top_ratio: float = 0.15,
        ui_change_threshold: float = 2.0,
        motion_pixel_threshold: float = 12.0,
        scene_change_diff_threshold: float = 24.0,
        scene_change_area_threshold: float = 0.45,
    ) -> None:
        self.downsample_width = max(16, int(downsample_width))
        self.downsample_height = max(16, int(downsample_height))
        self.frame_diff_threshold = float(frame_diff_threshold)
        self.ui_region_top_ratio = min(0.5, max(0.05, float(ui_region_top_ratio)))
        self.ui_change_threshold = float(ui_change_threshold)
        self.motion_pixel_threshold = float(motion_pixel_threshold)
        self.scene_change_diff_threshold = float(scene_change_diff_threshold)
        self.scene_change_area_threshold = float(scene_change_area_threshold)

        self._prev_gray: Any = None
        self._prev_hash: str | None = None
        self._prev_centroid: tuple[int, int] | None = None

    def reset(self) -> None:
        """Clear cached frame state between episodes."""
        self._prev_gray = None
        self._prev_hash = None
        self._prev_centroid = None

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

    def _compute_motion_features(
        self,
        diff_map: Any,
        viewport_w: int,
        viewport_h: int,
    ) -> tuple[float, tuple[int, int] | None, tuple[int, int, int, int] | None]:
        """Extract active area ratio, intensity-weighted centroid, and bounding box."""
        if diff_map is None or np is None:
            return 0.0, None, None
        h, w = diff_map.shape
        mask = diff_map >= self.motion_pixel_threshold
        active_count = int(np.count_nonzero(mask))
        if active_count == 0:
            return 0.0, None, None

        active_ratio = active_count / float(h * w)
        ys, xs = np.nonzero(mask)
        weights = diff_map[ys, xs]
        total_w = float(np.sum(weights))
        if total_w <= 0.0:
            return active_ratio, None, None

        sx = viewport_w / float(w)
        sy = viewport_h / float(h)
        cx = int(round(float(np.sum(xs * weights) / total_w) * sx))
        cy = int(round(float(np.sum(ys * weights) / total_w) * sy))
        cx = max(0, min(viewport_w - 1, cx))
        cy = max(0, min(viewport_h - 1, cy))

        x0 = max(0, min(viewport_w - 1, int(round(float(xs.min()) * sx))))
        y0 = max(0, min(viewport_h - 1, int(round(float(ys.min()) * sy))))
        x1 = max(x0, min(viewport_w - 1, int(round(float(xs.max() + 1) * sx))))
        y1 = max(y0, min(viewport_h - 1, int(round(float(ys.max() + 1) * sy))))
        return active_ratio, (cx, cy), (x0, y0, x1, y1)

    def detect_button_candidates(
        self,
        gray: Any,
        viewport_w: int,
        viewport_h: int,
        top_k: int = 4,
    ) -> list[tuple[int, int]]:
        """Locate prominent high-contrast UI/button candidate centers inside the safe interior.

        Uses coarse cell-level edge + contrast energy on the downsampled grayscale frame,
        avoiding the outer 10% border where edge-scrolling can be triggered.
        """
        if gray is None or np is None:
            return [(viewport_w // 2, viewport_h // 2)]

        h, w = gray.shape
        if h < 12 or w < 12:
            return [(viewport_w // 2, viewport_h // 2)]

        # Fast horizontal & vertical gradient magnitude
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        edge_energy = gx + gy
        global_med = float(np.median(gray))
        contrast = np.abs(gray - global_med)
        salience = edge_energy + 0.5 * contrast

        # Evaluate on a 10x8 coarse interior grid (10%..90% of viewport)
        grid_x, grid_y = 10, 8
        margin_x = max(1, int(w * 0.10))
        margin_y = max(1, int(h * 0.10))
        inner_w = max(1, w - 2 * margin_x)
        inner_h = max(1, h - 2 * margin_y)
        cell_w = inner_w / float(grid_x)
        cell_h = inner_h / float(grid_y)

        scored: list[tuple[float, int, int]] = []
        for gy_i in range(grid_y):
            y0 = margin_y + int(gy_i * cell_h)
            y1 = max(y0 + 1, margin_y + int((gy_i + 1) * cell_h))
            for gx_i in range(grid_x):
                x0 = margin_x + int(gx_i * cell_w)
                x1 = max(x0 + 1, margin_x + int((gx_i + 1) * cell_w))
                patch = salience[y0:y1, x0:x1]
                score = float(np.mean(patch))
                # Gentle centrality prior (buttons are usually in central 60% of menus)
                nx = (gx_i + 0.5) / grid_x - 0.5
                ny = (gy_i + 0.5) / grid_y - 0.5
                center_weight = max(0.55, 1.0 - 0.45 * (nx * nx + ny * ny) * 2.0)
                vx = int(round(((x0 + x1) * 0.5) * (viewport_w / float(w))))
                vy = int(round(((y0 + y1) * 0.5) * (viewport_h / float(h))))
                vx = max(0, min(viewport_w - 1, vx))
                vy = max(0, min(viewport_h - 1, vy))
                scored.append((score * center_weight, vx, vy))

        scored.sort(key=lambda item: item[0], reverse=True)

        # Non-maximum suppression so candidates are spatially distinct
        min_dist_sq = (min(viewport_w, viewport_h) * 0.12) ** 2
        picked: list[tuple[int, int]] = []
        for score, vx, vy in scored:
            if score < 4.0 and picked:
                break
            if all((vx - px) ** 2 + (vy - py) ** 2 >= min_dist_sq for px, py in picked):
                picked.append((vx, vy))
                if len(picked) >= top_k:
                    break

        if not picked:
            picked.append((viewport_w // 2, viewport_h // 2))
        return picked

    def analyze(self, obs: Any, *, detect_buttons: bool = False) -> PerceptionResult:
        """Compute frame diffing, motion tracking, scene transitions, and optional UI candidates."""
        image_bytes = getattr(obs, "image", b"") or b""
        info = getattr(obs, "info", None) or {}
        viewport_w = int(info.get("width") or 1600)
        viewport_h = int(info.get("height") or 1000)

        image_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
        curr_gray = self._decode_gray(image_bytes)

        diff_map = None
        if curr_gray is not None and self._prev_gray is not None and curr_gray.shape == self._prev_gray.shape:
            diff_map = np.abs(curr_gray - self._prev_gray)
            frame_diff = float(np.mean(diff_map))
            top_rows = max(1, int(curr_gray.shape[0] * self.ui_region_top_ratio))
            ui_diff = float(np.mean(diff_map[:top_rows, :]))
        elif self._prev_hash is None:
            # First frame of an episode is not considered frozen yet
            frame_diff = self.frame_diff_threshold + 1.0
            ui_diff = 0.0
        else:
            # Fallback when images are synthetic/non-JPEG bytes (e.g. unit tests)
            frame_diff = 0.0 if image_hash == self._prev_hash else 10.0
            ui_diff = frame_diff

        intra_step_diff = 0.0
        intra_diff_map = None
        obs_frames = getattr(obs, "frames", None) or []
        if len(obs_frames) >= 2:
            first_bytes = obs_frames[0][1]
            last_bytes = obs_frames[-1][1]
            if first_bytes == last_bytes:
                intra_step_diff = 0.0
            else:
                g0 = self._decode_gray(first_bytes)
                g1 = curr_gray if last_bytes == image_bytes else self._decode_gray(last_bytes)
                if g0 is not None and g1 is not None and g0.shape == g1.shape:
                    intra_diff_map = np.abs(g1 - g0)
                    intra_step_diff = float(np.mean(intra_diff_map))
                else:
                    intra_step_diff = 10.0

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

        # Prefer intra-step diff map for instantaneous sprite motion if available, else inter-step
        motion_source = intra_diff_map if (intra_diff_map is not None and intra_step_diff >= self.frame_diff_threshold) else diff_map
        active_area_ratio, motion_centroid, motion_bbox = self._compute_motion_features(
            motion_source, viewport_w, viewport_h
        )

        scene_changed = (
            self._prev_hash is not None
            and (
                frame_diff >= self.scene_change_diff_threshold
                or active_area_ratio >= self.scene_change_area_threshold
            )
        )

        motion_vector = (0.0, 0.0)
        if motion_centroid is not None and self._prev_centroid is not None and not scene_changed:
            motion_vector = (
                float(motion_centroid[0] - self._prev_centroid[0]),
                float(motion_centroid[1] - self._prev_centroid[1]),
            )

        mean_luma = float(np.mean(curr_gray)) if (curr_gray is not None and np is not None) else 0.0
        effective_motion = max(frame_diff, intra_step_diff)
        is_frozen = effective_motion < self.frame_diff_threshold
        ui_changed = ui_diff >= self.ui_change_threshold

        button_candidates: list[tuple[int, int]] = []
        if detect_buttons or is_frozen or self._prev_hash is None:
            button_candidates = self.detect_button_candidates(curr_gray, viewport_w, viewport_h)

        self._prev_gray = curr_gray
        self._prev_hash = image_hash
        self._prev_centroid = None if scene_changed else motion_centroid

        return PerceptionResult(
            image_hash=image_hash,
            frame_diff=round(frame_diff, 3),
            intra_step_diff=round(intra_step_diff, 3),
            history_diff=round(history_diff, 3),
            ui_diff=round(ui_diff, 3),
            is_frozen=is_frozen,
            ui_changed=ui_changed,
            mean_luma=round(mean_luma, 2),
            active_area_ratio=round(active_area_ratio, 4),
            scene_changed=scene_changed,
            motion_centroid=motion_centroid,
            motion_vector=motion_vector,
            motion_bbox=motion_bbox,
            button_candidates=button_candidates,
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

    @staticmethod
    def annotate_grid_jpeg(
        jpeg_bytes: bytes,
        viewport_w: int,
        viewport_h: int,
        *,
        cols: int = 4,
        rows: int = 4,
        max_width: int = 768,
        max_height: int = 480,
        quality: int = 78,
    ) -> bytes:
        """Overlay a labeled pixel-coordinate grid onto a resized frame for VLM click/aim grounding."""
        if not jpeg_bytes or Image is None or ImageDraw is None:
            return jpeg_bytes
        try:
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((max_width, max_height), Image.Resampling.BILINEAR)
                w, h = rgb.size
                draw = ImageDraw.Draw(rgb)
                line_color = (0, 255, 180)
                text_bg = (0, 0, 0)
                text_fg = (255, 255, 0)

                for c in range(1, max(2, cols)):
                    gx = int(round(w * c / cols))
                    vx = int(round(viewport_w * c / cols))
                    draw.line([(gx, 0), (gx, h)], fill=line_color, width=1)
                    label = f"x={vx}"
                    draw.rectangle([(gx + 2, 2), (gx + 2 + len(label) * 6 + 2, 14)], fill=text_bg)
                    draw.text((gx + 3, 3), label, fill=text_fg)

                for r in range(1, max(2, rows)):
                    gy = int(round(h * r / rows))
                    vy = int(round(viewport_h * r / rows))
                    draw.line([(0, gy), (w, gy)], fill=line_color, width=1)
                    label = f"y={vy}"
                    draw.rectangle([(2, gy + 2), (2 + len(label) * 6 + 2, gy + 14)], fill=text_bg)
                    draw.text((3, gy + 3), label, fill=text_fg)

                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=quality)
                return buf.getvalue()
        except Exception:
            return jpeg_bytes

    @staticmethod
    def make_history_strip(
        frames: list[tuple[float, bytes]],
        current_image: bytes,
        *,
        max_panels: int = 4,
        panel_width: int = 240,
        panel_height: int = 135,
        quality: int = 72,
    ) -> bytes:
        """Build a horizontal multi-frame montage (oldest -> current) for background Coach prompts."""
        if Image is None:
            return current_image
        candidates = [jpg for _, jpg in (frames or []) if jpg]
        if current_image and (not candidates or candidates[-1] != current_image):
            candidates.append(current_image)
        if not candidates:
            return current_image

        if len(candidates) > max_panels:
            idxs = [round(i * (len(candidates) - 1) / (max_panels - 1)) for i in range(max_panels)]
            selected = [candidates[i] for i in idxs]
        else:
            selected = candidates

        panels = []
        for raw in selected:
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    p = im.convert("RGB")
                    p.thumbnail((panel_width, panel_height), Image.Resampling.BILINEAR)
                    panels.append(p)
            except Exception:
                continue

        if not panels:
            return current_image

        total_w = sum(p.width for p in panels)
        max_h = max(p.height for p in panels)
        sheet = Image.new("RGB", (total_w, max_h))
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
