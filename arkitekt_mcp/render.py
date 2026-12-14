"""Arrays to pictures an agent can look at: pure numpy, no server."""

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image as PILImage

#: Colours for a composite, by channel count; past three they cycle.
PALETTES = {
    1: ["#ffffff"],
    2: ["#00ff00", "#ff00ff"],
    3: ["#ff0000", "#00ff00", "#0000ff"],
}
CYCLE = ["#00ffff", "#ff00ff", "#ffff00", "#ff0000", "#00ff00", "#0000ff", "#ffffff"]


def palette(count: int) -> list[str]:
    return PALETTES.get(count) or [CYCLE[i % len(CYCLE)] for i in range(count)]


def channel_colors(
    count: int, drawn: Sequence[int] | None, display: Sequence[Sequence[int] | None]
) -> tuple[list[str], list[str]]:
    """Each plane's colour and where it came from: its channel's display colour, else the palette.

    ``drawn`` are the channel indices behind the planes (``None``: no channel axis drawn).
    ``display`` is RGBA per channel of the dataset, ``None`` for a channel without a tint.
    """
    fallback = palette(count)
    channels = list(drawn) if drawn is not None else ([0] if len(display) == 1 else [])
    colors, sources = [], []
    for i in range(count):
        tint = (
            display[channels[i]]
            if i < len(channels) and channels[i] < len(display)
            else None
        )
        if tint is None:
            colors.append(fallback[i])
            sources.append("palette")
        else:
            colors.append("#{:02x}{:02x}{:02x}".format(*tint[:3]))
            sources.append("display")
    return colors, sources


def rgb(color: str) -> np.ndarray:
    value = color.lstrip("#")
    return (
        np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255
    )


def limits(
    plane: np.ndarray, low: float = 1.0, high: float = 99.5
) -> tuple[float, float]:
    """The percentile window a plane is shown in."""
    finite = plane[np.isfinite(plane)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [low, high])
    return float(lo), float(hi) if hi > lo else float(lo) + 1.0


def normalize(plane: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    return np.clip((plane.astype(np.float32) - lo) / (hi - lo), 0, 1)


def composite(
    planes: Sequence[np.ndarray],
    windows: Sequence[tuple[float, float]],
    colors: Sequence[str],
) -> np.ndarray:
    """Additive colour composite of 2D planes, as uint8 RGB."""
    out = np.zeros((*planes[0].shape, 3), dtype=np.float32)
    for plane, window, color in zip(planes, windows, colors, strict=True):
        out += normalize(plane, window)[..., None] * rgb(color)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def grid(
    planes: Sequence[np.ndarray], windows: Sequence[tuple[float, float]], gap: int = 4
) -> np.ndarray:
    """Each plane in grey, side by side in rows of up to four, as uint8."""
    columns = min(4, len(planes))
    rows = -(-len(planes) // columns)
    h, w = planes[0].shape
    out = np.full(
        (rows * h + (rows - 1) * gap, columns * w + (columns - 1) * gap),
        40,
        dtype=np.uint8,
    )
    for i, (plane, window) in enumerate(zip(planes, windows, strict=True)):
        r, c = divmod(i, columns)
        out[r * (h + gap) : r * (h + gap) + h, c * (w + gap) : c * (w + gap) + w] = (
            normalize(plane, window) * 255
        )
    return out


def fit(image: np.ndarray, max_size: int) -> np.ndarray:
    """Downscaled so its long edge is at most ``max_size``; never upscaled."""
    h, w = image.shape[:2]
    scale = max_size / max(h, w)
    if scale >= 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(
        PILImage.fromarray(image).resize(size, PILImage.Resampling.LANCZOS)
    )


def png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    PILImage.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class Plan:
    """What to read from one pyramid level, and how to reduce it to (channel, y, x)."""

    selection: tuple[slice | int | list[int], ...]
    """Per axis of the level: a range, one index, or (the channel axis) a list."""
    project: tuple[int, ...]
    """Axes of the read result to max-project away (after the int indices are gone)."""
    channel: int | None
    """The channel axis of the result after projection, if any."""
    elements: int


def plan(
    axis_names: Sequence[str],
    axis_types: Sequence[str],
    shape0: Sequence[int],
    shape: Sequence[int],
    *,
    index: Mapping[str, int] | None = None,
    project: Sequence[str] = (),
    channels: Sequence[int] | None = None,
    crop: Mapping[str, Sequence[int]] | None = None,
) -> Plan:
    """Plan a read of a level of shape ``shape`` (level 0 is ``shape0``).

    The last two SPACE axes are the picture. ``index`` and ``crop`` are in level-0 pixels.
    Other SPACE axes default to their middle, every other axis to 0.
    """
    index, crop = dict(index or {}), dict(crop or {})
    unknown = (set(index) | set(project) | set(crop)) - set(axis_names)
    if unknown:
        raise ValueError(
            f"Unknown axes {sorted(unknown)}; the dataset has {list(axis_names)}."
        )
    spatial = [i for i, t in enumerate(axis_types) if t == "SPACE"]
    if len(spatial) < 2:
        raise ValueError(
            f"Need two SPACE axes to draw, the dataset has {list(zip(axis_names, axis_types, strict=True))}."
        )
    yx = set(spatial[-2:])
    channel_axis = next((i for i, t in enumerate(axis_types) if t == "CHANNEL"), None)

    selection: list[slice | int | list[int]] = []
    kept: list[int] = []
    for i, name in enumerate(axis_names):
        factor = shape[i] / shape0[i]
        if i in yx or name in project:
            start, stop = crop.get(name, (0, shape0[i]))
            lo = max(0, int(start * factor))
            hi = min(shape[i], max(lo + 1, int(np.ceil(stop * factor))))
            selection.append(slice(lo, hi))
            kept.append(i)
        elif i == channel_axis:
            chosen = list(channels) if channels is not None else list(range(shape[i]))
            bad = [c for c in chosen if not 0 <= c < shape[i]]
            if bad:
                raise ValueError(
                    f"Channels {bad} out of range; '{name}' has {shape[i]}."
                )
            selection.append(chosen)
            kept.append(i)
        else:
            default = shape0[i] // 2 if axis_types[i] == "SPACE" else 0
            at = index.get(name, default)
            if not 0 <= at < shape0[i]:
                raise ValueError(
                    f"Index {at} out of range for '{name}' (size {shape0[i]})."
                )
            selection.append(min(shape[i] - 1, int(at * factor)))

    projected = tuple(
        kept.index(i)
        for i, name in enumerate(axis_names)
        if name in project and i not in yx
    )
    remaining = [i for i in kept if kept.index(i) not in projected]
    channel = remaining.index(channel_axis) if channel_axis in remaining else None
    elements = 1
    for s in selection:
        elements *= (
            len(s)
            if isinstance(s, list)
            else (s.stop - s.start)
            if isinstance(s, slice)
            else 1
        )
    return Plan(tuple(selection), projected, channel, elements)


def reduce(data: np.ndarray, read: Plan) -> np.ndarray:
    """The read data as (channel, y, x)."""
    if read.project:
        data = data.max(axis=read.project)
    if read.channel is None:
        return data[None]
    return np.moveaxis(data, read.channel, 0)
