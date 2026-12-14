"""Mikro datasets as pictures: rendered for the agent to look at, or exported to files.

Reads go through a ``requestZarrAccess`` grant, which ``mikro_read`` allows. The
coarsest pyramid level that still fills ``max_size`` is read, never more than a cap.
"""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import tifffile
import zarr
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image
from mcp.types import ToolAnnotations
from mikro.api.schema import ArrayDataset, ArrayDatasetDataArrays
from mikro.io.download import aopen_zarr_store

from arkitekt_mcp import render
from arkitekt_mcp.clients import MikroRead
from arkitekt_mcp.connection import Connection
from arkitekt_mcp.routes import Route

logger = logging.getLogger(__name__)

DISPLAY_COLORS = """
query DisplayColors($id: ID!) {
  arrayDataset(id: $id) { fullLens { displayColors } }
}
"""

RENDER_CAP = 64_000_000
"""Most elements a render reads."""
EXPORT_CAP = 512_000_000
"""Most elements an export reads."""


class Read:
    """One planned read of a dataset, and what it found."""

    def __init__(
        self,
        dataset: ArrayDataset,
        level: ArrayDatasetDataArrays,
        plan: render.Plan,
        names: list[str],
        types: list[str],
    ) -> None:
        self.dataset = dataset
        self.level = level
        self.plan = plan
        self.names = names
        self.types = types

    def drawn_channels(self) -> list[int] | None:
        """The channel indices behind the planes; ``None`` when no channel axis is drawn."""
        if "CHANNEL" not in self.types:
            return None
        chosen = self.plan.selection[self.types.index("CHANNEL")]
        return chosen if isinstance(chosen, list) else None

    def describe(self) -> dict[str, Any]:
        return {
            "dataset": {"id": str(self.dataset.id), "name": self.dataset.name},
            "axes": dict(zip(self.names, self.types, strict=True)),
            "shape": list(self.dataset.shape),
            "levels": {a.level: list(a.shape) for a in self.dataset.data_arrays},
            "level": self.level.level,
            "selection": {
                name: ([s.start, s.stop] if isinstance(s, slice) else s)
                for name, s in zip(self.names, self.plan.selection, strict=True)
            },
        }


async def plan_read(
    mikro: MikroRead,
    dataset_id: str,
    *,
    level: int | None,
    max_size: int,
    cap: int,
    index: dict[str, int] | None,
    project: list[str] | None,
    channels: list[int] | None,
    crop: dict[str, list[int]] | None,
) -> Read:
    dataset = await mikro.aget_array_dataset(dataset_id)
    names = list(dataset.axis_names)
    axes = (
        {a.name: a.type.value for a in dataset.intrinsic_system.axes}
        if dataset.intrinsic_system
        else {}
    )
    types = [axes.get(name, _guess_type(name)) for name in names]
    levels = sorted(dataset.data_arrays, key=lambda a: a.level)
    if not levels:
        raise ValueError(f"Dataset {dataset_id} has no data arrays.")

    def planned_for(shape: tuple[int, ...]) -> render.Plan:
        return render.plan(
            names,
            types,
            dataset.shape,
            shape,
            index=index,
            project=project or (),
            channels=channels,
            crop=crop,
        )

    if level is not None:
        chosen = next((a for a in levels if a.level == level), None)
        if chosen is None:
            raise ValueError(
                f"No level {level}; the dataset has {[a.level for a in levels]}."
            )
    else:
        # The coarsest level whose drawn region still fills max_size.
        chosen = levels[0]
        for candidate in levels:
            planned = planned_for(candidate.shape)
            yx = [
                s
                for s, t in zip(planned.selection, types, strict=True)
                if t == "SPACE" and isinstance(s, slice)
            ][-2:]
            if max(s.stop - s.start for s in yx) >= max_size:
                chosen = candidate
    planned = planned_for(chosen.shape)
    if planned.elements > cap:
        raise ValueError(
            f"That read is {planned.elements:,} elements (cap {cap:,}). Crop, pick fewer channels, "
            "index instead of projecting, or choose a coarser level."
        )
    return Read(dataset, chosen, planned, names, types)


def _guess_type(name: str) -> str:
    return {"c": "CHANNEL", "t": "TIME", "x": "SPACE", "y": "SPACE", "z": "SPACE"}.get(
        name.lower(), "INDEX"
    )


async def fetch(mikro: MikroRead, read: Read) -> np.ndarray:
    store = await aopen_zarr_store(mikro, str(read.level.store.id))

    def load() -> np.ndarray:
        array = zarr.open_array(store=store, mode="r")
        return np.asarray(array.oindex[cast(Any, read.plan.selection)])

    return await asyncio.to_thread(load)


async def display_colors(mikro: MikroRead, dataset_id: str) -> list[list[int] | None]:
    """The dataset's display colour per channel (RGBA); empty if the server has none."""
    try:
        result = await mikro.rath.aquery(DISPLAY_COLORS, {"id": dataset_id})
        lens = result.data["arrayDataset"]["fullLens"]
    except Exception as error:  # noqa: BLE001 - an older server: the palette it is
        logger.warning("No display colours for %s: %s", dataset_id, error)
        return []
    return list(lens["displayColors"]) if lens else []


async def _picture(
    mikro: MikroRead,
    read: Read,
    planes: np.ndarray,
    mode: str,
    colors: list[str] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    windows = [render.limits(p) for p in planes]
    if mode == "grid" and len(planes) > 1:
        return render.grid(list(planes), windows), {"windows": windows, "mode": "grid"}
    if colors is not None:
        if len(colors) != len(planes):
            raise ValueError(f"{len(planes)} channels but {len(colors)} colors.")
        used, sources = list(colors), ["given"] * len(colors)
    else:
        display = await display_colors(mikro, str(read.dataset.id))
        used, sources = render.channel_colors(
            len(planes), read.drawn_channels(), display
        )
    return render.composite(list(planes), windows, used), {
        "windows": windows,
        "colors": used,
        "color_sources": sources,
        "mode": "composite",
    }


class ImagesRoute(Route):
    name = "images"
    clients = (MikroRead,)

    def __init__(self, export_dir: Path) -> None:
        self.export_dir = export_dir

    def register(self, server: MCPServer, connection: Connection) -> None:
        @server.tool(
            description=(
                "Render a mikro ArrayDataset as a PNG to look at. The last two SPACE axes are drawn; "
                "other SPACE axes (z) default to their middle, others (t) to 0. index={axis: i} picks a "
                "plane, project=[axis] max-projects, crop={axis: [start, stop]} cuts y/x; all in level-0 "
                "pixels. channels picks channels; mode 'composite' colours them, 'grid' shows each in grey. "
                "The coarsest pyramid level that fills max_size is read. Each channel takes the "
                "dataset's display colour (its default display), else a palette; colors overrides."
            ),
            annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
            structured_output=False,
        )
        async def render_dataset(
            dataset: str,
            index: dict[str, int] | None = None,
            project: list[str] | None = None,
            channels: list[int] | None = None,
            crop: dict[str, list[int]] | None = None,
            mode: Literal["composite", "grid"] = "composite",
            colors: list[str] | None = None,
            level: int | None = None,
            max_size: int = 1024,
        ) -> list[Any]:
            mikro = await connection.aclient(MikroRead)
            read = await plan_read(
                mikro,
                dataset,
                level=level,
                max_size=max_size,
                cap=RENDER_CAP,
                index=index,
                project=project,
                channels=channels,
                crop=crop,
            )
            planes = render.reduce(await fetch(mikro, read), read.plan)
            picture, how = await _picture(mikro, read, planes, mode, colors)
            shown = render.fit(picture, max_size)
            info = (
                read.describe()
                | how
                | {
                    "dtype": str(planes.dtype),
                    "read_shape": list(planes.shape),
                    "png_shape": list(shown.shape[:2]),
                }
            )
            return [
                json.dumps(info, default=str),
                Image(data=render.png(shown), format="png"),
            ]

        @server.tool(
            description=(
                "Export a mikro ArrayDataset region to a file and return its path. Same selection as "
                "render_dataset, at level 0 unless a level is given. 'tiff' keeps the raw values as "
                "(channel, y, x); 'png' writes the rendered picture at full read size; 'npy' the raw array."
            ),
            annotations=ToolAnnotations(
                read_only_hint=False, destructive_hint=False, open_world_hint=True
            ),
            structured_output=False,
        )
        async def export_dataset(
            dataset: str,
            format: Literal["tiff", "png", "npy"] = "tiff",
            index: dict[str, int] | None = None,
            project: list[str] | None = None,
            channels: list[int] | None = None,
            crop: dict[str, list[int]] | None = None,
            mode: Literal["composite", "grid"] = "composite",
            colors: list[str] | None = None,
            level: int = 0,
            name: str | None = None,
        ) -> str:
            mikro = await connection.aclient(MikroRead)
            read = await plan_read(
                mikro,
                dataset,
                level=level,
                max_size=0,
                cap=EXPORT_CAP,
                index=index,
                project=project,
                channels=channels,
                crop=crop,
            )
            planes = render.reduce(await fetch(mikro, read), read.plan)
            stem = re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                name or f"{read.dataset.name}-{read.dataset.id}-L{read.level.level}",
            )
            self.export_dir.mkdir(parents=True, exist_ok=True)
            path = self.export_dir / f"{stem}.{'tif' if format == 'tiff' else format}"
            info = read.describe() | {
                "dtype": str(planes.dtype),
                "shape": list(planes.shape),
            }
            if format == "tiff":
                tifffile.imwrite(
                    path,
                    planes,
                    metadata={"axes": "CYX"},
                    description=json.dumps(info, default=str),
                )
            elif format == "npy":
                np.save(path, planes)
            else:
                picture, how = await _picture(mikro, read, planes, mode, colors)
                path.write_bytes(render.png(picture))
                info |= how
            return json.dumps({"path": str(path.resolve())} | info, default=str)
