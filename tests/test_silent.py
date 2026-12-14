"""What would go wrong without a word: a write let through, the wrong pixels read."""

import numpy as np

from arkitekt_mcp import render
from arkitekt_mcp.routes.graphql import read_only_problem


def test_only_single_queries_are_sent() -> None:
    assert read_only_problem("query { a }") is None
    assert read_only_problem("mutation { deleteAll }") is not None
    assert read_only_problem("subscription { s }") is not None
    assert read_only_problem("query A { a } mutation B { b }") is not None


def test_plan_scales_level0_pixels_and_reduces_to_cyx() -> None:
    # (c, t, z, y, x) at level 0, read from a level that halves z, y and x.
    read = render.plan(
        ["c", "t", "z", "y", "x"],
        ["CHANNEL", "TIME", "SPACE", "SPACE", "SPACE"],
        (3, 5, 40, 1000, 2000),
        (3, 5, 20, 500, 1000),
        index={"t": 4},
        channels=[2, 0],
        crop={"x": [200, 600]},
    )
    assert read.selection == ([2, 0], 4, 10, slice(0, 500), slice(100, 300))
    data = np.zeros((2, 500, 200))
    assert render.reduce(data, read).shape == (2, 500, 200)
    # Planes are channels 2 and 0: each takes its own channel's colour, untinted ones the palette.
    display = [[0, 255, 0, 255], None, [255, 0, 0, 255]]
    colors, sources = render.channel_colors(2, [2, 0], display)
    assert colors == ["#ff0000", "#00ff00"]
    assert sources == ["display", "display"]
    assert render.channel_colors(1, [1], display)[1] == ["palette"]

    projected = render.plan(
        ["z", "y", "x", "c"],
        ["SPACE", "SPACE", "SPACE", "CHANNEL"],
        (8, 4, 4, 2),
        (8, 4, 4, 2),
        project=["z"],
    )
    data = np.arange(8 * 4 * 4 * 2).reshape(8, 4, 4, 2)
    out = render.reduce(data, projected)
    assert out.shape == (2, 4, 4)
    assert (out == data.max(axis=0).transpose(2, 0, 1)).all()
