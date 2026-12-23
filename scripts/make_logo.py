"""Renders the Atenxion Bank logo assets as PNG files.

Geometry, not type: a black hexagon holding a white angular mark (a slanted bar
with two angular feet), plus a lockup with the ``Atenxion Bank`` wordmark.

Writes:
    assets/atenxion_logo.png     icon only (hexagon + mark), 512 px
    assets/atenxion_lockup.png   mark + wordmark, used in the chat sidebar

Replace either file with the official artwork and the UI picks it up - no code
change. Regenerate the placeholders with:
    .\\.venv\\Scripts\\python.exe scripts\\make_logo.py
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "assets")
ICON_PATH = os.path.join(OUT_DIR, "atenxion_logo.png")
LOCKUP_PATH = os.path.join(OUT_DIR, "atenxion_lockup.png")

SS = 4                     # supersampling factor
BASE = 512
BLACK = (17, 17, 17, 255)
WHITE = (255, 255, 255, 255)

FONT_CANDIDATES = (
    r"C:\Windows\Fonts\seguisb.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _hexagon(radius: float, center: tuple[float, float]) -> list[tuple[float, float]]:
    return [
        (
            center[0] + radius * math.cos(math.radians(-90 + index * 60)),
            center[1] + radius * math.sin(math.radians(-90 + index * 60)),
        )
        for index in range(6)
    ]


def _mark(size: int, scale: float = 1.0) -> list[list[tuple[float, float]]]:
    """The angular white mark: one slanted bar plus two feet."""
    unit = size * scale
    return [
        # slanted bar, bottom-left to top-right
        [(0.341, 0.729), (0.398, 0.729), (0.667, 0.271), (0.610, 0.271)],
        # left foot
        [(0.234, 0.729), (0.391, 0.729), (0.365, 0.612)],
        # right foot
        [(0.520, 0.729), (0.706, 0.729), (0.635, 0.571)],
    ], unit


def _draw_mark(draw: ImageDraw.ImageDraw, size: float, scale: float) -> None:
    shapes, _unit = _mark(size, scale)
    for shape in shapes:
        draw.polygon([(x * size, y * size) for x, y in shape], fill=WHITE)


def render_icon() -> None:
    size = BASE * SS
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.polygon(_hexagon(size * 0.485, (size / 2, size / 2)), fill=BLACK)
    _draw_mark(draw, size, 1.0)
    image.resize((BASE, BASE), Image.LANCZOS).save(ICON_PATH)
    print("wrote", ICON_PATH)


def render_lockup() -> None:
    width, height = 1320, 320
    size = height * SS
    mark_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mark_draw = ImageDraw.Draw(mark_layer)
    mark_draw.polygon(_hexagon(size * 0.485, (size / 2, size / 2)), fill=BLACK)
    _draw_mark(mark_draw, size, 1.0)

    canvas = Image.new("RGBA", (width * SS, height * SS), (0, 0, 0, 0))
    canvas.alpha_composite(mark_layer, (10 * SS, 10 * SS))

    draw = ImageDraw.Draw(canvas)
    font = _font(int(150 * SS))
    draw.text(
        (355 * SS, height * SS / 2),
        "Atenxion Bank",
        font=font,
        fill=BLACK,
        anchor="lm",
    )
    canvas.resize((width, height), Image.LANCZOS).save(LOCKUP_PATH)
    print("wrote", LOCKUP_PATH)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    render_icon()
    render_lockup()


if __name__ == "__main__":
    main()
