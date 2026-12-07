"""Image overlays for legends, labels, and text panels.

Drawing functions modify BGR NumPy images in place. OpenCV draws blended
panel backgrounds, and Pillow draws antialiased text. Fixed panel heights
can be used to keep the layout stable across video frames.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COL_PANEL = (18, 16, 14)             # near-black
PANEL_ALPHA = 0.68
MARGIN = 28                          # outer margin for all overlays

_FONT_DIR = "/usr/share/fonts/truetype/dejavu"
_FONT_SPECS = {"F_LEGEND": ("DejaVuSans-Bold", 30),
               "F_HEADER": ("DejaVuSans-Bold", 22),
               "F_BODY": ("DejaVuSans", 26),
               "F_CHIP": ("DejaVuSans", 24)}
_fonts: dict = {}


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    """DejaVu font, loaded lazily; falls back to matplotlib's bundled
    DejaVu when the system font dir is missing (e.g. macOS)."""
    key = (name, size)
    if key not in _fonts:
        try:
            _fonts[key] = ImageFont.truetype(f"{_FONT_DIR}/{name}.ttf", size)
        except OSError:
            from matplotlib import font_manager
            prop = font_manager.FontProperties(
                family="DejaVu Sans",
                weight="bold" if "Bold" in name else "normal")
            _fonts[key] = ImageFont.truetype(font_manager.findfont(prop), size)
    return _fonts[key]


def __getattr__(name):          # PEP 562: keep F_BODY etc. importable
    if name in _FONT_SPECS:
        return _font(*_FONT_SPECS[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def blend_rrect(img, x1, y1, x2, y2, radius=16, color=COL_PANEL,
                alpha=PANEL_ALPHA) -> None:
    """Translucent rounded rectangle blended onto img in place."""
    roi = img[y1:y2, x1:x2]
    over = roi.copy()
    w, h = x2 - x1, y2 - y1
    r = min(radius, w // 2, h // 2)
    cv2.rectangle(over, (r, 0), (w - r, h), color, -1)
    cv2.rectangle(over, (0, r), (w, h - r), color, -1)
    for cx, cy in [(r, r), (w - r, r), (r, h - r), (w - r, h - r)]:
        cv2.circle(over, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)


def wrap_text(text, font=None, width_px=1600) -> list[str]:
    """Greedy word-wrap to a pixel width; returns lines (None = body font)."""
    font = font or _font(*_FONT_SPECS["F_BODY"])
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(), ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if font.getlength(cand) > width_px and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
    return lines


def _pil_round_trip(img, draw_fn):
    """Run PIL text drawing on a BGR ndarray in place."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw_fn(ImageDraw.Draw(pil))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_legend(img, entries, origin=None) -> None:
    """Top-left legend. `entries` = [(label, colorBGR, style)] with style
    'band' (thick plain line sample) or 'path' (haloed line + dot sample)."""
    m = MARGIN
    x0 = m if origin is None else origin[0]
    y0 = m if origin is None else origin[1]
    f = _font(*_FONT_SPECS["F_LEGEND"])
    row_h, sample_w, pad = 46, 64, 20
    label_w = max(f.getlength(lbl) for lbl, _, _ in entries)
    lw = int(pad + sample_w + 16 + label_w + pad)
    lh = pad + len(entries) * row_h + pad - 8
    blend_rrect(img, x0, y0, x0 + lw, y0 + lh)
    for i, (_, col, style) in enumerate(entries):
        cy = y0 + pad + i * row_h + row_h // 2 - 4
        xs = x0 + pad
        if style == "band":
            cv2.line(img, (xs, cy), (xs + sample_w, cy), col, 11, cv2.LINE_AA)
        else:
            cv2.line(img, (xs, cy), (xs + sample_w, cy), (0, 0, 0), 9, cv2.LINE_AA)
            cv2.line(img, (xs, cy), (xs + sample_w, cy), col, 5, cv2.LINE_AA)
            cv2.circle(img, (xs + sample_w // 2, cy), 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (xs + sample_w // 2, cy), 6, col, -1, cv2.LINE_AA)

    def _text(dr):
        for i, (label, col, _) in enumerate(entries):
            cy = y0 + pad + i * row_h + row_h // 2 - 4
            dr.text((x0 + pad + sample_w + 16, cy), label, font=f,
                    fill=(col[2], col[1], col[0]), anchor="lm")
    _pil_round_trip(img, _text)


def draw_chip(img, text) -> None:
    """Small translucent info chip, top-right (e.g. city / timestamp)."""
    m = MARGIN
    W = img.shape[1]
    f = _font(*_FONT_SPECS["F_CHIP"])
    cw = int(f.getlength(text)) + 2 * 22
    blend_rrect(img, W - m - cw, m, W - m, m + 48, radius=14)
    _pil_round_trip(img, lambda dr: dr.text(
        (W - m - cw / 2, m + 24), text, font=f,
        fill=(225, 225, 225), anchor="mm"))


def draw_text_panel(img, lines, n_lines=None, header=None,
                    header_color=(30, 140, 255)) -> None:
    """Bottom translucent panel with wrapped text (see `wrap_text`).

    `n_lines` fixes the panel height (lines beyond it are elided with an
    ellipsis) — pass the same value for every frame of a clip. `header`
    adds a small bold title line (colorBGR via `header_color`).
    """
    if not lines:
        return
    m = MARGIN
    H, W = img.shape[:2]
    if n_lines is None:
        n_lines = len(lines)
    ph = 30 + (34 if header else 0) + n_lines * 37 + 8
    blend_rrect(img, m, H - m - ph, W - m, H - m, radius=18)

    def _text(dr):
        ty = H - m - ph + 24
        if header:
            dr.text((m + 26, ty), header, font=_font(*_FONT_SPECS["F_HEADER"]),
                    fill=(header_color[2], header_color[1], header_color[0]))
            ty += 40
        shown = list(lines[:n_lines])
        if len(lines) > n_lines:
            shown[-1] += " …"
        for ln in shown:
            dr.text((m + 26, ty), ln, font=_font(*_FONT_SPECS["F_BODY"]),
                    fill=(240, 240, 240))
            ty += 37
    _pil_round_trip(img, _text)
