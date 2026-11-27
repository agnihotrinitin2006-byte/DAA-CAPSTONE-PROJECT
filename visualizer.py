"""
Zero-Dependency Visualization Engine (PNG, SVG, and ASCII Charts).

Generates crisp runtime charts and courier route maps using only Python's
standard library (zlib + struct for PNG encoding, XML for SVG), ensuring
full portability across any Python 3.x environment without pip installs.
"""

import math
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from src.models import DeliveryGraph, RoutePlan

Color = Tuple[int, int, int]

# Minimal 5x7 uppercase/symbol bitmap font for crisp PNG labels
_FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "01100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


class Canvas:
    """Simple RGB pixel buffer with pure-Python PNG export."""

    def __init__(self, width: int, height: int, bg: Color = (255, 255, 255)) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray(bg * (width * height))

    def set_pixel(self, x: int, y: int, color: Color) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.pixels[idx] = color[0]
            self.pixels[idx + 1] = color[1]
            self.pixels[idx + 2] = color[2]

    def fill_rect(self, x0: int, y0: int, w: int, h: int, color: Color) -> None:
        for y in range(max(0, y0), min(self.height, y0 + h)):
            row_start = y * self.width * 3
            for x in range(max(0, x0), min(self.width, x0 + w)):
                idx = row_start + x * 3
                self.pixels[idx] = color[0]
                self.pixels[idx + 1] = color[1]
                self.pixels[idx + 2] = color[2]

    def draw_rect_outline(self, x0: int, y0: int, w: int, h: int, color: Color, thickness: int = 1) -> None:
        self.fill_rect(x0, y0, w, thickness, color)
        self.fill_rect(x0, y0 + h - thickness, w, thickness, color)
        self.fill_rect(x0, y0, thickness, h, color)
        self.fill_rect(x0 + w - thickness, y0, thickness, h, color)

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, color: Color, thickness: int = 1) -> None:
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        r = max(0, thickness // 2)

        cx, cy = x0, y0
        while True:
            if thickness <= 1:
                self.set_pixel(cx, cy, color)
            else:
                self.fill_rect(cx - r, cy - r, thickness, thickness, color)
            if cx == x1 and cy == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                cx += sx
            if e2 < dx:
                err += dx
                cy += sy

    def draw_circle(self, cx: int, cy: int, radius: int, color: Color) -> None:
        r2 = radius * radius
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= r2:
                    self.set_pixel(cx + dx, cy + dy, color)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        color: Color = (30, 41, 59),
        scale: int = 2,
        align: str = "left",
    ) -> None:
        upper = text.upper()
        char_w = 6 * scale
        total_w = len(upper) * char_w
        start_x = x
        if align == "center":
            start_x = x - total_w // 2
        elif align == "right":
            start_x = x - total_w

        for i, ch in enumerate(upper):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            gx = start_x + i * char_w
            for row_idx, row in enumerate(glyph):
                for col_idx, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(
                            gx + col_idx * scale,
                            y + row_idx * scale,
                            scale,
                            scale,
                            color,
                        )

    def save_png(self, filepath: Path) -> None:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        raw_rows = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw_rows.append(0)  # Filter type 0 (None)
            start = y * stride
            raw_rows.extend(self.pixels[start : start + stride])

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack("!I", len(data))
                + tag
                + data
                + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack("!IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        compressed = zlib.compress(bytes(raw_rows), level=6)
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", compressed)
            + _chunk(b"IEND", b"")
        )
        filepath.write_bytes(png_bytes)


PALETTE: List[Color] = [
    (37, 99, 235),   # Blue
    (220, 38, 38),   # Red
    (5, 150, 105),   # Emerald
    (217, 119, 6),   # Amber
    (124, 58, 237),  # Violet
]


def _rgb_css(c: Color) -> str:
    return f"rgb({c[0]},{c[1]},{c[2]})"


def render_line_chart(
    title: str,
    x_label: str,
    y_label: str,
    x_values: Sequence[int | float],
    series: Dict[str, Sequence[float]],
    png_path: Path,
    svg_path: Path,
    width: int = 960,
    height: int = 560,
) -> None:
    """Render a multi-series line chart to both PNG and SVG."""
    margin_l, margin_r, margin_t, margin_b = 110, 45, 75, 115
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    all_y = [v for vals in series.values() for v in vals]
    max_y = max(all_y) if all_y else 1.0
    if max_y <= 0:
        max_y = 1.0
    max_y *= 1.12  # Headroom

    x_min = min(x_values) if x_values else 0
    x_max = max(x_values) if x_values else 1
    if x_max == x_min:
        x_max = x_min + 1

    def map_x(xv: float) -> int:
        return margin_l + int(((xv - x_min) / (x_max - x_min)) * plot_w)

    def map_y(yv: float) -> int:
        return margin_t + plot_h - int((yv / max_y) * plot_h)

    # --- PNG Rendering ---
    canvas = Canvas(width, height, bg=(252, 253, 255))
    canvas.draw_rect_outline(margin_l, margin_t, plot_w, plot_h, (203, 213, 225), thickness=1)
    canvas.draw_text(width // 2, 22, title, color=(15, 23, 42), scale=2, align="center")

    # Grid & Y ticks
    for step in range(6):
        val = (max_y / 5.0) * step
        py = map_y(val)
        canvas.draw_line(margin_l, py, margin_l + plot_w, py, (226, 232, 240), thickness=1)
        canvas.draw_text(margin_l - 12, py - 6, f"{val:.2f}", color=(71, 85, 105), scale=1, align="right")

    # X ticks
    for xv in x_values:
        px = map_x(xv)
        canvas.draw_line(px, margin_t, px, margin_t + plot_h, (241, 245, 249), thickness=1)
        canvas.draw_text(px, margin_t + plot_h + 12, str(xv), color=(71, 85, 105), scale=2, align="center")

    # Axes
    canvas.draw_line(margin_l, margin_t, margin_l, margin_t + plot_h, (51, 65, 85), thickness=2)
    canvas.draw_line(margin_l, margin_t + plot_h, margin_l + plot_w, margin_t + plot_h, (51, 65, 85), thickness=2)

    canvas.draw_text(width // 2, margin_t + plot_h + 40, x_label, color=(30, 41, 59), scale=2, align="center")
    canvas.draw_text(20, margin_t - 24, y_label, color=(30, 41, 59), scale=1, align="left")

    # Plot series & legend
    svg_elements: List[str] = []
    legend_x = margin_l
    legend_y = height - 35

    for idx, (label, y_vals) in enumerate(series.items()):
        color = PALETTE[idx % len(PALETTE)]
        pts = [(map_x(xv), map_y(yv)) for xv, yv in zip(x_values, y_vals)]
        for i in range(len(pts) - 1):
            canvas.draw_line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color, thickness=3)
        for px, py in pts:
            canvas.draw_circle(px, py, 5, color)

        # PNG Legend item
        canvas.fill_rect(legend_x, legend_y, 20, 12, color)
        canvas.draw_text(legend_x + 28, legend_y - 1, label, color=(30, 41, 59), scale=2, align="left")
        legend_x += 28 + len(label) * 12 + 30

        # SVG polyline + markers
        pts_str = " ".join(f"{px},{py}" for px, py in pts)
        svg_elements.append(
            f'<polyline fill="none" stroke="{_rgb_css(color)}" stroke-width="3" points="{pts_str}"/>'
        )
        for px, py in pts:
            svg_elements.append(
                f'<circle cx="{px}" cy="{py}" r="5" fill="{_rgb_css(color)}"/>'
            )

    canvas.save_png(png_path)

    # --- SVG Rendering ---
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfdff"/>',
        f'<text x="{width // 2}" y="36" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for step in range(6):
        val = (max_y / 5.0) * step
        py = map_y(val)
        svg_lines.append(f'<line x1="{margin_l}" y1="{py}" x2="{margin_l + plot_w}" y2="{py}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_lines.append(f'<text x="{margin_l - 10}" y="{py + 4}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">{val:.2f}</text>')
    for xv in x_values:
        px = map_x(xv)
        svg_lines.append(f'<line x1="{px}" y1="{margin_t}" x2="{px}" y2="{margin_t + plot_h}" stroke="#f1f5f9" stroke-width="1"/>')
        svg_lines.append(f'<text x="{px}" y="{margin_t + plot_h + 22}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#475569">{xv}</text>')
    svg_lines.append(f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#334155" stroke-width="2"/>')
    svg_lines.append(f'<text x="{width // 2}" y="{margin_t + plot_h + 52}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e293b">{x_label}</text>')
    svg_lines.append(f'<text x="24" y="{margin_t - 16}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#1e293b">{y_label}</text>')
    svg_lines.extend(svg_elements)

    lx = margin_l
    for idx, label in enumerate(series.keys()):
        color = PALETTE[idx % len(PALETTE)]
        svg_lines.append(f'<rect x="{lx}" y="{legend_y}" width="18" height="12" fill="{_rgb_css(color)}"/>')
        svg_lines.append(f'<text x="{lx + 24}" y="{legend_y + 11}" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#1e293b">{label}</text>')
        lx += 24 + len(label) * 9 + 28

    svg_lines.append("</svg>")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(svg_lines), encoding="utf-8")


def render_bar_chart(
    title: str,
    y_label: str,
    categories: Sequence[str],
    values: Sequence[float],
    png_path: Path,
    svg_path: Path,
    width: int = 920,
    height: int = 520,
) -> None:
    """Render a vertical bar chart to both PNG and SVG."""
    margin_l, margin_r, margin_t, margin_b = 100, 40, 75, 95
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    max_v = max(values) if values else 1.0
    if max_v <= 0:
        max_v = 1.0
    max_v *= 1.18

    canvas = Canvas(width, height, bg=(252, 253, 255))
    canvas.draw_text(width // 2, 22, title, color=(15, 23, 42), scale=2, align="center")
    canvas.draw_text(20, margin_t - 24, y_label, color=(30, 41, 59), scale=1, align="left")

    for step in range(6):
        val = (max_v / 5.0) * step
        py = margin_t + plot_h - int((val / max_v) * plot_h)
        canvas.draw_line(margin_l, py, margin_l + plot_w, py, (226, 232, 240), thickness=1)
        canvas.draw_text(margin_l - 10, py - 5, f"{val:.3f}", color=(71, 85, 105), scale=1, align="right")

    canvas.draw_line(margin_l, margin_t, margin_l, margin_t + plot_h, (51, 65, 85), thickness=2)
    canvas.draw_line(margin_l, margin_t + plot_h, margin_l + plot_w, margin_t + plot_h, (51, 65, 85), thickness=2)

    n = max(1, len(categories))
    slot_w = plot_w // n
    bar_w = max(24, int(slot_w * 0.55))

    svg_bars: List[str] = []
    for idx, (cat, val) in enumerate(zip(categories, values)):
        color = PALETTE[idx % len(PALETTE)]
        bx = margin_l + idx * slot_w + (slot_w - bar_w) // 2
        bh = int((val / max_v) * plot_h)
        by = margin_t + plot_h - bh
        canvas.fill_rect(bx, by, bar_w, bh, color)
        canvas.draw_text(bx + bar_w // 2, by - 16, f"{val:.3f}", color=(15, 23, 42), scale=1, align="center")
        canvas.draw_text(bx + bar_w // 2, margin_t + plot_h + 16, cat, color=(30, 41, 59), scale=2, align="center")

        svg_bars.append(f'<rect x="{bx}" y="{by}" width="{bar_w}" height="{bh}" rx="4" fill="{_rgb_css(color)}"/>')
        svg_bars.append(f'<text x="{bx + bar_w // 2}" y="{by - 8}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="bold" fill="#0f172a">{val:.3f} ms</text>')
        svg_bars.append(f'<text x="{bx + bar_w // 2}" y="{margin_t + plot_h + 24}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#1e293b">{cat}</text>')

    canvas.save_png(png_path)

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfdff"/>',
        f'<text x="{width // 2}" y="36" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="20" font-weight="bold" fill="#0f172a">{title}</text>',
    ]
    for step in range(6):
        val = (max_v / 5.0) * step
        py = margin_t + plot_h - int((val / max_v) * plot_h)
        svg_lines.append(f'<line x1="{margin_l}" y1="{py}" x2="{margin_l + plot_w}" y2="{py}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_lines.append(f'<text x="{margin_l - 10}" y="{py + 4}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">{val:.3f}</text>')
    svg_lines.append(f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" y2="{margin_t + plot_h}" stroke="#334155" stroke-width="2"/>')
    svg_lines.append(f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" y2="{margin_t + plot_h}" stroke="#334155" stroke-width="2"/>')
    svg_lines.append(f'<text x="24" y="{margin_t - 16}" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#1e293b">{y_label}</text>')
    svg_lines.extend(svg_bars)
    svg_lines.append("</svg>")
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(svg_lines), encoding="utf-8")


def render_route_map(
    title: str,
    graph: DeliveryGraph,
    route: RoutePlan,
    png_path: Path,
    svg_path: Path,
    width: int = 860,
    height: int = 620,
) -> None:
    """Render the customer road network and highlighted TSP delivery tour to PNG & SVG."""
    nodes = list(graph.adjacency.keys())
    if not nodes:
        return

    # Fall back to circular layout if any node lacks coordinates
    coords: Dict[str, Tuple[float, float]] = {}
    for idx, node in enumerate(nodes):
        if node in graph.coordinates:
            coords[node] = graph.coordinates[node]
        else:
            angle = (2 * math.pi * idx) / len(nodes)
            coords[node] = (50.0 + 38.0 * math.cos(angle), 50.0 + 38.0 * math.sin(angle))

    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    pad_x, pad_y_top, pad_y_bot = 85, 85, 85
    draw_w = width - 2 * pad_x
    draw_h = height - pad_y_top - pad_y_bot

    def map_pt(node: str) -> Tuple[int, int]:
        nx, ny = coords[node]
        px = pad_x + int(((nx - min_x) / span_x) * draw_w)
        py = pad_y_top + draw_h - int(((ny - min_y) / span_y) * draw_h)
        return px, py

    # Collect edges used in the expanded shortest-path tour
    tour_edges = set()
    for i in range(len(route.expanded_path) - 1):
        u, v = route.expanded_path[i], route.expanded_path[i + 1]
        tour_edges.add(tuple(sorted((u, v))))

    canvas = Canvas(width, height, bg=(252, 253, 255))
    canvas.draw_text(width // 2, 20, title, color=(15, 23, 42), scale=2, align="center")
    tour_str = " -> ".join(route.stop_sequence)
    if len(tour_str) <= 64:
        canvas.draw_text(width // 2, height - 35, f"ROUTE: {tour_str} ({route.total_distance:.1f} KM)", color=(37, 99, 235), scale=1, align="center")

    svg_bg_edges: List[str] = []
    svg_tour_edges: List[str] = []
    svg_nodes: List[str] = []

    drawn_edges = set()
    for u, neighbors in graph.adjacency.items():
        for v, w in neighbors:
            ek = tuple(sorted((u, v)))
            if ek in drawn_edges:
                continue
            drawn_edges.add(ek)
            x1, y1 = map_pt(u)
            x2, y2 = map_pt(v)
            is_tour = ek in tour_edges
            if is_tour:
                canvas.draw_line(x1, y1, x2, y2, (37, 99, 235), thickness=4)
                svg_tour_edges.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#2563eb" stroke-width="4"/>')
            else:
                canvas.draw_line(x1, y1, x2, y2, (203, 213, 225), thickness=2)
                svg_bg_edges.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#cbd5e1" stroke-width="2" stroke-dasharray="5,4"/>')
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            canvas.draw_text(mx, my - 8, f"{w:.1f}", color=(71, 85, 105), scale=1, align="center")
            svg_bg_edges.append(f'<text x="{mx}" y="{my - 6}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#475569">{w:.1f}</text>')

    selected_stops = set(route.stops_to_visit)
    for node in nodes:
        px, py = map_pt(node)
        if node == graph.depot:
            col = (220, 38, 38)
            radius = 12
            fill_hex = "#dc2626"
        elif node in selected_stops:
            col = (5, 150, 105)
            radius = 10
            fill_hex = "#059669"
        else:
            col = (148, 163, 184)
            radius = 8
            fill_hex = "#94a3b8"

        canvas.draw_circle(px, py, radius, col)
        canvas.draw_text(px, py - radius - 14, node, color=(15, 23, 42), scale=2, align="center")
        svg_nodes.append(f'<circle cx="{px}" cy="{py}" r="{radius}" fill="{fill_hex}" stroke="#ffffff" stroke-width="2"/>')
        svg_nodes.append(f'<text x="{px}" y="{py - radius - 6}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#0f172a">{node}</text>')

    canvas.save_png(png_path)

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfdff"/>',
        f'<text x="{width // 2}" y="34" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="19" font-weight="bold" fill="#0f172a">{title}</text>',
        *svg_bg_edges,
        *svg_tour_edges,
        *svg_nodes,
        f'<text x="{width // 2}" y="{height - 25}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="bold" fill="#2563eb">Tour: {tour_str} | Total Distance: {route.total_distance:.2f} km</text>',
        "</svg>",
    ]
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text("\n".join(svg_lines), encoding="utf-8")


def ascii_bar_chart(title: str, items: Sequence[Tuple[str, float]], unit: str = "ms", width: int = 36) -> str:
    """Create a clean terminal ASCII bar chart for console logs and trace files."""
    if not items:
        return ""
    max_val = max(v for _, v in items) or 1.0
    label_w = max(len(lbl) for lbl, _ in items)
    lines = [f"\n{title}", "-" * (label_w + width + 22)]
    for label, val in items:
        bar_len = int((val / max_val) * width) if max_val > 0 else 0
        bar = "#" * max(1 if val > 0 else 0, bar_len)
        lines.append(f"{label:<{label_w}} | {bar:<{width}} {val:.4f} {unit}")
    return "\n".join(lines)
