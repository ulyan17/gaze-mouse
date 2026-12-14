"""Построение технических схем: Graphviz-исходники docs/assets/diagrams/src/*.dot → SVG и PNG,
геометрическая схема модели взгляда (С5) и баннер README строятся кодом ниже.

    python tools/render_diagrams.py

Нужен Graphviz (команда ``dot``). Исходники схем — редактируемые текстовые файлы .dot.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "assets" / "diagrams" / "src"
OUT = ROOT / "docs" / "assets" / "diagrams"


def render_dot() -> list[Path]:
    if shutil.which("dot") is None:
        print("Graphviz (dot) не найден — схемы .dot не построены")
        return []
    style = (SRC / "_style.inc").read_text(encoding="utf-8")
    out = []
    for f in sorted(SRC.glob("*.dot")):
        text = f.read_text(encoding="utf-8").replace("//INCLUDE_STYLE", style)
        for fmt in ("svg", "png"):
            args = ["dot", f"-T{fmt}"] + (["-Gdpi=130"] if fmt == "png" else [])
            res = subprocess.run(args, input=text.encode("utf-8"), capture_output=True, check=True)
            (OUT / f"{f.stem}.{fmt}").write_bytes(res.stdout)
        out.append(OUT / f"{f.stem}.svg")
    return out


def gaze_geometry() -> Path:
    """С5. Геометрическая модель: глаз, оптическая и зрительная оси, камера, экран (как в simulation.py)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(-60, 700)
    ax.set_ylim(-170, 250)
    ax.set_aspect("equal")
    ax.axis("off")
    navy, blue, teal, orange, burg, gray = "#1B2A49", "#2166AC", "#1B9E9A", "#E08214", "#8C1C3A", "#4D4D4D"
    # экран и камера
    ax.add_patch(Rectangle((640, -150), 10, 330, color="#DDE7F5", ec=navy))
    ax.text(668, 15, "экран\n(плоскость Z = 0)", fontsize=9, color=navy, va="center")
    ax.add_patch(Rectangle((636, 185), 18, 16, color=gray))
    ax.text(668, 193, "камера", fontsize=9, color=gray, va="center")
    # глаз
    E = (60, 40)
    ax.add_patch(Circle(E, 36, fill=False, ec=navy, lw=1.6))
    ax.plot(*E, "o", color=navy, ms=3)
    ax.text(E[0] - 8, E[1] - 52, "центр вращения\nглаза E (R ≈ 12 мм)", fontsize=8.5, ha="center", color=navy)
    gaze_pt = (640, 110)
    d = (gaze_pt[0] - E[0], gaze_pt[1] - E[1])
    n = math.hypot(*d)
    kappa = math.radians(5.0)
    # оптическая ось повёрнута на угол каппа относительно зрительной
    ox, oy = d[0] / n, d[1] / n
    rx = ox * math.cos(-kappa) - oy * math.sin(-kappa)
    ry = ox * math.sin(-kappa) + oy * math.cos(-kappa)
    I = (E[0] + rx * 31, E[1] + ry * 31)
    ax.plot([I[0] - ry * 15, I[0] + ry * 15], [I[1] + rx * 15, I[1] - rx * 15], color=teal, lw=4, solid_capstyle="round")
    ax.annotate("радужка (центр pI на 10.5 мм\nот центра вращения)", xy=I, xytext=(E[0] + 10, E[1] + 70), fontsize=8.5,
                color=teal, ha="center", arrowprops=dict(arrowstyle="-", color=teal, lw=0.8))
    ax.annotate("", xy=gaze_pt, xytext=E, arrowprops=dict(arrowstyle="-|>", color=blue, lw=1.6))
    ax.text(380, 92, "зрительная ось → точка взгляда G", fontsize=9, color=blue, rotation=6)
    end = (E[0] + rx * 600, E[1] + ry * 600)
    ax.annotate("", xy=end, xytext=E, arrowprops=dict(arrowstyle="-|>", color=orange, lw=1.2, ls="--"))
    ax.text(380, 30, "оптическая ось (через центр радужки)", fontsize=9, color=orange, rotation=0)
    ax.add_patch(Arc(E, 150, 150, theta1=math.degrees(math.atan2(ry, rx)), theta2=math.degrees(math.atan2(oy, ox)),
                     color=burg, lw=1.2))
    ax.text(E[0] + 88, E[1] - 34, "угол каппа κ ≈ 5°\n(индивидуален)", fontsize=8.5, color=burg)
    ax.plot(*gaze_pt, "o", color=blue, ms=6)
    # проекция в камеру
    cam = (645, 193)
    ax.add_patch(FancyArrowPatch(I, cam, arrowstyle="-|>", mutation_scale=10, color=gray, lw=0.9, ls=":"))
    ax.text(300, 152, "центральная проекция ориентиров в кадр камеры (u, v)", fontsize=8.5, color=gray, rotation=13)
    # голова
    ax.add_patch(Arc((35, 40), 200, 260, theta1=95, theta2=265, color=gray, lw=1.0, ls="--"))
    ax.text(-55, 190, "голова: поворот (yaw, pitch, roll)\nи смещение (x, y, z) меняют положение E\nи проекцию ориентиров", fontsize=8.5, color=gray)
    ax.text(330, -120, "Программа не восстанавливает оси явно: отображение «признаки глаза и позы → точка экрана»\n"
                       "обучается при калибровке и неявно учитывает κ и геометрию «камера — экран».",
            fontsize=9, color=navy, ha="center",
            bbox=dict(boxstyle="round,pad=0.4", fc="#EEF3FA", ec=navy, lw=0.8))
    ax.set_title("Рис. С5. Геометрическая модель направления взгляда (как в симуляторе gazemouse/simulation.py)",
                 fontsize=11, fontweight="bold")
    p = OUT / "05_gaze_geometry.svg"
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(OUT / "05_gaze_geometry.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


BANNER = """<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="300" viewBox="0 0 1280 300" role="img"
     aria-label="Gaze Mouse — управление компьютером движениями глаз и морганием">
  <title>Gaze Mouse — управление компьютером движениями глаз и морганием</title>
  <defs>
    <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#2C3E66" stroke-width="0.6"/>
    </pattern>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#E08214"/>
    </marker>
  </defs>
  <rect width="1280" height="300" fill="#1B2A49"/>
  <rect width="1280" height="300" fill="url(#grid)" opacity="0.55"/>
  <!-- глаз: контур век, радужка, система координат глаза -->
  <g transform="translate(170,150)">
    <path d="M -120 0 Q 0 -78 120 0 Q 0 78 -120 0 Z" fill="#EEF3FA" stroke="#92C5DE" stroke-width="3"/>
    <circle cx="26" cy="-6" r="40" fill="#2166AC"/>
    <circle cx="26" cy="-6" r="17" fill="#0B1220"/>
    <circle cx="38" cy="-18" r="6" fill="#FFFFFF" opacity="0.9"/>
    <line x1="-120" y1="0" x2="120" y2="0" stroke="#E08214" stroke-width="1.6" stroke-dasharray="6 5"/>
    <line x1="0" y1="-62" x2="0" y2="62" stroke="#E08214" stroke-width="1.2" stroke-dasharray="4 5"/>
    <circle cx="-120" cy="0" r="4.5" fill="#E08214"/><circle cx="120" cy="0" r="4.5" fill="#E08214"/>
    <text x="-128" y="24" fill="#E08214" font-family="DejaVu Sans, sans-serif" font-size="13">pL</text>
    <text x="110" y="24" fill="#E08214" font-family="DejaVu Sans, sans-serif" font-size="13">pR</text>
    <text x="40" y="44" fill="#92C5DE" font-family="DejaVu Sans, sans-serif" font-size="13">pI</text>
    <text x="-110" y="-46" fill="#92C5DE" font-family="DejaVu Sans, sans-serif" font-size="12">gx = (pI − pL)·eₓ / w</text>
  </g>
  <!-- траектория взгляда к экрану и курсор -->
  <path d="M 300 132 C 380 96, 420 210, 470 168 S 540 110, 560 150" fill="none" stroke="#1B9E9A" stroke-width="2.4"
        stroke-dasharray="3 4" marker-end="url(#arr)"/>
  <circle cx="330" cy="120" r="3.5" fill="#1B9E9A"/><circle cx="405" cy="160" r="3.5" fill="#1B9E9A"/>
  <circle cx="470" cy="168" r="3.5" fill="#1B9E9A"/>
  <g transform="translate(1035,150)">
    <rect x="-150" y="-95" width="300" height="180" rx="10" fill="#0F1A30" stroke="#92C5DE" stroke-width="2"/>
    <circle cx="44" cy="-14" r="30" fill="none" stroke="#E08214" stroke-width="2.4"/>
    <circle cx="44" cy="-14" r="4" fill="#E08214"/>
    <path d="M 52 -6 l 0 34 l 9 -9 l 8 18 l 6 -3 l -8 -17 l 13 0 z" fill="#FFFFFF" stroke="#1B2A49" stroke-width="1.2"/>
    <rect x="-40" y="95" width="80" height="10" fill="#92C5DE"/>
  </g>
  <text x="600" y="128" fill="#FFFFFF" font-family="DejaVu Sans, sans-serif" font-size="54" font-weight="bold"
        letter-spacing="4" text-anchor="middle">GAZE MOUSE</text>
  <text x="600" y="168" fill="#DDE7F5" font-family="DejaVu Sans, sans-serif" font-size="20" text-anchor="middle">Управление компьютером движениями глаз и морганием</text>
  <text x="600" y="204" fill="#92C5DE" font-family="DejaVu Sans, sans-serif" font-size="15" text-anchor="middle">Computer Vision  |  Eye Tracking  |  Human-Computer Interaction</text>
  <text x="600" y="262" fill="#8FA3C2" font-family="DejaVu Sans, sans-serif" font-size="12" text-anchor="middle">ЛКИ Инженерной школы ГУАП · версия 2.0</text>
</svg>
"""


def banner() -> Path:
    d = ROOT / "docs" / "assets" / "banner"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "gaze_mouse_banner.svg"
    p.write_text(BANNER, encoding="utf-8")
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", "1280", "-o", str(d / "gaze_mouse_banner.png"), str(p)], check=True)
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    made = render_dot()
    made.append(gaze_geometry())
    made.append(banner())
    for p in made:
        print("схема:", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
