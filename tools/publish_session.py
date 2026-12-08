"""Подготовить результаты сессии к публикации в репозитории.

* сжимает видео в H.264 (ffmpeg из пакета imageio-ffmpeg) и собирает общий
  демонстрационный ролик ``demo_full.mp4`` из всех этапов;
* копирует графики, скриншоты, отчёт и метрики в ``docs/results/<сессия>/``;
* обновляет ``docs/results/README.md`` (список сессий) и ``docs/results/latest`` —
  копию последней сессии, на которую ссылается главный README.

Запуск:  python tools/publish_session.py [папка_сессии | --latest]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORDER = ["splash", "calibration", "accuracy", "draw", "typing", "game", "hud", "screen"]
TITLES = {"calibration": "Калибровка и проверка", "accuracy": "Тест точности", "draw": "Рисование взглядом",
          "typing": "Печать взглядом", "game": "Игра", "hud": "Панель управления курсором",
          "screen": "Управление курсором Windows (запись экрана)", "splash": "Заставки"}


def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def compress(ff: str, src: Path, dst: Path, height: int = 720) -> bool:
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(src), "-vf", f"scale=-2:'min({height},ih)'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-an",
           "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def concat(ff: str, parts: list[Path], dst: Path) -> bool:
    """Склеить ролики (приводим к 1280x720, 25 fps)."""
    if not parts:
        return False
    inputs, filt = [], []
    for i, p in enumerate(parts):
        inputs += ["-i", str(p)]
        filt.append(f"[{i}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                    f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=25,setsar=1[v{i}]")
    fc = ";".join(filt) + ";" + "".join(f"[v{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0[out]"
    cmd = [ff, "-y", "-loglevel", "error", *inputs, "-filter_complex", fc, "-map", "[out]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(dst)]
    return subprocess.run(cmd).returncode == 0


def publish(sdir: Path) -> Path:
    from gazemouse.report import build_report

    if not (sdir / "report.md").exists():
        build_report(sdir)
    out = ROOT / "docs" / "results" / sdir.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for sub in ("plots", "screenshots"):
        if (sdir / sub).exists():
            shutil.copytree(sdir / sub, out / sub)
    for f in sdir.glob("*.json"):
        if f.name == "calibration.json":
            d = json.loads(f.read_text(encoding="utf-8"))
            for vp in d.get("validation_points", []):
                vp.pop("samples", None)  # уменьшаем размер
            (out / f.name).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            shutil.copy2(f, out / f.name)
    for f in ("events.csv", "frames.csv"):
        if (sdir / f).exists():
            shutil.copy2(sdir / f, out / f)

    ff = ffmpeg_exe()
    vids = {p.stem.replace("video_", ""): p for p in sdir.glob("video_*.mp4")}
    (out / "video").mkdir()
    done = []
    if ff:
        for name in [n for n in ORDER if n in vids] + [n for n in vids if n not in ORDER]:
            dst = out / "video" / f"{name}.mp4"
            if compress(ff, vids[name], dst):
                done.append(dst)
                print(f"[publish] видео {name}: {dst.stat().st_size / 1e6:.1f} МБ")
        demo_parts = [out / "video" / f"{n}.mp4" for n in ORDER if n != "splash" and (out / "video" / f"{n}.mp4").exists()]
        if concat(ff, demo_parts, out / "video" / "demo_full.mp4"):
            print(f"[publish] общий ролик: {(out / 'video' / 'demo_full.mp4').stat().st_size / 1e6:.1f} МБ")
    else:
        print("[publish] ffmpeg не найден — видео копируются без сжатия")
        for name, p in vids.items():
            if p.stat().st_size < 90e6:
                shutil.copy2(p, out / "video" / f"{name}.mp4")

    # отчёт с правильными ссылками на видео
    rep = (sdir / "report.md").read_text(encoding="utf-8")
    head, _, _ = rep.partition("## Видео")
    vlist = sorted((out / "video").glob("*.mp4"))
    vid_md = ["## Видео", ""]
    for v in sorted(vlist, key=lambda p: (p.stem != "demo_full", p.stem)):
        title = "Полная демонстрация (все этапы)" if v.stem == "demo_full" else TITLES.get(v.stem, v.stem)
        vid_md.append(f"- [{title}](video/{v.name}) — {v.stat().st_size / 1e6:.1f} МБ")
    shots = sorted((out / "screenshots").glob("*.png")) if (out / "screenshots").exists() else []
    shot_md = ["", "## Скриншоты", ""] + [f"![{s.stem}](screenshots/{s.name})" for s in shots]
    (out / "README.md").write_text(head.rstrip() + "\n\n" + "\n".join(vid_md + shot_md) + "\n", encoding="utf-8")

    latest = ROOT / "docs" / "results" / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out, latest, ignore=shutil.ignore_patterns("*.mp4", "frames.csv"))
    (latest / "SOURCE.txt").write_text(f"Копия сессии {sdir.name} (видео — в docs/results/{sdir.name}/video)\n",
                                       encoding="utf-8")
    index = ROOT / "docs" / "results" / "README.md"
    sessions = sorted(p.name for p in (ROOT / "docs" / "results").iterdir() if p.is_dir() and p.name != "latest")
    index.write_text("# Результаты испытаний\n\n" + "\n".join(f"- [{s}]({s}/README.md)" for s in sessions) + "\n",
                     encoding="utf-8")
    print(f"[publish] готово: {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?")
    ap.add_argument("--latest", action="store_true")
    a = ap.parse_args()
    if a.latest or not a.session:
        cands = sorted(p.parent for p in (ROOT / "sessions").glob("*/frames.csv"))
        if not cands:
            print("Нет записанных сессий в папке sessions/")
            return 1
        sdir = cands[-1]
    else:
        sdir = Path(a.session)
    publish(sdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
