"""解説動画を作る共通部品。場面（見出し・説明・描画関数）を並べるとMP4になる。

描画関数は draw(fig, p) の形で、p は場面内の進み具合（0〜1）。
書き出しには ffmpeg が必要（解析だけなら不要）。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ds_common as ds

FPS = 20


def ease(p: float) -> float:
    """動き出しと止まり際をなめらかにする。"""
    return p * p * (3 - 2 * p)


def part(p: float, start: float, end: float) -> float:
    """p のうち start〜end の区間を 0〜1 に引き直す。"""
    return ease(min(1.0, max(0.0, (p - start) / (end - start))))


class Movie:
    def __init__(self, path: Path):
        if not shutil.which("ffmpeg"):
            ds.fail("動画の作成には ffmpeg が必要です。")
        self.plt = ds.setup_plot()
        self.plt.rcParams.update({"font.size": 15, "axes.labelsize": 15})
        self.path, self.time, self.chapters = Path(path), 0.0, []
        self.fig = self.plt.figure(figsize=(12.8, 7.2), dpi=100)
        self.pipe = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720",
             "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
             "-preset", "medium", "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)

    def _render(self, title, caption, draw, p) -> bytes:
        self.fig.clear()
        self.fig.text(0.05, 0.925, title, fontsize=25, color=ds.INK, va="center")
        words = self.fig.text(0.05, 0.075, caption, fontsize=18, color=ds.INK, va="center", linespacing=1.6)
        draw(self.fig, p)
        self.fig.canvas.draw()
        if words.get_window_extent().x1 > 1250:
            ds.fail(f"説明が画面からはみ出します。途中に改行を入れてください: {caption}")
        return bytes(self.fig.canvas.buffer_rgba())

    def scene(self, title, caption, draw, move=3.0, hold=2.5, poster=False):
        """move秒かけて動かし、hold秒止める。止まっている間は同じ画像を使い回す。"""
        self.chapters.append((round(self.time, 1), title))
        frames = max(1, round(move * FPS))
        for i in range(frames):
            image = self._render(title, caption, draw, (i + 1) / frames)
            self.pipe.stdin.write(image)
        for _ in range(round(hold * FPS)):
            self.pipe.stdin.write(image)
        if poster:
            self.fig.savefig(self.path.with_suffix(".jpg"), dpi=100, pil_kwargs={"quality": 88})
        self.time += (frames + round(hold * FPS)) / FPS

    def close(self) -> str:
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError(f"ffmpegが失敗しました: {self.path}")
        self.plt.close(self.fig)
        lines = [f"{self.path.name}（{self.time:.1f}秒）"] + [f"  {t}: {title}" for t, title in self.chapters]
        return "\n".join(lines)


def update_guide(guide: Path, log: str) -> None:
    """guide.html の場面ボタンを、作った動画の場面と時刻に合わせて書き直す。"""
    if not guide.is_file():
        return
    text = guide.read_text(encoding="utf-8")
    for block in re.split(r"^(?=\w+\.mp4（)", log, flags=re.M)[1:]:
        name = block.split(".mp4", 1)[0]
        buttons = "".join(f'\n        <li><button type="button" data-t="{t}">{title}</button></li>'
                          for t, title in re.findall(r"^  ([\d.]+): (.+)$", block, flags=re.M))
        text = re.sub(rf'(src="assets/{name}\.mp4".*?<ol class="chapters"[^>]*>).*?(\s*</ol>)',
                      lambda m: m[1] + buttons + "\n      </ol>", text, count=1, flags=re.S)
    guide.write_text(text, encoding="utf-8")


def build(functions: dict, out: Path, guide: Path | None = None) -> None:
    """引数で指定された動画（省略時は全て）を作り、場面の開始時刻を表示する。

    複数あるときは、1本ごとに子プロセスを起動して並列に作る。
    """
    names = sys.argv[1:] or list(functions)
    unknown = [n for n in names if n not in functions]
    if unknown:
        ds.fail(f"動画 {unknown} はありません。選べる名前: {', '.join(functions)}")
    out.mkdir(parents=True, exist_ok=True)
    if len(names) == 1:
        log = functions[names[0]](out / f"{names[0]}.mp4")
        print(log)
        if not os.environ.get("DS_VIDEO_CHILD"):
            update_guide(guide or out.parent / "guide.html", log)
        return

    def run(name):
        return subprocess.run([sys.executable, sys.argv[0], name], capture_output=True, text=True,
                              env=dict(os.environ, DS_VIDEO_CHILD="1"))

    with ThreadPoolExecutor(min(len(names), 4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(run, names))
    for name, result in zip(names, results):
        print(result.stdout if result.returncode == 0 else f"{name} の作成に失敗しました。\n{result.stderr}", end="")
    update_guide(guide or out.parent / "guide.html", "".join(r.stdout for r in results if r.returncode == 0))
    if any(r.returncode for r in results):
        raise SystemExit(1)
