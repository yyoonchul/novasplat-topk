"""Build the figures in docs/assets/ from the numbers in results/ and the crops in tools/case/.

	python3 tools/make_figures.py

Writes docs/assets/case_can.png, docs/assets/pipeline.svg, docs/assets/bop_test.svg, and docs/assets/time.svg.
The case crops come from HOPEv2 val scene 1, image 0 (the can), rendered by the final run's visualizer.
Needs Pillow and the Pretendard font (falls back to the default PIL font without it).
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "tools" / "case"
OUT = ROOT / "docs" / "assets"

INK, MUTED, LINE, SOFT = "#16161a", "#5f5f66", "#d9d9de", "#f4f4f6"
ACCENT, ACCENT_SOFT, GOOD = "#c2410c", "#fff1e8", "#2e7d32"
BAD = "#c00000"
FONT = "Pretendard, Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def font(weight: str, size: int):
	path = Path.home() / f"Library/Fonts/Pretendard-{weight}.otf"
	return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


# ---------- case_can.png: one wrong pose fixed by a second RANSAC pose ----------
def case_figure() -> None:
	P, G, M, TOP, BOTTOM = 440, 36, 40, 92, 96
	thumb, tgap = 136, 16
	col3 = thumb + 170
	W = M * 2 + P * 3 + col3 + G * 3
	H = TOP + P + BOTTOM
	im = Image.new("RGB", (W, H), "white")
	d = ImageDraw.Draw(im)
	head, sub, small = font("SemiBold", 25), font("Medium", 21), font("Medium", 20)
	big = font("Bold", 23)

	def panel(name: str, x: int, size: int = P, y: int = TOP):
		im.paste(Image.open(CASE / f"{name}.png").convert("RGB").resize((size, size), Image.LANCZOS), (x, y))

	x1, x2 = M, M + P + G
	x3 = x2 + P + G
	x4 = x3 + col3 + G
	heads = [(x1, "Input image"), (x2, "NovaSplat"), (x3, "NovaSplat-TopK"), (x4, "NovaSplat-TopK")]
	subs = [(x1, "HOPEv2 val, scene 1"), (x2, "keeps 1 RANSAC pose"), (x3, "keeps 3 RANSAC poses"),
			(x4, "picks the best score")]
	for (x, t), (_, s) in zip(heads, subs):
		d.text((x, 30), t, font=head, fill=INK)
		d.text((x, 62), s, font=sub, fill=MUTED)
	panel("query", x1)
	panel("pose1", x2)
	panel("pose2", x4)
	scores = [("pose1", "65.5", BAD), ("pose2", "142.1", GOOD), ("pose3", "55.6", BAD)]
	for i, (name, s, col) in enumerate(scores):
		y = TOP + i * (thumb + tgap)
		panel(name, x3, thumb, y)
		d.text((x3 + thumb + 16, y + 34), f"pose {i + 1}", font=small, fill=MUTED)
		d.text((x3 + thumb + 16, y + 62), f"score {s}", font=big, fill=col)
	yb = TOP + P + 22
	d.text((x2, yb), "Wrong pose", font=big, fill=BAD)
	d.text((x2, yb + 34), "off by 122° and 55 mm", font=sub, fill=MUTED)
	d.text((x3, yb), "15 candidates scored", font=big, fill=INK)
	d.text((x3, yb + 34), "with NovaSplat's own score", font=sub, fill=MUTED)
	d.text((x4, yb), "Right pose", font=big, fill=GOOD)
	d.text((x4, yb + 34), "off by 1.2° and 0.4 mm", font=sub, fill=MUTED)
	im.save(OUT / "case_can.png", optimize=True)


# ---------- SVG helpers ----------
def esc(s: str) -> str:
	return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=15, weight=400, fill=INK, anchor="start", extra=""):
	return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
			f'text-anchor="{anchor}" {extra}>{esc(s)}</text>')


def lines(x, y, rows, size=14, gap=20, weight=400, fill=INK):
	return "".join(text(x, y + i * gap, r, size, weight, fill) for i, r in enumerate(rows))


def svg(w, h, body, title, desc):
	return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
			f'font-family="{FONT}" role="img" aria-labelledby="t d">'
			f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>'
			f'<rect width="{w}" height="{h}" fill="white"/>{body}</svg>\n')


# ---------- pipeline.svg: four stages, two changed ----------
def pipeline() -> None:
	W, H = 1248, 500
	bw, bh, y0, gap = 264, 122, 24, 48
	xs = [24 + i * (bw + gap) for i in range(4)]
	stages = [
		("1  Onboarding", ["Reference video → 3DGS", "+ mesh → templates"], False),
		("2  Detection + matching", ["CNOS25 detection,", "DINOv3 + GeDi features"], False),
		("3  Coarse pose", ["RANSAC on 3D matches", "from the depth image"], True),
		("4  Refinement", ["Render the 3DGS model,", "compare with the image"], True),
	]
	b = []
	for x, (name, rows, changed) in zip(xs, stages):
		b.append(f'<rect x="{x}" y="{y0}" width="{bw}" height="{bh}" rx="10" '
				 f'fill="{ACCENT_SOFT if changed else SOFT}" stroke="{ACCENT if changed else LINE}" '
				 f'stroke-width="{2 if changed else 1.5}"/>')
		b.append(text(x + 18, y0 + 34, name, 17, 700))
		b.append(lines(x + 18, y0 + 62, rows, 14, 20, 400, MUTED))
		tag, col = ("changed", ACCENT) if changed else ("unchanged", MUTED)
		b.append(text(x + 18, y0 + bh - 14, tag, 13, 600, col))
	for x in xs[:-1]:
		ax = x + bw + 8
		b.append(f'<path d="M{ax} {y0 + bh / 2} h{gap - 22}" stroke="{MUTED}" stroke-width="2" '
				 f'marker-end="url(#arr)"/>')
	b.insert(0, f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
				f'markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>')

	cy, ch = y0 + bh + 44, 290
	cards = [
		(xs[2], "Keep more RANSAC poses",
		 ["Keeps only the pose with", "the most inliers.", "5 symmetry candidates."],
		 ["Keeps up to 3 poses whose", "rotations differ by > 30°.", "15 candidates, picked by",
		  "NovaSplat's own score."],
		 "AR +0.048, +0.6 s per image"),
		(xs[3], "Stop refinement earlier",
		 ["Stops after 30 steps", "without improvement."],
		 ["Stops after 5 steps", "without improvement."],
		 "38.6 s → 11.3 s per image"),
	]
	for x, title, before, after, effect in cards:
		cx = x + bw / 2
		b.append(f'<path d="M{cx} {y0 + bh} v{cy - y0 - bh}" stroke="{ACCENT}" stroke-width="2" '
				 f'stroke-dasharray="4 4"/>')
		b.append(f'<rect x="{x}" y="{cy}" width="{bw}" height="{ch}" rx="10" fill="white" '
				 f'stroke="{ACCENT}" stroke-width="1.5"/>')
		b.append(text(x + 18, cy + 30, title, 16, 700))
		b.append(text(x + 18, cy + 58, "BEFORE", 12, 700, MUTED, extra='letter-spacing="0.08em"'))
		b.append(lines(x + 18, cy + 78, before, 14, 19, 400, MUTED))
		ya = cy + 78 + len(before) * 19 + 12
		b.append(text(x + 18, ya, "AFTER", 12, 700, ACCENT, extra='letter-spacing="0.08em"'))
		b.append(lines(x + 18, ya + 20, after, 14, 19, 500, INK))
		b.append(f'<line x1="{x + 18}" y1="{cy + ch - 40}" x2="{x + bw - 18}" y2="{cy + ch - 40}" stroke="{LINE}"/>')
		b.append(text(x + 18, cy + ch - 15, effect, 14, 700, ACCENT))

	b.append(lines(xs[0], cy + 30, ["Kept as published:", "onboarding, detection, features,",
									 "the score, and the refiner's loss.", "",
									 "No model is retrained."], 14, 21, 400, MUTED))
	(OUT / "pipeline.svg").write_text(svg(
		W, H, "".join(b), "NovaSplat pipeline and the two stages NovaSplat-TopK changes",
		"Four stages: onboarding, detection and matching, coarse pose, refinement. "
		"Coarse pose now keeps up to 3 RANSAC poses (15 candidates) instead of 1 (5 candidates). "
		"Refinement stops after 5 steps without improvement instead of 30."), encoding="utf-8")


# ---------- bop_test.svg: HOPEv2 test AP from the BOP server ----------
def bop_chart() -> None:
	r = json.loads((ROOT / "results" / "bop_test_hopev2.json").read_text())
	board = [("NovaSplat-TopK (ours, private)", r["AP"], True),
			 ("NovaSplat", r["leaderboard_NovaSplat_CNOS25"]["AP"], False),
			 ("X0", 0.473, False), ("GFreeDet2", 0.452, False), ("GFreeDet2, default 2D", 0.411, False),
			 ("GFreeDet2-lite", 0.396, False), ("OPFormer", 0.335, False), ("NeMO-Pose", 0.302, False)]
	W, row, x0, top = 860, 40, 250, 56
	plot_w, vmax = 400, 0.6
	H = top + row * len(board) + 64
	b = [text(24, 30, "AP on the hidden HOPEv2 test set (BOP server)", 17, 700)]
	for t in (0, 0.2, 0.4, 0.6):
		gx = x0 + plot_w * t / vmax
		b.append(f'<line x1="{gx}" y1="{top - 8}" x2="{gx}" y2="{top + row * len(board) - 6}" stroke="#eeeef1"/>')
		b.append(text(gx, top + row * len(board) + 14, f"{t:.1f}", 12, 400, MUTED, "middle"))
	for i, (name, v, ours) in enumerate(board):
		y = top + i * row
		w = plot_w * v / vmax
		col = ACCENT if ours else ("#8c8c94" if name == "NovaSplat" else "#c9c9cf")
		b.append(f'<g><title>{esc(name)}: AP {v:.3f}</title>'
				 f'<rect x="{x0 - 240}" y="{y - 4}" width="{240 + plot_w + 90}" height="{row - 4}" fill="transparent"/>'
				 f'<path d="M{x0} {y + 4}h{w - 4}a4 4 0 0 1 4 4v{row - 24}a4 4 0 0 1 -4 4h{-(w - 4)}z" fill="{col}"/></g>')
		b.append(text(x0 - 12, y + row / 2 - 2, name, 14, 700 if ours else 400, INK, "end"))
		b.append(text(x0 + w + 8, y + row / 2 - 2, f"{v:.3f}", 14, 700 if ours else 500, INK))
	ys = top + 0 * row + row / 2 - 2
	b.append(text(x0 + plot_w * r["AP"] / vmax + 62, ys, "+0.034 over NovaSplat", 13, 700, ACCENT))
	b.append(text(24, H - 18, "Public leaderboard as of 2026-12-14. Ours and NovaSplat use RGB-D; the others use RGB only.",
				  12, 400, MUTED))
	(OUT / "bop_test.svg").write_text(svg(
		W, H, "".join(b), "HOPEv2 test AP from the BOP server",
		"; ".join(f"{n}: {v:.3f}" for n, v, _ in board)), encoding="utf-8")


# ---------- time.svg: time per image on validation ----------
def time_chart() -> None:
	rows = [("NovaSplat", [3.3, 18.3, 38.6]), ("NovaSplat-TopK", [3.3, 19.5, 11.3])]
	parts = [("Detection", "#c9c9cf"), ("Coarse pose", "#8c8c94"), ("Refinement", ACCENT)]
	W, x0, plot_w, vmax, top, row = 760, 150, 520, 62, 76, 54
	H = top + row * 2 + 46
	b = [text(24, 30, "Time per image on HOPEv2 val (seconds)", 17, 700)]
	lx = 24
	for name, col in parts:
		b.append(f'<rect x="{lx}" y="46" width="12" height="12" rx="2" fill="{col}"/>')
		b.append(text(lx + 18, 57, name, 13, 400, MUTED))
		lx += 30 + len(name) * 7.5
	for i, (name, vals) in enumerate(rows):
		y = top + i * row
		x = x0
		for (part, col), v in zip(parts, vals):
			w = plot_w * v / vmax
			b.append(f'<g><title>{esc(name)}, {part}: {v} s</title>'
					 f'<rect x="{x}" y="{y}" width="{max(w - 2, 1)}" height="{row - 18}" rx="3" fill="{col}"/></g>')
			if w > 40:
				b.append(text(x + w / 2 - 1, y + (row - 18) / 2 + 5, f"{v}", 13, 600,
							  "white" if col != "#c9c9cf" else INK, "middle"))
			x += w
		b.append(text(x0 - 12, y + (row - 18) / 2 + 5, name, 14, 600, INK, "end"))
		b.append(text(x + 8, y + (row - 18) / 2 + 5, f"{sum(vals):.1f} s", 14, 700, INK))
	b.append(text(24, H - 14, "10 images, one process, NVIDIA L40S. Detection includes model loading.", 12, 400, MUTED))
	(OUT / "time.svg").write_text(svg(
		W, H, "".join(b), "Time per image on HOPEv2 val",
		"NovaSplat 60.2 s (detection 3.3, coarse 18.3, refinement 38.6); "
		"NovaSplat-TopK 34.1 s (detection 3.3, coarse 19.5, refinement 11.3)"), encoding="utf-8")


if __name__ == "__main__":
	OUT.mkdir(parents=True, exist_ok=True)
	case_figure()
	pipeline()
	bop_chart()
	time_chart()
	print("wrote", *sorted(p.name for p in OUT.iterdir()))
