"""만화풍 바다의 산호 뒤에 물고기를 숨긴다. (art_trial.py의 다음 단계)

art_trial과 달라진 점
  1. 그림에서 산호 줄기나 바위를 색으로 찾아, 물고기 몸의 일부를 그 뒤에 가린다.
  2. 물고기 색을 바로 뒤 배경에서 가져온다. 눈도 작고 주변 색에 가깝다.
  3. 복잡한 자리를 골라 숨기고, 어려울수록 작게 그린다.

서버: CUDA_VISIBLE_DEVICES=3 python art_hide.py
PC:   python art_hide.py --dry --reuse art_trial   (AI가 그려 둔 바다에, 물고기만 코드로 그려 숨긴다)
결과: art_v2/ 에 *_sea, *_puzzle, *_answer, *_mask(물고기 전체), *_visible(보이는 부분)
"""
import argparse
import colorsys
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
from scipy.interpolate import splev, splprep

import art_trial as base
from art_trial import H, HERE, STYLE, W

LEVELS = ["easy"] * 3 + ["normal"] * 3 + ["hard"] * 4
# 길이(화면 너비 대비), 가리는 비율, 색 차이, 주변 색이 비치는 정도, 테두리·눈이 튀는 정도, AI가 다시 그리는 정도
RULES = {
    "easy": dict(length=(0.085, 0.105), cover=(0.20, 0.40), contrast=0.15, blend=0.15, pop=0.60, strength=0.50),
    "normal": dict(length=(0.066, 0.082), cover=(0.32, 0.50), contrast=0.05, blend=0.40, pop=0.35, strength=0.45),
    "hard": dict(length=(0.056, 0.070), cover=(0.36, 0.54), contrast=0.03, blend=0.42, pop=0.38, strength=0.40),
}
base.SEA = ("dense underwater coral reef filling the frame, many overlapping branching corals, sea fans, sponges, "
            f"seaweed and rocks, intricate layered details, empty scene, {STYLE}")
base.FISH = {k: f"a small cartoon fish hiding behind coral, side view, same colors as the coral around it, {STYLE}"
             for k in RULES}


def curve(points):
    """점들을 지나는 부드러운 닫힌 선"""
    p = np.array(points + points[:1], float).T
    return np.array(splev(np.linspace(0, 1, 80), splprep(p, s=0, per=True)[0])).T


BODY = curve([(0.44, 0.02), (0.33, -0.11), (0.12, -0.185), (-0.12, -0.13), (-0.33, -0.045),
              (-0.33, 0.045), (-0.12, 0.13), (0.12, 0.18), (0.33, 0.12)])
FINS = [curve([(-0.29, 0), (-0.42, -0.10), (-0.55, -0.19), (-0.51, -0.06), (-0.48, 0), (-0.51, 0.06), (-0.55, 0.19), (-0.42, 0.10)]),
        curve([(0.17, -0.15), (0.05, -0.25), (-0.12, -0.255), (-0.21, -0.17), (-0.17, -0.09), (0.0, -0.12)]),
        curve([(0.02, 0.14), (-0.06, 0.235), (-0.16, 0.225), (-0.18, 0.09)])]


def placer(cx, cy, length, angle, flip):
    c, s = math.cos(angle), math.sin(angle)

    def place(points):
        q = np.atleast_2d(np.asarray(points, float)) * length * [-1 if flip else 1, 1]
        return np.stack([cx + q[:, 0] * c - q[:, 1] * s, cy + q[:, 0] * s + q[:, 1] * c], 1)
    return place


def silhouette(place):
    shape = Image.new("L", (W, H))
    draw = ImageDraw.Draw(shape)
    for part in [BODY, *FINS]:
        draw.polygon([tuple(q) for q in place(part)], fill=255)
    return shape


def clusters(rgb, rng, k=4):
    """작은 구역을 비슷한 색끼리 k개로 나눈다."""
    small = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(2)), np.float32)
    points = small[::3, ::3].reshape(-1, 3)
    centers = points[rng.choice(len(points), k, replace=False)]
    for _ in range(8):
        near = ((points[:, None] - centers) ** 2).sum(2).argmin(1)
        centers = np.stack([points[near == j].mean(0) if (near == j).any() else centers[j] for j in range(k)])
    label = ((small[:, :, None] - centers) ** 2).sum(3).argmin(2).astype(np.uint8)
    return np.asarray(Image.fromarray(label).filter(ImageFilter.ModeFilter(7))), centers


def keep_big(mask, least):
    pieces, count = ndimage.label(mask)
    if not count:
        return mask
    return np.concatenate([[False], np.bincount(pieces.ravel())[1:] >= least])[pieces]


def find_spot(sea, layout, rule, rng, tries=420):
    """몸의 일부를 가릴 산호가 있고 주변이 복잡한 자리를 고른다."""
    a = np.asarray(sea)
    gray = np.asarray(sea.convert("L"), float)
    busy = np.hypot(*np.gradient(gray))
    ground = np.isin(layout, [5, 7, 2])
    best = None
    for _ in range(tries):
        length = rng.uniform(*rule["length"]) * W
        cx, cy = rng.uniform(0.08, 0.92) * W, rng.uniform(0.12, 0.90) * H
        if not ground[int(cy), int(cx)]:
            continue
        place = placer(cx, cy, length, rng.uniform(-0.6, 0.6), rng.random() < 0.5)
        shape, eye = silhouette(place), place((0.29, -0.035))[0]
        pad = int(length * 0.85)
        x0, y0 = max(0, int(cx) - pad), max(0, int(cy) - pad)
        box = (slice(y0, min(H, y0 + 2 * pad)), slice(x0, min(W, x0 + 2 * pad)))
        near = shape.crop((x0, y0, box[1].stop, box[0].stop))      # 물고기 주변만 잘라서 계산한다
        fish = np.asarray(near) > 0
        if ground[box][fish].mean() < 0.9 or fish.sum() < 0.98 * (np.asarray(shape) > 0).sum():
            continue
        ring = (np.asarray(near.filter(ImageFilter.BoxBlur(15))) > 0) & ~fish
        label, centers = clusters(a[box], rng)
        yy, xx = np.mgrid[box]
        head = np.hypot(xx - eye[0], yy - eye[1]) < 0.085 * length
        for c in range(len(centers)):
            front = keep_big(label == c, 0.12 * fish.sum())           # 작은 얼룩은 산호로 보지 않는다
            seen = keep_big(fish & ~front, 0.07 * fish.sum())         # 너무 작은 몸 조각은 없앤다
            pieces, count = ndimage.label(seen)
            face = pieces[min(int(eye[1]) - y0, fish.shape[0] - 1), min(int(eye[0]) - x0, fish.shape[1] - 1)]
            if not face or count > 3 or (pieces == face).sum() < 0.33 * fish.sum():
                continue
            front = front | (fish & ~seen)
            covered = front[fish].mean()
            # 몸 밖으로도 이어지는 진짜 산호여야 하고, 눈은 보여야 한다
            if not rule["cover"][0] <= covered <= rule["cover"][1] or front[ring].mean() < 0.15 or front[head].any():
                continue
            others = [j for j in range(len(centers)) if j != c]
            back = max(others, key=lambda j: (label[ring | fish] == j).mean())
            score = busy[box][ring].mean() - 0.04 * np.linalg.norm(centers[c] - centers[back])
            if best is None or score > best["score"]:
                full = np.zeros((H, W), bool)
                full[box] = front & fish
                best = dict(score=score, shape=shape, place=place, length=length, front=full,
                            back=centers[back], coral=centers[c], covered=float(covered))
    return best


def draw_fish(sea, spot, rule, rng):
    """바로 뒤 배경색 몸통에, 앞을 가린 산호 색 줄무늬를 넣은 물고기. 4배로 그려 줄인다."""
    k, place, back = 4, spot["place"], spot["back"]
    contrast, blend, pop = rule["contrast"], rule["blend"], rule["pop"]
    x0, y0, x1, y1 = spot["shape"].getbbox()
    x0, y0, x1, y1 = x0 - 6, y0 - 6, x1 + 6, y1 + 6
    size = ((x1 - x0) * k, (y1 - y0) * k)
    h, light, s = colorsys.rgb_to_hls(*(back / 255))
    other = np.array(colorsys.hls_to_rgb((h + rng.choice([-1, 1]) * rng.uniform(0.12, 0.3)) % 1,
                                         np.clip(light + (0.18 if light < 0.5 else -0.18), 0.2, 0.8), max(s, 0.45))) * 255
    skin = other * contrast + back * (1 - contrast)
    stripe = 0.5 * skin + 0.5 * spot["coral"]
    ink = skin * (1 - 0.55 * pop - 0.08)

    def pts(points):
        return [((x - x0) * k, (y - y0) * k) for x, y in place(points)]

    def tone(c):
        return tuple(int(v) for v in np.clip(c, 0, 255)) + (255,)

    def line(draw, points, color, width):
        draw.line(pts(points), fill=tone(color), width=max(1, round(width * k)), joint="curve")

    layer = Image.new("RGBA", size, tone(skin)[:3] + (0,))
    draw = ImageDraw.Draw(layer)
    for fin in FINS:
        draw.polygon(pts(fin), fill=tone(skin * 0.88))
        line(draw, np.vstack([fin, fin[:1]]), ink, 1.0)
    for y in (-0.10, -0.05, 0, 0.05, 0.10):                      # 꼬리 살
        line(draw, [(-0.36, y * 0.5), (-0.49, y * 1.25)], skin * 0.74, 0.8)
    body = Image.new("L", size)
    ImageDraw.Draw(body).polygon(pts(BODY), fill=255)
    paint = Image.new("RGBA", size, tone(skin))
    draw = ImageDraw.Draw(paint)
    draw.polygon(pts([(0.5, 0.05), (0.1, 0.075), (-0.4, 0.02), (-0.4, 0.3), (0.5, 0.3)]), fill=tone(skin * 0.9 + 25))
    for x in (0.10, -0.05, -0.19):                               # 몸을 끊어 보이게 하는 줄무늬
        draw.polygon(pts([(x + 0.035, -0.3), (x + 0.055, 0), (x + 0.02, 0.3), (x - 0.035, 0.3), (x - 0.015, 0), (x - 0.03, -0.3)]),
                     fill=tone(stripe))
    layer.paste(paint, (0, 0), body)
    draw = ImageDraw.Draw(layer)
    line(draw, np.vstack([BODY, BODY[:1]]), ink, 1.1)
    line(draw, [(0.19, -0.10), (0.165, -0.03), (0.17, 0.04), (0.20, 0.10)], ink, 1.0)      # 아가미
    line(draw, [(0.43, 0.035), (0.37, 0.05)], ink, 1.0)                                     # 입
    x, y = pts((0.29, -0.035))[0]
    r = max(2.3, 0.024 * spot["length"]) * k
    white = skin + (np.array([240, 235, 218.]) - skin) * (0.15 + 0.6 * pop)
    draw.ellipse([x - r * 1.5, y - r * 1.5, x + r * 1.5, y + r * 1.5], fill=tone(white))
    draw.ellipse([x - r, y - r, x + r, y + r], fill=tone(skin * (0.45 - 0.45 * pop) + 14))
    small = layer.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS)
    im = sea.copy()
    around = im.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(5))         # 뒤 배경의 얼룩이 몸에 비친다
    im.paste(Image.blend(small.convert("RGB"), around, blend), (x0, y0), small.getchannel("A"))
    return im


def finish(sea, drawn, sketch, visible):
    """AI가 바꾼 색을 밑그림 색으로 되돌리고, 보이는 부분만 바다 위에 올린다."""
    a, d, s = (np.asarray(im.convert("RGB"), float) for im in (sea, drawn, sketch))
    v = np.asarray(visible) > 0
    d = np.clip(d + 0.85 * (s[v].mean(0) - d[v].mean(0)), 0, 255)
    alpha = np.asarray(visible.filter(ImageFilter.GaussianBlur(0.9)), float)[..., None] / 255
    return Image.fromarray(np.round(a * (1 - alpha) + d * alpha).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="물고기를 AI 없이 코드로만 그린다")
    ap.add_argument("--reuse", type=Path, help="이 폴더의 *_sea.png를 배경으로 다시 쓴다 (art_trial, seed 0)")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=HERE / "art_v2")
    a = ap.parse_args()
    if a.dry and not a.reuse:
        raise SystemExit("--dry에는 --reuse로 바다 그림 폴더가 필요합니다.")
    a.out.mkdir(parents=True, exist_ok=True)
    painter = None if a.dry else base.Painter(a.steps)
    seas = sorted(a.reuse.glob("*_sea.png")) if a.reuse else None
    plans = base.layouts(len(LEVELS), 0 if a.reuse else a.seed)
    puzzles, answers, names, records = [], [], [], []
    for i, ((source, layout), level) in enumerate(zip(plans, LEVELS), 1):
        rng, rule, began = np.random.default_rng([a.seed, i]), RULES[level], time.perf_counter()
        spot = None
        for attempt in range(3):       # 숨길 자리가 없는 바다는 새로 그린다
            n = a.seed * 1000 + i + 100 * attempt
            sea = (Image.open(seas[i - 1]) if seas else painter.sea(base.sea_sketch(layout, rng), n)).convert("RGB")
            spot = find_spot(sea, layout, rule, rng)
            if spot:
                break
        if not spot:
            print(f"{i:02d} 숨길 자리를 찾지 못해 건너뜁니다.", flush=True)
            continue
        whole = np.asarray(spot["shape"]) > 0
        visible = Image.fromarray(((whole & ~spot["front"]) * 255).astype(np.uint8))
        sketch = draw_fish(sea, spot, rule, rng)
        drawn = painter.fish(sketch, spot["shape"].filter(ImageFilter.MaxFilter(5)), level, rule["strength"], n + 500) if painter else sketch
        puzzle = finish(sea, drawn, sketch, visible)
        gap = np.abs(np.asarray(puzzle, int) - np.asarray(sea, int)).mean(2)
        far = np.asarray(visible.filter(ImageFilter.MaxFilter(15))) == 0
        assert gap[far].max() == 0      # 물고기 자리 밖은 바다 그림 그대로
        name = f"{i:02d}_{level}"
        answer = base.outlined(puzzle, visible)
        for im, kind in ((sea, "sea"), (puzzle, "puzzle"), (answer, "answer"), (spot["shape"], "mask"), (visible, "visible")):
            im.save(a.out / f"{name}_{kind}.png")
        puzzles.append(puzzle)
        answers.append(answer)
        names.append(name)
        records.append(dict(name=name, level=level, layout=source, covered_percent=round(100 * spot["covered"]),
                            visible_percent=round(100 * float((np.asarray(visible) > 0).mean()), 2),
                            changed_inside=round(float(gap[np.asarray(visible) > 0].mean()), 1),
                            seconds=round(time.perf_counter() - began, 1)))
        print(records[-1], flush=True)
    base.sheet(puzzles, [n[:2] for n in names], a.out / "puzzles.jpg")
    base.sheet(answers, names, a.out / "answers.jpg")
    (a.out / "info.json").write_text(json.dumps(dict(model=base.MODEL, steps=a.steps, seed=a.seed, rules=RULES, items=records),
                                                indent=1), encoding="utf-8")
    print("완료:", a.out / "puzzles.jpg", f"| GPU 최고 {painter.peak():.1f} GiB" if painter else "| 물고기는 코드로 그림")


if __name__ == "__main__":
    main()
