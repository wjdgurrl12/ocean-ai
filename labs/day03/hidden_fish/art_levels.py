"""같은 바다 10장에 난이도 하·중·상 물고기를 한 마리씩 숨겨 30장을 만들고, 난이도가 갈리는지 잰다.

실행: python art_levels.py            → art_levels/ 에 30장, 측정표(measure.csv), 요약(info.json)
      python art_levels.py --round 1  → 예전 설정(ROUNDS[1])으로 만든다. --out으로 다른 폴더를 준다.
번호: 01~03은 첫째 바다의 하·중·상, 04~06은 둘째 바다, ... 28~30은 열째 바다
여기서 재는 값은 예비 확인용이다. 사람이 느끼는 난이도는 사람이 풀어 봐야 안다.
"""
import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

import art_hide as hide
import art_trial as base
from art_trial import H, HERE, W

LEVELS = ["easy", "normal", "hard"]
# 회차마다 쓴 설정. 1회차는 art_hide.py의 설정 그대로다.
ROUNDS = {
    1: hide.RULES,
    # 2회차: 중과 상이 겹쳐서, 중을 하와 상의 가운데로 옮겼다.
    2: {**hide.RULES, "normal": dict(length=(0.072, 0.084), cover=(0.26, 0.42), contrast=0.10, blend=0.27, pop=0.48)},
}
APART = 0.12          # 같은 바다의 물고기끼리 떨어뜨리는 거리 (화면 너비 대비)


def lab(im):
    """RGB 그림을 사람 눈의 색 차이에 가까운 Lab 값으로 바꾼다."""
    c = np.asarray(im.convert("RGB"), float) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    f = xyz / [0.9505, 1.0, 1.089]
    f = np.where(f > 0.008856, np.cbrt(f), 7.787 * f + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def edge_step(color, seen):
    """보이는 몸의 경계에서, 바로 안쪽과 바로 바깥쪽의 Lab 색 차이 평균"""
    def side(m):
        weight = ndimage.gaussian_filter(m.astype(float), 2)
        return np.stack([ndimage.gaussian_filter(color[..., k] * m, 2) for k in range(3)], -1) / np.maximum(weight, 1e-6)[..., None]
    line = seen & ~ndimage.binary_erosion(seen)
    return float(np.linalg.norm(side(seen) - side(~seen), axis=2)[line].mean())


def measure(sea, puzzle, whole, seen):
    """설정값을 쓰지 않고 완성된 그림에서만 잰다."""
    ys, xs = np.nonzero(whole)
    box = (slice(max(0, ys.min() - 45), ys.max() + 46), slice(max(0, xs.min() - 45), xs.max() + 46))
    whole, seen = whole[box], seen[box]
    after, before = lab(puzzle)[box], lab(sea)[box]
    ring = ndimage.binary_dilation(seen, iterations=25) & ~whole
    return dict(color_gap=round(float(np.linalg.norm(after[seen].mean(0) - after[ring].mean(0))), 1),
                edge=round(edge_step(after, seen), 1),
                edge_sea=round(edge_step(before, seen), 1),        # 물고기가 없을 때 같은 자리의 값
                changed=round(float(np.linalg.norm(after - before, axis=2)[seen].mean()), 1),
                visible_percent=round(100 * float(seen.sum()) / (W * H), 3),
                covered_percent=round(100 * float(1 - seen.sum() / whole.sum()), 1))


def one_sea(job):
    """바다 한 장에 세 난이도를 하나씩 숨긴다."""
    s, path, source, layout, rules, seed, out = job
    sea = Image.open(path).convert("RGB")
    free, rows = layout.copy(), []
    order = np.roll(LEVELS, s)                 # 좋은 자리를 늘 같은 난이도가 먼저 갖지 않게 순서를 돌린다
    for level in order:
        k = LEVELS.index(level)
        rng, rule = np.random.default_rng([seed, s, k]), rules[level]
        spot = None
        for _ in range(4):
            spot = hide.find_spot(sea, free, rule, rng)
            if spot:
                break
        if not spot:
            raise RuntimeError(f"바다 {s + 1} {level}: 숨길 자리를 찾지 못했습니다.")
        whole = np.asarray(spot["shape"]) > 0
        seen = whole & ~spot["front"]
        visible = Image.fromarray((seen * 255).astype(np.uint8))
        sketch = hide.draw_fish(sea, spot, rule, rng)
        puzzle = hide.finish(sea, sketch, sketch, visible)
        far = np.asarray(visible.filter(ImageFilter.MaxFilter(15))) == 0
        assert (np.asarray(puzzle)[far] == np.asarray(sea)[far]).all()     # 물고기 자리 밖은 그대로
        name = f"{3 * s + k + 1:02d}_{level}"
        for im, kind in ((sea, "sea"), (puzzle, "puzzle"), (base.outlined(puzzle, visible), "answer"),
                         (spot["shape"], "mask"), (visible, "visible")):
            im.save(out / f"{name}_{kind}.png")
        cy, cx = ndimage.center_of_mass(seen)
        rows.append(dict(name=name, level=level, sea=s + 1, layout=source, x=round(cx), y=round(cy),
                         length=round(spot["length"]), **measure(sea, puzzle, whole, seen)))
        yy, xx = np.ogrid[:H, :W]
        gy, gx = ndimage.center_of_mass(whole)
        free[np.hypot(xx - gx, yy - gy) < APART * W] = 0
    return rows


def one_sheet(job):
    """한 난이도의 그림 10장을 한 장에 모은다. (예: easy_puzzles.jpg)"""
    out, level, kind = job
    names = [f"{3 * s + LEVELS.index(level) + 1:02d}_{level}" for s in range(10)]
    base.sheet([Image.open(out / f"{n}_{kind}.png") for n in names], names, out / f"{level}_{kind}s.jpg")


def compare(rows, key, sign=1):
    """난이도별 분포와, 하→중→상 순서가 맞는 비율. 찾기 쉬울수록 큰 값이 되게 sign을 준다."""
    by = {v: {r["sea"]: sign * r[key] for r in rows if r["level"] == v} for v in LEVELS}
    result = {v: [round(float(q), 2) for q in np.percentile([sign * x for x in by[v].values()], [0, 50, 100])] for v in LEVELS}
    for a, b in (("easy", "normal"), ("normal", "hard"), ("easy", "hard")):
        pairs = [(x > y) + 0.5 * (x == y) for x, y in itertools.product(by[a].values(), by[b].values())]
        result[f"{a}>{b}"] = dict(any_pair=round(float(np.mean(pairs)), 2),
                                  same_sea=sum(by[a][s] > by[b][s] for s in by[a]))
    result["all_in_order"] = sum(by["easy"][s] > by["normal"][s] > by["hard"][s] for s in by["easy"])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=max(ROUNDS), choices=list(ROUNDS))
    ap.add_argument("--out", type=Path, default=HERE / "art_levels")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rules, seed = ROUNDS[a.round], 6 + a.round      # 회차마다 자리를 새로 뽑는다
    seas = sorted((HERE / "art_trial").glob("*_sea.png"))
    jobs = [(s, p, source, layout, rules, seed, a.out) for s, (p, (source, layout)) in enumerate(zip(seas, base.layouts(len(seas), 0)))]
    with ProcessPoolExecutor(10) as pool:
        rows = sorted(itertools.chain(*pool.map(one_sea, jobs)), key=lambda r: r["name"])
        list(pool.map(one_sheet, [(a.out, level, kind) for level in LEVELS for kind in ("puzzle", "answer")]))
    for r, q in itertools.combinations(rows, 2):
        assert r["sea"] != q["sea"] or np.hypot(r["x"] - q["x"], r["y"] - q["y"]) > 0.06 * W
    with open(a.out / "measure.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {k: compare(rows, k, -1 if k == "covered_percent" else 1)
               for k in ("color_gap", "edge", "changed", "visible_percent", "covered_percent")}
    (a.out / "info.json").write_text(json.dumps(dict(
        seed=seed, round=a.round, rules=rules, rounds=ROUNDS, summary=summary, items=rows), indent=1), encoding="utf-8")
    for key, value in summary.items():
        print(key, value)
    print("완료:", a.out, len(rows), "장")


if __name__ == "__main__":
    main()
