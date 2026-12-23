"""게임 사진을 학습에서 빼고, 남은 사진을 학습용과 검증용으로 나눠 split.json에 적는다.

같은 장면을 여러 번 찍은 사진이 양쪽에 섞이면 AI가 답을 미리 본 셈이 된다.
그래서 (1) 게임 사진과 비슷한 사진은 학습에서 빼고, (2) 비슷한 사진끼리는 같은 쪽에 둔다.

실행: python make_split.py          split.json 저장
      python make_split.py --show   게임 사진마다 가장 비슷한 사진을 similar_*.jpg로 그린다
"""
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from find_hidden import ARCHIVE, HERE, PICKS, read

SAME = 0.80          # 이 값 이상 비슷하면 같은 장면으로 본다
VAL_SHARE = 0.15
# 자동 비교가 놓쳐 눈으로 찾은, 게임 사진과 같은 장면
EXTRA_SIMILAR = []


def feature(name):
    """색이 있는 작은 사진(배치)과 색 분포를 함께 쓴다."""
    im = read(name).convert("RGB")
    small = np.asarray(im.resize((16, 12), Image.BOX), float)
    layouts = []
    for a in (small, small[:, ::-1]):            # 좌우로 뒤집힌 사본도 찾는다
        v = (a - a.mean((0, 1))).ravel()
        layouts.append(v / (np.linalg.norm(v) + 1e-6))
    a = np.asarray(im.resize((160, 120), Image.BOX)) // 32
    hist = np.bincount((a[..., 0] * 64 + a[..., 1] * 8 + a[..., 2]).ravel().astype(int), minlength=512)
    return layouts[0], layouts[1], np.sqrt(hist / hist.sum())


def similarity(names):
    with ProcessPoolExecutor(max_workers=6) as pool:
        a, b, h = (np.stack(v) for v in zip(*pool.map(feature, names, chunksize=32)))
    return 0.5 * np.maximum(a @ a.T, a @ b.T) + 0.5 * (h @ h.T)


def show(ids, sim):
    w, h, near = 200, 150, 7
    for part in range(2):
        games = PICKS[part * 10:part * 10 + 10]
        page = Image.new("RGB", ((near + 1) * w, len(games) * (h + 16)), "white")
        draw = ImageDraw.Draw(page)
        for y, g in enumerate(games):
            order = np.argsort(-sim[ids.index(g)])[:near + 1]
            for x, j in enumerate(order):
                im = read(f"SUIM/train_val/images/{ids[j]}.jpg").convert("RGB").resize((w - 4, h))
                page.paste(im, (x * w, y * (h + 16) + 14))
                draw.text((x * w + 2, y * (h + 16) + 1), f"{ids[j]} {sim[ids.index(g), j]:.2f}", fill="black")
        page.save(HERE / f"similar_{part + 1}.jpg", quality=88)


def main():
    with ZipFile(ARCHIVE) as z:
        ids = sorted(Path(n).stem for n in z.namelist()
                     if n.startswith("SUIM/train_val/images/") and n.endswith(".jpg"))
        tests = sorted(Path(n).stem for n in z.namelist()
                       if n.startswith("SUIM/TEST/images/") and n.endswith(".jpg"))
    everything = similarity([f"SUIM/train_val/images/{p}.jpg" for p in ids]
                            + [f"SUIM/TEST/images/{p}.jpg" for p in tests])
    sim, test_sim = everything[:len(ids), :len(ids)], everything[len(ids):, :len(ids)]
    if "--show" in sys.argv:
        show(ids, sim)
    # 비슷한 사진을 한 묶음으로 잇는다
    group = list(range(len(ids)))
    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(sim >= SAME, 1))):
        group[root(j)] = root(i)
    scenes = {}
    for i, pid in enumerate(ids):
        scenes.setdefault(root(i), []).append(pid)

    index = {pid: i for i, pid in enumerate(ids)}
    game = [index[p] for p in PICKS]
    banned = {ids[i] for i in np.flatnonzero((sim[game] >= SAME).any(0))} | set(EXTRA_SIMILAR)
    banned -= set(PICKS)
    order = sorted(scenes.values(), key=lambda s: s[0])
    random.Random(0).shuffle(order)
    total = len(ids) - len(PICKS) - len(banned)
    train, val = [], []
    for scene in order:
        scene = [p for p in scene if p not in banned and p not in PICKS]
        # 큰 묶음 하나가 검증용을 다 채우지 않게 한다
        fits = len(val) + len(scene) <= VAL_SHARE * total and len(scene) <= 10
        (val if fits else train).extend(scene)
    split = dict(game=list(PICKS), excluded=sorted(banned), val=sorted(val), train=sorted(train))
    parts = [set(v) for v in split.values()]
    assert sum(map(len, parts)) == len(set().union(*parts)) == len(ids)
    t, v = ([index[p] for p in split[k]] for k in ("train", "val"))
    assert sim[np.ix_(t, v)].max() < SAME and sim[np.ix_(t, game)].max() < SAME
    # 시험용 사진 중 학습·검증 사진과 같은 장면은 따로 적어 점수를 나눠 볼 수 있게 한다
    leaked = (test_sim[:, t + v] >= SAME).any(1)
    split["test_similar"] = [p for p, bad in zip(tests, leaked) if bad]
    split["test_clean"] = [p for p, bad in zip(tests, leaked) if not bad]
    (HERE / "split.json").write_text(json.dumps(split, indent=0), encoding="utf-8")
    print({k: len(v) for k, v in split.items()}, "학습 묶음 합계", len(ids))
    print("장면 묶음", len(scenes), "가장 큰 묶음", max(map(len, scenes.values())))
    print("뺀 사진", split["excluded"])


if __name__ == "__main__":
    main()
