"""SUIM 학습용 사진에서 주변과 비슷해 찾기 어려운 물고기(범주 6)를 고른다.

점수로 후보를 줄 세운 뒤, 눈으로 확인해 PICKS에 적은 20장을 최종으로 쓴다.

물고기 덩어리마다 바로 바깥 테두리와 다섯 가지 차이를 잰다.
  color  평균 색 차이 (Lab 거리)
  hist   색·밝기 분포 차이 (0=같음, 1=완전히 다름)
  odd    주변에는 거의 없는 색을 가진 픽셀의 비율 (줄무늬 등)
  texture 무늬의 거친 정도 차이
  edge   윤곽선의 또렷함 (주변의 평소 변화량과 비교)
차이마다 전체 사진 중 순위(0~1)를 매겨 평균한다. visible이 낮을수록 잘 숨었다.
한 사진에 여러 마리면 가장 눈에 띄는 덩어리의 값을 쓴다.

실행: python find_hidden.py   (SUIM.zip은 위 폴더에 둔다)
"""
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "SUIM.zip"
FISH = 6
MIN_SHARE, MAX_SHARE = 0.005, 0.15   # 물고기 전체가 화면에서 차지하는 비율
MIN_BLOB = 0.002                     # 이보다 작은 덩어리는 재지 않는다
WIDTH = 640
MAX_BLOBS = 3                        # 떼로 나온 사진은 숨은그림찾기에 맞지 않아 뺀다
METRICS = ["color", "hist", "odd", "texture", "edge"]
# 점수 상위 80장을 눈으로 보고 고른 20장. 비우면 점수 순 20장과 후보 80장 그림을 만든다.
# 뺀 것: 거북·고래, 물고기가 아닌 동물, 정답에 표시되지 않은 물고기가 보이는 사진, 뻔히 보이는 사진
PICKS = [f"f_r_{n}_" for n in (1360, 1047, 1851, 903, 2033, 650, 919, 1632, 1900, 340,
                               1210, 1744, 775, 1731, 1023, 1098, 631, 499, 1488, 1733)]

_zip = None


def read(name):
    global _zip
    if _zip is None:
        _zip = ZipFile(ARCHIVE)
    return Image.open(io.BytesIO(_zip.read(name)))


def load(pid):
    photo = read(f"SUIM/train_val/images/{pid}.jpg").convert("RGB")
    mask = read(f"SUIM/train_val/masks/{pid}.bmp")
    size = (WIDTH, round(photo.height * WIDTH / photo.width))
    return (np.asarray(photo.resize(size, Image.BILINEAR)),
            np.asarray(mask.resize(size, Image.NEAREST)))


def to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], -1)


def hellinger(a, b):
    out = []
    for ch, (lo, hi) in enumerate([(0, 100), (-60, 60), (-60, 60)]):
        p, q = (np.histogram(np.clip(v[:, ch], lo, hi), 30, (lo, hi))[0] for v in (a, b))
        out.append(np.sqrt(max(0, 1 - np.sqrt(p / p.sum() * q / q.sum()).sum())))
    return float(np.mean(out))


def odd_share(a, b):
    """a의 픽셀 중 b에서 드문(0.5% 미만) 색 칸에 들어가는 비율"""
    lo, step = np.array([0, -80, -80]), np.array([10, 10, 10])
    def cube(v):
        i = np.clip((v - lo) // step, 0, 15).astype(int)
        return i[:, 0] * 256 + i[:, 1] * 16 + i[:, 2]
    common = np.bincount(cube(b), minlength=4096) / len(b)
    return float((common[cube(a)] < 0.005).mean())


def measure(pid):
    rgb, mask = load(pid)
    fish = mask == FISH
    share = float(fish.mean())
    if not MIN_SHARE <= share <= MAX_SHARE:
        return None
    lab = to_lab(rgb)
    smooth = ndi.gaussian_filter(lab, (1, 1, 0))
    grad = np.sqrt(sum(ndi.sobel(smooth[..., c], a) ** 2 for c in range(3) for a in (0, 1)))
    labels, n = ndi.label(fish)
    sizes = np.bincount(labels.ravel())
    if (sizes[1:] >= 0.0003 * fish.size).sum() > MAX_BLOBS:
        return None
    blobs = []
    for k in range(1, n + 1):
        if sizes[k] < MIN_BLOB * fish.size:
            continue
        blob = labels == k
        # 정답 그림의 경계가 조금 어긋날 수 있어 경계 2픽셀은 양쪽에서 뺀다
        inner = ndi.binary_erosion(blob, iterations=2)
        ring = ndi.binary_dilation(blob, iterations=18) & ~ndi.binary_dilation(blob, iterations=2) & ~fish
        if inner.sum() < 100 or ring.sum() < 100:
            continue
        border = ndi.binary_dilation(blob, iterations=2) & ~inner
        a, b = lab[inner], lab[ring]
        blobs.append((float(np.linalg.norm(a.mean(0) - b.mean(0))), hellinger(a, b), odd_share(a, b),
                      float(abs(np.log((grad[inner].mean() + 1) / (grad[ring].mean() + 1)))),
                      float(grad[border].mean() / (grad[ring].mean() + 1))))
    if not blobs:
        return None
    thumb = np.asarray(Image.fromarray(rgb).convert("L").resize((16, 12))).astype(float).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return dict(id=pid, share=share, blobs=blobs, thumb=thumb)


def outline(pid, show):
    rgb, mask = load(pid)
    out = rgb.copy()
    if show:
        fish = mask == FISH
        out[ndi.binary_dilation(fish, iterations=4) & ~ndi.binary_dilation(fish, iterations=1)] = (255, 230, 0)
    return Image.fromarray(out)


def sheet(ids, show, path, cols=4, w=400, h=300):
    rows = -(-len(ids) // cols)
    page = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
    draw = ImageDraw.Draw(page)
    for i, pid in enumerate(ids):
        im = outline(pid, show)
        im.thumbnail((w - 6, h))
        x, y = i % cols * w, i // cols * (h + 22)
        page.paste(im, (x + 3, y + 20))
        draw.text((x + 5, y + 4), f"{i + 1:02d}  {pid}", fill="black")
    page.save(path, quality=90)


def main():
    with ZipFile(ARCHIVE) as z:
        ids = sorted(Path(n).stem for n in z.namelist()
                     if n.startswith("SUIM/train_val/masks/") and n.endswith(".bmp"))
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = [r for r in pool.map(measure, ids, chunksize=16) if r]
    # 덩어리 전체에서 순위를 매긴 뒤 사진마다 가장 눈에 띄는 덩어리를 고른다
    owner = np.concatenate([[i] * len(r["blobs"]) for i, r in enumerate(rows)])
    values = np.array([b for r in rows for b in r["blobs"]])
    ranks = values.argsort(0).argsort(0) / (len(values) - 1)
    total = ranks.mean(1)
    for i, r in enumerate(rows):
        mine = np.flatnonzero(owner == i)
        best = mine[total[mine].argmax()]
        r["visible"] = float(total[best])
        r.update(zip(METRICS, values[best]))
    rows.sort(key=lambda r: r["visible"])

    distinct = []
    for r in rows:
        # 같은 장면을 연속으로 찍은 사진은 한 장만 남긴다
        if all((r["thumb"] * p["thumb"]).mean() < 0.9 for p in distinct):
            distinct.append(r)
    picked = [r for r in rows if r["id"] in PICKS] if PICKS else distinct[:20]
    if PICKS and len(picked) != len(PICKS):
        raise ValueError(f"점수가 없는 사진: {set(PICKS) - {r['id'] for r in picked}}")
    chosen = [r["id"] for r in picked]
    with open(HERE / "scores.csv", "w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["rank", "id", "picked", "visible", "fish_percent", "fish_blobs", *METRICS])
        for i, r in enumerate(rows, 1):
            out.writerow([i, r["id"], chosen.index(r["id"]) + 1 if r["id"] in chosen else "",
                          round(r["visible"], 4), round(100 * r["share"], 2), len(r["blobs"]),
                          *(round(r[m], 3) for m in METRICS)])
    sheet(chosen, False, HERE / "quiz.jpg")
    sheet(chosen, True, HERE / "answer.jpg")
    folder = HERE / "photos"
    folder.mkdir(exist_ok=True)
    for i, pid in enumerate(chosen, 1):
        read(f"SUIM/train_val/images/{pid}.jpg").convert("RGB").save(folder / f"{i:02d}_{pid}.jpg", quality=95)
        outline(pid, True).save(folder / f"{i:02d}_{pid}answer.jpg", quality=92)
    if not PICKS:  # 고르기 전에만 후보 80장을 그린다
        pool80 = [r["id"] for r in distinct[:80]]
        for k in range(0, 80, 20):
            sheet(pool80[k:k + 20], True, HERE / f"candidates_{k // 20 + 1}.jpg")
    print("점수를 매긴 사진", len(rows), "/ 물고기 덩어리", len(values))
    for i, r in enumerate(picked, 1):
        print(i, r["id"], f"visible={r['visible']:.3f} fish={100 * r['share']:.1f}%",
              *(f"{m}={r[m]:.2f}" for m in METRICS))


if __name__ == "__main__":
    main()
