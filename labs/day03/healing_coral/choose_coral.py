"""산호 후보 4개를 칸 수(72, 96)와 색(원본, 선명하게)별로 비교하는 그림과 화면 시안을 work/에 만든다."""
import base64, io, json, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from find_coral import HERE, ZIP, OUT

PICKS = [("f_r_602_", "붉은 부채산호"), ("f_r_173_", "붉은 연산호"), ("f_r_1041_", "회초리 산호"), ("n_l_24_", "가지 산호 (지금 것)")]

def vivid(rgb, a):
    """색조는 그대로 두고 밝기 폭과 채도만 키운다."""
    m = a > .5; y = rgb @ [.299, .587, .114]; lo, hi = np.percentile(y[m], [2, 98])
    y2 = np.clip((y - lo) / (hi - lo), 0, 1) * .85 + .1
    return np.clip(y2[..., None] + (rgb - y[..., None]) * (y2 / np.maximum(y, .03)).clip(.6, 2.2)[..., None] * 1.3, 0, 1)

def load(name):
    f = next(d for d in json.loads((OUT / "branching.json").read_text(encoding="utf-8")) if d["name"] == name)
    with zipfile.ZipFile(ZIP) as z:
        m = np.array(Image.open(io.BytesIO(z.read(f["file"]))))
        img = np.array(Image.open(io.BytesIO(z.read(f["file"].replace("masks", "images").replace(".bmp", ".jpg")))).convert("RGB")) / 255.
    y0, y1, x0, x1 = f["box"]; a = (ndi.label(m == 5)[0] == f["label"])[y0:y1, x0:x1].astype(float)
    return img[y0:y1, x0:x1], a

def shrink(rgb, a, size):
    s = max(a.shape); pad = np.zeros((s, s, 4)); oy, ox = (s - a.shape[0]) // 2, (s - a.shape[1]) // 2
    pad[oy:oy + a.shape[0], ox:ox + a.shape[1]] = np.dstack([rgb * a[..., None], a])
    t = np.dstack([np.array(Image.fromarray(pad[..., c].astype(np.float32)).resize((size, size), Image.BOX)) for c in range(4)])
    t[..., :3] = np.where(t[..., 3:] > 0, t[..., :3] / np.maximum(t[..., 3:], 1e-6), 0)
    return (t.clip(0, 1) * 255).round().astype(np.uint8)

def main():
    font = lambda s: ImageFont.truetype("malgunbd.ttf", s)
    C, L = 380, 60; W = Image.new("RGB", (C * 4 + 50, (C + 50) * len(PICKS) + L), "#06283d"); d = ImageDraw.Draw(W); data = []
    for i, t in enumerate(("사진에서 오린 원본", "72칸, 원래 색", "96칸, 원래 색", "96칸, 선명하게")): d.text((25 + i * C, 16), t, font=font(22), fill="#d5eef5")
    for r, (name, label) in enumerate(PICKS):
        rgb, a = load(name); v = vivid(rgb, a); y = L + r * (C + 50)
        d.text((25, y), f"{'ABCD'[r]}. {label}", font=font(24), fill="white")
        big = Image.fromarray((np.dstack([rgb, a]) * 255).astype(np.uint8), "RGBA"); big.thumbnail((C - 20, C - 20)); W.paste(big, (25 + (C - 20 - big.width) // 2, y + 40 + (C - 20 - big.height) // 2), big)
        tiles = {f"{s}{k}": shrink(c, a, s) for s in (72, 96) for k, c in (("raw", rgb), ("vivid", v))}
        for i, k in enumerate(("72raw", "96raw", "96vivid"), 1):
            im = Image.fromarray(tiles[k], "RGBA").resize((C - 20,) * 2, Image.NEAREST); W.paste(im, (25 + i * C, y + 40), im)
        al = tiles["96raw"][..., 3] / 255; lab, n = ndi.label(al > .1, np.ones((3, 3))); big1 = np.bincount(lab.ravel())[1:].max() / (al > .1).sum()
        print(label, "사진 크기", a.shape, "96칸에서 산호 칸", int((al > .1).sum()), f"한 덩어리 비율 {big1:.3f}")
        data.append(dict(id="ABCD"[r], name=label, tiles={k: base64.b64encode(t.tobytes()).decode() for k, t in tiles.items()}))
    W.save(OUT / "coral_choices.png")
    f = HERE / "design_template.html"
    if f.exists(): (OUT / "choose.html").write_text(f.read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")

if __name__ == "__main__":
    main()
