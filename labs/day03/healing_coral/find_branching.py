"""가장자리에 닿은 것까지 포함해, 가지가 많고 색이 선명한 마스크 5 덩어리를 더 넓게 찾는다(디자인 후보용)."""
import io, json, zipfile
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from find_coral import ZIP, OUT

found = []
with zipfile.ZipFile(ZIP) as z:
    read = lambda n: np.array(Image.open(io.BytesIO(z.read(n))))
    for n in (n for n in z.namelist() if "/masks/" in n and n.endswith(".bmp")):
        m = read(n); h, w = m.shape; lab, k = ndi.label(m == 5); img = None
        for i, s in enumerate(ndi.find_objects(lab), 1):
            g = lab[s] == i; area = int(g.sum()); hh, ww = g.shape
            if area < 5000 or area > .5 * h * w or max(hh, ww) / min(hh, ww) > 2: continue
            y, x = s; touch = (y.start < 2) + (x.start < 2) + (x.stop > w - 2)      # 아래쪽은 바닥이라 닿아도 괜찮다
            if touch: continue
            if img is None: img = np.array(Image.open(io.BytesIO(z.read(n.replace("masks", "images").replace(".bmp", ".jpg")))).convert("RGB"))
            if img.shape[:2] != m.shape: break
            edge = (g & ~ndi.binary_erosion(g)).sum(); jag = edge / np.sqrt(area)      # 가지가 많을수록 둘레가 길다
            px = img[s][g].astype(float); sat = (px.max(1) - px.min(1)).mean()
            found.append(dict(name=n[:-4].split("/")[-1], file=n, label=i, area=area, box=[y.start, y.stop, x.start, x.stop], jag=float(jag), sat=float(sat), score=float(jag * 12 + sat)))
    found.sort(key=lambda d: -d["score"]); print("후보", len(found)); found = found[:70]
    C = 170; sheet = Image.new("RGB", (10 * C, 7 * (C + 14)), "#06202b"); d = ImageDraw.Draw(sheet)
    for j, f in enumerate(found):
        g = ndi.label(read(f["file"]) == 5)[0] == f["label"]
        img = np.array(Image.open(io.BytesIO(z.read(f["file"].replace("masks", "images").replace(".bmp", ".jpg")))).convert("RGB"))
        y0, y1, x0, x1 = f["box"]; t = Image.fromarray(np.dstack([img, g * 255]).astype(np.uint8)[y0:y1, x0:x1], "RGBA"); t.thumbnail((C - 6, C - 6))
        p = (j % 10 * C, j // 10 * (C + 14)); sheet.paste(t, (p[0], p[1] + 14), t); d.text(p, f"{j} {f['name']}", fill="white")
sheet.save(OUT / "branching.png"); (OUT / "branching.json").write_text(json.dumps(found), encoding="utf-8")
