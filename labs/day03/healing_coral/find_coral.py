"""SUIM 마스크 5번(산호·무척추동물)에서 모양이 뚜렷한 덩어리 후보를 찾아 한 장에 모은다."""
import io, json, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).parent
ZIP = HERE.parent / "SUIM.zip"
OUT = HERE / "work"

def main():
    OUT.mkdir(exist_ok=True)
    found = []
    with zipfile.ZipFile(ZIP) as z:
        names = [n for n in z.namelist() if n.startswith("SUIM/train_val/masks/") and n.endswith(".bmp")]
        for n in names:
            m = np.array(Image.open(io.BytesIO(z.read(n))))
            h, w = m.shape
            lab, k = ndi.label(m == 5)
            for i, s in enumerate(ndi.find_objects(lab), 1):
                y, x = s
                area = int((lab[s] == i).sum())
                hh, ww = y.stop - y.start, x.stop - x.start
                if area < 6000 or area > .45 * h * w: continue
                if y.start < 3 or x.start < 3 or y.stop > h - 3 or x.stop > w - 3: continue
                if max(hh, ww) / min(hh, ww) > 1.8: continue
                img = np.array(Image.open(io.BytesIO(z.read(n.replace("masks", "images").replace(".bmp", ".jpg")))).convert("RGB")).astype(float)
                if img.shape[:2] != m.shape: continue
                g = lab == i
                ring = ndi.binary_dilation(g, iterations=15) & ~g
                contrast = np.linalg.norm(img[g].mean(0) - img[ring].mean(0))
                sat = (img[g].max(1) - img[g].min(1)).mean()
                found.append(dict(name=Path(n).stem, label=i, area=area, box=[y.start, y.stop, x.start, x.stop],
                                  score=float(contrast + .5 * sat)))
        found.sort(key=lambda d: -d["score"])
        print("후보", len(found))
        found = found[:60]
        C = 170
        sheet = Image.new("RGB", (10 * C, 6 * (C + 14)), "white")
        d = ImageDraw.Draw(sheet)
        for j, f in enumerate(found):
            n = f"SUIM/train_val/masks/{f['name']}.bmp"
            m = np.array(Image.open(io.BytesIO(z.read(n))))
            img = np.array(Image.open(io.BytesIO(z.read(n.replace("masks", "images").replace(".bmp", ".jpg")))).convert("RGB"))
            g = ndi.label(m == 5)[0] == f["label"]
            img = np.where(g[..., None], img, 255).astype(np.uint8)
            y0, y1, x0, x1 = f["box"]
            t = Image.fromarray(img[y0:y1, x0:x1]); t.thumbnail((C - 6, C - 6))
            px, py = j % 10 * C, j // 10 * (C + 14)
            sheet.paste(t, (px, py + 14)); d.text((px, py), f"{j} {f['name']}", fill="black")
    sheet.save(OUT / "candidates.png")
    (OUT / "candidates.json").write_text(json.dumps(found, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
