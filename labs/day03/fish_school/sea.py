"""SUIM.zip에서 무대 사진 1장과 물고기 캐릭터를 꺼내 바다를 준비한다. (압축은 풀지 않는다)"""
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ZIP = HERE.parent / "SUIM.zip"
CACHE = HERE / "cache" / "sea.npz"

STAGE = "f_r_1667_"
OBSTACLE = (5, 7)  # 5 산호·무척추동물, 7 해저·암석
FISH = 6           # 6 어류·척추동물
# (사진 이름, 마스크에서 몇 번째 덩어리인지, 사진 속 물고기가 보는 방향)
CHARACTERS = [
    ("f_r_856_", 3, "right"),
    ("f_r_1837_", 3, "left"),
    ("f_r_1320_", 1, "left"),
    ("f_r_1766_", 18, "left"),
    ("f_r_605_", 3, "left"),
]
SPRITE_W, SPRITE_H = 128, 80


def _read(z, name):
    base = "SUIM/train_val/"
    photo = Image.open(io.BytesIO(z.read(f"{base}images/{name}.jpg"))).convert("RGB")
    mask = np.array(Image.open(io.BytesIO(z.read(f"{base}masks/{name}.bmp"))))
    return photo, mask


def _cut_fish(z, name, number, facing):
    """마스크 6번 덩어리 하나를 오려 오른쪽을 보는 투명 배경 그림으로 만든다."""
    from scipy import ndimage
    photo, mask = _read(z, name)
    label, _ = ndimage.label(mask == FISH)
    alpha = ndimage.binary_erosion(label == number)  # 가장자리 물빛을 1픽셀 깎는다
    ys, xs = np.nonzero(alpha)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    a = Image.fromarray((alpha * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.7))
    fish = photo.copy()
    fish.putalpha(a)
    fish = fish.crop(box)
    if facing == "left":
        fish = fish.transpose(Image.FLIP_LEFT_RIGHT)
    k = min(SPRITE_W / fish.width, SPRITE_H / fish.height)
    fish = fish.resize((round(fish.width * k), round(fish.height * k)), Image.LANCZOS)
    out = Image.new("RGBA", (SPRITE_W, SPRITE_H))
    out.paste(fish, ((SPRITE_W - fish.width) // 2, (SPRITE_H - fish.height) // 2))
    return np.array(out)


def build():
    from scipy import ndimage          # 서버는 만들어 둔 cache/sea.npz만 읽으므로 scipy가 없어도 된다
    with zipfile.ZipFile(ZIP) as z:
        photo, mask = _read(z, STAGE)
        sprites = np.stack([_cut_fish(z, *c) for c in CHARACTERS])
    # 이어진 물 가운데 가장 큰 곳만 헤엄칠 수 있다. 산호 틈의 작은 물웅덩이는 막는다.
    # 폭이 7픽셀도 안 되는 가는 틈도 막는다(마스크 가장자리의 부스러기).
    open_water = ndimage.binary_opening(~np.isin(mask, OBSTACLE), np.ones((7, 7)))
    label, _ = ndimage.label(open_water)
    water = label == np.bincount(label.ravel())[1:].argmax() + 1
    # 벽까지의 거리. 사진 바깥도 벽으로 친다.
    dist = ndimage.distance_transform_edt(np.pad(water, 1))[1:-1, 1:-1].astype("float32")
    smooth = ndimage.gaussian_filter(dist, 2.0)
    gy, gx = np.gradient(smooth)
    away = np.stack([gx, gy], -1)
    away /= np.linalg.norm(away, axis=-1, keepdims=True) + 1e-6
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, photo=np.array(photo), water=water, dist=dist,
                        away=away.astype("float32"), sprites=sprites)


def load():
    if not CACHE.exists():
        build()
    with np.load(CACHE) as d:
        return {k: d[k] for k in d.files}
