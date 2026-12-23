"""만화풍 바닷속에 물고기를 숨긴 그림 10장을 시험으로 만든다.

순서: SUIM 정답 그림의 산호·바위 배치로 밑그림 → AI가 물고기 없는 바다를 그림
      → 우리가 정한 자리에 물고기 밑그림 → AI가 그 자리만 다시 그림
물고기 자리를 우리가 정하므로 그림마다 정답이 있다. 수업 사진은 쓰지 않고 배치만 쓴다.

서버: CUDA_VISIBLE_DEVICES=3 python art_trial.py
PC:   python art_trial.py --dry      (AI 없이 밑그림과 정답 위치만 확인)
결과: art_trial/puzzles.jpg, answers.jpg, 장마다 *_sea.png, *_puzzle.png, *_answer.png
"""
import argparse
import colorsys
import io
import json
import math
import os
import platform
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "SUIM.zip"
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
W, H = 1152, 896
LEVELS = ["easy"] * 4 + ["normal"] * 3 + ["hard"] * 3
# 물고기 색을 주변과 얼마나 다르게 할지 (1=완전히 다른 색, 0=주변 색 그대로)
CONTRAST = {"easy": 0.9, "normal": 0.4, "hard": 0.12}

STYLE = "hand-painted 2D animation background art, clean shapes, soft light, rich detail"
SEA = f"underwater coral reef with rocks and seaweed, empty scene, {STYLE}"
SEA_NOT = "fish, animal, turtle, diver, person, text, watermark, signature, photo, 3d render, blurry"
FISH = {
    "easy": f"one colorful cartoon fish, side view, clear eye and fins, coral reef, {STYLE}",
    "normal": f"one cartoon fish, side view, eye and fins, colors similar to the coral around it, {STYLE}",
    "hard": f"one camouflaged cartoon fish, side view, small eye, skin pattern matching the coral around it, {STYLE}",
}
FISH_NOT = "many fish, person, text, watermark, photo, 3d render, blurry, deformed"


def drop_floating(m):
    """물에 떠 있는 작은 조각을 지운다. 남겨 두면 AI가 물고기로 그릴 수 있다."""
    small = np.asarray(Image.fromarray(m).resize((96, 72), Image.NEAREST)).copy()
    seen = small == 0
    for start in zip(*np.nonzero(~seen)):
        if seen[start]:
            continue
        seen[start], part, todo = True, [start], [start]
        while todo:
            y, x = todo.pop()
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= q[0] < 72 and 0 <= q[1] < 96 and not seen[q]:
                    seen[q] = True
                    part.append(q)
                    todo.append(q)
        if len(part) < 0.05 * small.size:
            small[tuple(zip(*part))] = 0
    keep = np.asarray(Image.fromarray(small).resize(m.shape[::-1], Image.NEAREST))
    return np.where(keep == 0, 0, m).astype(np.uint8)


def layouts(count, seed):
    """산호와 바위가 넉넉하고 물고기·사람이 거의 없는 배치를 고른다. 게임 사진은 쓰지 않는다."""
    ids = json.loads((HERE / "split.json").read_text(encoding="utf-8"))["train"]
    found = []
    with ZipFile(ARCHIVE) as z:
        for k in np.random.default_rng(seed).permutation(len(ids)):
            m = np.asarray(Image.open(io.BytesIO(z.read(f"SUIM/train_val/masks/{ids[k]}.bmp"))))
            share = np.bincount(m.ravel(), minlength=8) / m.size
            if share[[1, 4, 6]].sum() < 0.03 and 0.45 < share[[5, 7]].sum() < 0.88 and 0.08 < share[0] and share[5] > 0.2:
                m = drop_floating(np.where(np.isin(m, [1, 4, 6]), 5, m).astype(np.uint8))
                rows = np.arange(len(m))[:, None] * np.ones_like(m)
                if (m == 0).mean() < 0.05 or rows[m == 0].mean() > 0.4 * len(m):   # 물은 위쪽에 있어야 한다
                    continue
                found.append((ids[k], np.asarray(Image.fromarray(m).resize((W, H), Image.NEAREST))))
                if len(found) == count:
                    return found
    raise SystemExit("조건에 맞는 배치가 모자랍니다.")


def cloud(rng, cells):
    small = Image.fromarray((rng.random((cells * H // W + 1, cells)) * 255).astype(np.uint8))
    return np.asarray(small.resize((W, H), Image.BICUBIC), float)[..., None] / 255


def sea_sketch(layout, rng):
    """배치를 색 덩어리로 칠한 밑그림"""
    down = np.linspace(0, 1, H)[:, None, None]
    water = np.array([70, 175, 205]) * (1 - down) + np.array([20, 80, 130]) * down
    warm = [(214, 120, 104), (222, 160, 92), (178, 112, 160), (120, 150, 104), (196, 132, 128)]
    a, b = (np.array(warm[i], float) for i in rng.choice(len(warm), 2, replace=False))
    patch = np.clip((cloud(rng, 14) - 0.5) * 3 + 0.5, 0, 1)
    colors = {0: water, 2: np.array([70, 140, 80.]), 3: np.array([110, 92, 84.]),
              5: a * patch + b * (1 - patch), 7: np.array([150, 140, 128.])}
    out = np.zeros((H, W, 3))
    for k, color in colors.items():
        out = np.where((layout == k)[..., None], color, out)
    rough = 0.55 * cloud(rng, 40) + 0.45 * cloud(rng, 110)
    out *= np.where((layout == 0)[..., None], 1, 0.6 + 0.8 * rough)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))


def fish_shape(cx, cy, length, angle, flip):
    """옆모습 물고기: 몸, 꼬리, 등·배 지느러미. (모양, 눈 위치, 눈 크기)를 돌려준다."""
    def place(x, y):
        x, y = (-x if flip else x) * length, y * length
        c, s = math.cos(angle), math.sin(angle)
        return cx + x * c - y * s, cy + x * s + y * c
    body = [(0.40 * math.cos(t), 0.21 * math.sin(t) * (1 - 0.25 * math.cos(t + math.pi)))
            for t in np.linspace(0, 2 * math.pi, 60)]
    parts = [body, [(-0.30, -0.07), (-0.56, -0.20), (-0.49, 0), (-0.56, 0.20), (-0.30, 0.07)],
             [(0.12, -0.17), (-0.02, -0.31), (-0.24, -0.25), (-0.22, -0.10)],
             [(0.02, 0.17), (-0.10, 0.29), (-0.17, 0.12)]]
    shape = Image.new("L", (W, H))
    draw = ImageDraw.Draw(shape)
    for part in parts:
        draw.polygon([place(*p) for p in part], fill=255)
    return shape, place(0.26, -0.05), max(3, 0.026 * length)


def hide_spot(layout, rng):
    """산호나 바위 위, 가장자리가 아닌 자리를 고른다."""
    ground = np.isin(layout, [5, 7])
    for _ in range(500):
        length = rng.uniform(0.11, 0.16) * W
        cx, cy = rng.uniform(0.12, 0.88) * W, rng.uniform(0.14, 0.86) * H
        shape, eye, size = fish_shape(cx, cy, length, rng.uniform(-0.45, 0.45), rng.random() < 0.5)
        inside = np.asarray(shape) > 0
        if ground[inside].mean() > 0.95:
            return shape, eye, size, length
    raise SystemExit("물고기를 숨길 자리를 찾지 못했습니다.")


def fish_sketch(sea, shape, eye, size, length, contrast, rng):
    """주변 무늬를 빌려 온 몸에 색 차이를 더한 물고기 밑그림"""
    a = np.asarray(sea, float)
    inside = np.asarray(shape) > 0
    near = np.asarray(shape.filter(ImageFilter.MaxFilter(41))) > 0
    around = a[near & ~inside].mean(0)
    hue, light, sat = colorsys.rgb_to_hls(*(around / 255))
    other = np.array(colorsys.hls_to_rgb((hue + rng.uniform(0.35, 0.65)) % 1, 0.6 if light < 0.5 else 0.42, max(sat, 0.75))) * 255
    step = int(length * 0.7) * (1 if eye[0] < W / 2 else -1)
    borrowed = 0.5 * np.roll(a, -step, 1) + 0.5 * around
    body = other * contrast + borrowed * (1 - contrast)
    ys = np.nonzero(inside)[0]
    shade = 1.15 - 0.35 * (np.arange(H) - ys.min()) / max(np.ptp(ys), 1)      # 등은 밝고 배는 어둡게
    out = np.where(inside[..., None], body * shade[:, None, None], a)
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    x, y = eye
    draw.ellipse([x - size * 1.6, y - size * 1.6, x + size * 1.6, y + size * 1.6], fill=(235, 232, 215))
    draw.ellipse([x - size, y - size, x + size, y + size], fill=(20, 22, 28))
    return im


def outlined(im, shape):
    edge = ImageChops.subtract(shape.filter(ImageFilter.MaxFilter(13)), shape.filter(ImageFilter.MaxFilter(5)))
    out = im.copy()
    out.paste((255, 230, 0), mask=edge)
    return out


def sheet(images, names, path, cols=2):
    w, h = W * 2 // 3, H * 2 // 3
    page = Image.new("RGB", (cols * w, -(-len(images) // cols) * (h + 24)), "white")
    draw = ImageDraw.Draw(page)
    for i, (im, name) in enumerate(zip(images, names)):
        x, y = i % cols * w, i // cols * (h + 24)
        page.paste(im.resize((w - 6, h)), (x + 3, y + 22))
        draw.text((x + 6, y + 5), name, fill="black")
    page.save(path, quality=90)


class Painter:
    def __init__(self, steps):
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLInpaintPipeline
        if platform.system() == "Linux" and os.environ.get("CUDA_VISIBLE_DEVICES") not in {"1", "2", "3"}:
            raise SystemExit("배정받은 GPU 한 장을 정해 실행하세요. 예: CUDA_VISIBLE_DEVICES=3 python art_trial.py")
        if not torch.cuda.is_available():
            raise SystemExit("GPU를 찾지 못했습니다.")
        free = torch.cuda.mem_get_info()[0] / 2**30
        print(f"{torch.cuda.get_device_name()} | 빈 메모리 {free:.1f} GiB", flush=True)
        if free < 14:
            raise SystemExit("빈 메모리가 14 GiB보다 적습니다. 다른 GPU를 쓰거나 기다렸다가 실행하세요.")
        self.torch, self.steps = torch, steps
        self.sea_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            MODEL, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
        # 같은 모델을 함께 써서 메모리를 한 번만 쓴다
        self.fish_pipe = StableDiffusionXLInpaintPipeline(**self.sea_pipe.components)
        for pipe in (self.sea_pipe, self.fish_pipe):
            pipe.set_progress_bar_config(disable=True)

    def seed(self, n):
        return self.torch.Generator("cuda").manual_seed(n)

    def sea(self, sketch, n):
        return self.sea_pipe(prompt=SEA, negative_prompt=SEA_NOT, image=sketch, strength=0.82, guidance_scale=7,
                             num_inference_steps=self.steps, generator=self.seed(n)).images[0]

    def fish(self, sketch, area, level, strength, n):
        return self.fish_pipe(prompt=FISH[level], negative_prompt=FISH_NOT, image=sketch, mask_image=area,
                              width=1024, height=1024, padding_mask_crop=96, strength=strength, guidance_scale=7,
                              num_inference_steps=self.steps, generator=self.seed(n)).images[0]

    def peak(self):
        return self.torch.cuda.max_memory_reserved() / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="AI 없이 밑그림만 만든다")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--fish-strength", type=float, default=0.6, help="클수록 AI가 물고기를 자유롭게 다시 그린다")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "art_trial")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    painter = None if a.dry else Painter(a.steps)
    puzzles, answers, names, records = [], [], [], []
    for i, ((source, layout), level) in enumerate(zip(layouts(len(LEVELS), a.seed), LEVELS), 1):
        rng = np.random.default_rng([a.seed, i])
        began = time.perf_counter()
        sketch = sea_sketch(layout, rng)
        sea = painter.sea(sketch, a.seed * 1000 + i) if painter else sketch
        shape, eye, size, length = hide_spot(layout, rng)
        rough = fish_sketch(sea, shape, eye, size, length, CONTRAST[level], rng)
        area = shape.filter(ImageFilter.MaxFilter(9))
        puzzle = painter.fish(rough, area, level, a.fish_strength, a.seed * 1000 + 500 + i) if painter else rough
        puzzle = puzzle.convert("RGB")
        assert puzzle.size == sea.size == (W, H)
        # 물고기 자리 바깥은 바다 그림 그대로여야 정답을 믿을 수 있다
        gap = np.abs(np.asarray(puzzle, int) - np.asarray(sea.convert("RGB"), int)).mean(2)
        far = np.asarray(area.filter(ImageFilter.MaxFilter(15))) == 0
        inside = np.asarray(shape) > 0
        name = f"{i:02d}_{level}"
        answer = outlined(puzzle, shape)
        sea.save(a.out / f"{name}_sea.png")
        puzzle.save(a.out / f"{name}_puzzle.png")
        answer.save(a.out / f"{name}_answer.png")
        shape.save(a.out / f"{name}_mask.png")
        puzzles.append(puzzle)
        answers.append(answer)
        names.append(name)
        records.append(dict(name=name, level=level, layout=source, fish_percent=round(float(100 * inside.mean()), 2),
                            changed_inside=round(float(gap[inside].mean()), 1), changed_outside=round(float(gap[far].mean()), 2),
                            seconds=round(time.perf_counter() - began, 1)))
        print(records[-1], flush=True)
    sheet(puzzles, [n[:2] for n in names], a.out / "puzzles.jpg")
    sheet(answers, names, a.out / "answers.jpg")
    (a.out / "info.json").write_text(json.dumps(dict(model=MODEL, steps=a.steps, fish_strength=a.fish_strength,
                                                     seed=a.seed, items=records), indent=1), encoding="utf-8")
    print("완료:", a.out / "puzzles.jpg", f"| GPU 최고 {painter.peak():.1f} GiB" if painter else "| 밑그림만")


if __name__ == "__main__":
    main()
