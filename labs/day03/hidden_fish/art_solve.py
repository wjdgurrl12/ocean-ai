"""실제 수중 사진으로 학습한 물고기 AI(fish_model.pt)가 만화풍 숨은그림을 푼다.

실행: python art_solve.py --art art_v3            → art_v3/ai_art_results.csv 저장
      python art_solve.py --art art_trial --no-save → 화면에만 출력

푸는 방법은 실제 사진 때와 같다(train_fish.py). 그림을 640x480으로 줄여 보고, 주변까지 물고기라고
믿는 정도가 가장 높은 한 점을 한 번만 찍는다. 정답 규칙은 게임과 같다(물고기에서 너비 3% 안쪽).
물고기를 지운 같은 바다(*_sea.png)도 풀게 해서, 물고기를 보고 찍은 것인지 비교한다.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from build_art_game import zones
from train_fish import H, HERE, W, Runner, build, pick_device, score


def load_runner():
    device = pick_device()
    saved = torch.load(HERE / "fish_model.pt", map_location="cpu", weights_only=True)
    model = build(False)
    model.load_state_dict(saved["model"])
    print("모델: 가장 좋았던 에폭", saved["epoch"])
    return Runner(model.to(device), device, 2)


def read(paths):
    return torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((W, H), Image.BILINEAR))).permute(2, 0, 1)
                        for p in paths])


def click(prob):
    """(x, y, 확신) 640x480 기준"""
    near = F.avg_pool2d(prob[None], 21, stride=1, padding=10, count_include_pad=False)[0, 0]
    k = int(near.argmax())
    return k % W, k // W, float(near.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", type=Path, required=True)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    folder = a.art if a.art.is_dir() else HERE / a.art
    names = [p.name.removesuffix("_puzzle.png") for p in sorted(folder.glob("*_puzzle.png"))]
    if not names:
        raise SystemExit(f"그림이 없습니다: {folder}")
    runner = load_runner()
    prob = runner.predict(read([folder / f"{n}_puzzle.png" for n in names]))
    empty = runner.predict(read([folder / f"{n}_sea.png" for n in names]))
    rows, moved = [], 0
    print("id | 결과 | 찍은 곳 | 확신 | IoU | 물고기 자리의 확률(있을 때/지웠을 때) | 지운 그림에서 찍은 곳")
    for i, name in enumerate(names):
        path = folder / f"{name}_visible.png"
        shape = Image.open(path if path.is_file() else folder / f"{name}_mask.png").convert("L")
        zone = zones(np.asarray(shape) > 127)
        h, w = zone.shape
        small = torch.from_numpy(np.asarray(shape.resize((W, H), Image.NEAREST)) > 127)[None]
        x, y, sure = click(prob[i])
        ex, ey, _ = click(empty[i])
        px, py = int((x + 0.5) / W * w), int((y + 0.5) / H * h)
        qx, qy = int((ex + 0.5) / W * w), int((ey + 0.5) / H * h)
        value = zone[py, px]
        level = name.split("_")[1]
        rows.append([name, level, int(value > 0), px, py, round(sure, 4)])
        moved += np.hypot(px - qx, py - qy) > 0.03 * w
        print(f"{name} | {'정확' if value == 255 else '근처' if value else '놓침'} | {px},{py} | {sure:.3f} | "
              f"{score(prob[i:i + 1], small[None])['iou']:.3f} | {float(prob[i][small].mean()):.3f}/{float(empty[i][small].mean()):.3f} | {qx},{qy}")
    # 아무 데나 한 번 찍을 때 맞을 확률
    chance = np.mean([(zones(np.asarray(Image.open(p).convert("L")) > 127) > 0).mean()
                      for p in (folder / f"{n}_{'visible' if (folder / f'{n}_visible.png').is_file() else 'mask'}.png" for n in names)])
    print(f"정답 {sum(r[2] for r in rows)} / {len(rows)} | 아무 데나 찍어 맞을 확률 {100 * chance:.1f}% | 물고기를 지우면 찍는 곳이 바뀐 그림 {moved}장")
    if not a.no_save:
        with open(folder / "ai_art_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["id", "level", "hit", "x", "y", "confidence"], *rows])
        print("저장:", folder.name + "/ai_art_results.csv")


if __name__ == "__main__":
    main()
