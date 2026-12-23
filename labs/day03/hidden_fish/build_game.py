"""숨은 물고기 찾기 게임을 파일 하나(game.html)로 만든다.

실행: python build_game.py   → game.html을 더블클릭해 연다.
사진이 들어 있으므로 game.html은 공개 저장소에 올리지 않는다.

AI 학습(train_fish.py)이 끝나면 ai_masks 폴더와 ai_points.csv를 이 폴더에 두고 다시 실행한다.
AI도 사람처럼 한 번 클릭한 것으로 채점해 ai_results.csv에 적는다.
"""
import base64
import csv
import io
import json

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from find_hidden import FISH, HERE, PICKS, load

# 정답에 표시되지 않은 물고기가 더 보여 채점이 공정하지 않은 사진
UNFAIR = {"f_r_1632_", "f_r_1900_"}
TOLERANCE = 0.03     # 물고기에서 화면 너비의 3% 안쪽까지 정답으로 본다
SPECK = 0.0003       # 이보다 작은 점은 표시 오류로 보고 지운다


def data_uri(array, kind, **options):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, kind, **options)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def zones(fish):
    """물고기=255, 허용 범위=128, 나머지=0"""
    labels, _ = ndi.label(fish)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= SPECK * fish.size
    keep[0] = False
    fish = keep[labels]
    near = ndi.distance_transform_edt(~fish) <= TOLERANCE * fish.shape[1]
    return np.where(fish, 255, np.where(near, 128, 0)).astype(np.uint8)


def main():
    items, results = [], []
    points = {}
    if (HERE / "ai_points.csv").is_file():
        with open(HERE / "ai_points.csv", encoding="utf-8-sig") as f:
            points = {r["id"]: r for r in csv.DictReader(f)}
    for pid in PICKS:
        if pid in UNFAIR:
            continue
        rgb, mask = load(pid)
        zone = zones(mask == FISH)
        item = dict(id=pid, w=rgb.shape[1], h=rgb.shape[0],
                    photo=data_uri(rgb, "JPEG", quality=90), zone=data_uri(zone, "PNG"),
                    chance=round(float((zone > 0).mean()), 4), ai=None)
        ai = HERE / "ai_masks" / f"{pid}.png"
        if ai.is_file():
            guess = Image.open(ai).convert("L").resize((item["w"], item["h"]), Image.NEAREST)
            item["ai"] = data_uri(np.where(np.asarray(guess) > 127, 255, 0).astype(np.uint8), "PNG")
        if pid in points:
            p = points[pid]
            x, y = int(float(p["x_ratio"]) * item["w"]), int(float(p["y_ratio"]) * item["h"])
            results.append([pid, int(zone[y, x] > 0), int(zone[y, x] == 255), x, y, p["iou"]])
        items.append(item)
    page = (HERE / "game_template.html").read_text(encoding="utf-8")
    assert page.count("/*ITEMS*/[]") == 1
    page = page.replace("/*ITEMS*/[]", json.dumps(items))
    (HERE / "game.html").write_text(page, encoding="utf-8")
    print(f"game.html: {len(items)}문제, {len(page) / 1e6:.1f}MB, "
          f"AI 답 {sum(i['ai'] is not None for i in items)}장")
    if results:
        with open(HERE / "ai_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["id", "hit", "exact", "x", "y", "iou"], *results])
        print(f"AI가 찾은 물고기 {sum(r[1] for r in results)} / {len(results)}")
    print(f"아무 데나 찍어도 맞을 확률 평균 {100 * np.mean([i['chance'] for i in items]):.1f}%")


if __name__ == "__main__":
    main()
