"""AI가 그린 바닷속 그림에서 물고기를 찾는 게임을 파일 하나(_art_game.html)로 만든다.

실행: python build_art_game.py                  → art_trial 폴더의 그림으로 만든다.
      python build_art_game.py --art art_v2     → 다른 폴더의 그림으로 다시 만든다.
만든 _art_game.html은 더블클릭하면 열리고 인터넷이 없어도 된다.

그림마다 필요한 파일: NN_level_puzzle.png, NN_level_mask.png (level은 easy, normal, hard)
있으면 쓰는 파일:     NN_level_visible.png  산호에 가려지지 않은 부분. 채점과 윤곽선에 mask 대신 쓴다.
                      ai_art_results.csv    AI의 답(id, level, hit, x, y, confidence).
                                            그림 폴더에서 먼저 찾고, 없으면 이 폴더에서 찾는다.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
OUT = HERE / "_art_game.html"
LEVELS = ["easy", "normal", "hard"]
TOLERANCE = 0.03     # 물고기에서 화면 너비의 3% 안쪽까지 정답으로 본다 (build_game.py와 같음)


def data_uri(image, kind, **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def zones(fish):
    """물고기=255, 허용 범위=128, 나머지=0"""
    near = ndi.distance_transform_edt(~fish) <= TOLERANCE * fish.shape[1]
    return np.where(fish, 255, np.where(near, 128, 0)).astype(np.uint8)


def read_ai(folder):
    for path in (folder / "ai_art_results.csv", HERE / "ai_art_results.csv"):
        if path.is_file():
            with open(path, encoding="utf-8-sig", newline="") as f:
                return path, {r["id"].strip(): r for r in csv.DictReader(f)}
    return None, {}


def ai_answer(row, zone):
    """AI가 찍은 자리. 좌표가 비어 있으면 찾지 못했다고 답한 것이다."""
    hit = int(float(row["hit"]))
    if not (row["x"] or "").strip() or not (row["y"] or "").strip():
        return dict(x=None, y=None, hit=hit)
    x, y = round(float(row["x"])), round(float(row["y"]))
    h, w = zone.shape
    if not (0 <= x < w and 0 <= y < h):
        sys.exit(f"AI 답의 좌표가 그림 밖입니다: {row['id']} ({x}, {y})")
    if hit != int(zone[y, x] > 0):
        print(f"주의: {row['id']}의 AI hit={hit}이 게임의 채점과 다릅니다. 같은 그림의 답인지 확인하세요.")
    return dict(x=x, y=y, hit=hit)


def main():
    parser = argparse.ArgumentParser(description="AI 그림 숨은 물고기 찾기 게임 만들기")
    parser.add_argument("--art", type=Path, default=Path("art_trial"), help="그림 폴더 (기본 art_trial)")
    art = parser.parse_args().art
    folder = art if art.is_dir() else HERE / art
    if not folder.is_dir():
        sys.exit(f"그림 폴더가 없습니다: {art}")

    ai_path, answers = read_ai(folder)
    items, finger, used_visible = [], hashlib.sha256(), 0
    for puzzle in sorted(folder.glob("*_puzzle.png")):
        name = puzzle.name.removesuffix("_puzzle.png")
        match = re.fullmatch(r"\d+_(easy|normal|hard)", name)
        if not match:
            sys.exit(f"파일 이름이 NN_level_puzzle.png 규칙과 다릅니다: {puzzle.name}")
        shape = folder / f"{name}_visible.png"
        if shape.is_file():
            used_visible += 1
        else:
            shape = folder / f"{name}_mask.png"
        if not shape.is_file():
            sys.exit(f"정답 파일이 없습니다: {shape.name}")
        picture = Image.open(puzzle).convert("RGB")
        fish = np.asarray(Image.open(shape).convert("L")) > 127
        if fish.shape != (picture.height, picture.width):
            sys.exit(f"그림과 정답의 크기가 다릅니다: {name}")
        if not fish.any():
            sys.exit(f"정답에 물고기가 없습니다: {shape.name}")
        zone = zones(fish)
        finger.update(name.encode() + puzzle.read_bytes() + shape.read_bytes())
        items.append(dict(
            id=name, level=match[1], w=picture.width, h=picture.height,
            photo=data_uri(picture, "JPEG", quality=93, subsampling=0),
            zone=data_uri(Image.fromarray(zone), "PNG", optimize=True),
            ai=ai_answer(answers[name], zone) if name in answers else None))
    if not items:
        sys.exit(f"그림이 없습니다: {folder}")
    items.sort(key=lambda i: LEVELS.index(i["level"]))

    # 그림이 바뀌면 기록도 따로 저장한다. id가 같은 다른 그림의 기록이 섞이지 않게 하기 위해서다.
    art_set = dict(name=folder.resolve().name, key=finger.hexdigest()[:10])
    page = (HERE / "art_game_template.html").read_text(encoding="utf-8")
    for mark, value in (("/*ITEMS*/[]", items), ("/*ART*/{}", art_set)):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, json.dumps(value, ensure_ascii=False).replace("</", "<\\/"))
    OUT.write_text(page, encoding="utf-8")

    counts = ", ".join(f"{level} {sum(i['level'] == level for i in items)}" for level in LEVELS)
    print(f"{OUT.name}: {folder.name}의 그림 {len(items)}장 ({counts}), {len(page) / 1e6:.1f}MB")
    print(f"보이는 부분(visible)으로 채점 {used_visible}장, 전체 모양(mask)으로 채점 {len(items) - used_visible}장")
    if ai_path:
        print(f"AI 답 {sum(i['ai'] is not None for i in items)} / {len(items)}장: {ai_path}")
    else:
        print("AI 답 없음 (ai_art_results.csv를 두고 다시 실행하면 함께 보여 준다)")


if __name__ == "__main__":
    main()
