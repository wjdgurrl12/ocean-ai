"""GPU와 그림을 어떻게 썼는지 보여 주는 발표 화면(_gpu_story.html)을 만든다.

실행: python build_gpu_story.py                → 새 그림으로 art_v3를 쓴다.
      python build_gpu_story.py --art art_v2   → 다른 폴더의 그림으로 다시 만든다.
만든 _gpu_story.html은 더블클릭하면 열리고 인터넷이 없어도 된다.

읽는 파일: split.json, train_log.csv, test_score.json, ai_points.csv, art_trial/, --art 폴더
          --art 폴더의 ai_art_results.csv (있으면 찾는 AI가 만화 그림을 푼 결과도 넣는다)
          ../SUIM.zip (있으면 사진 수와 게임 채점을 다시 계산한다. 사진은 화면에 넣지 않는다)

물고기를 어디서 그렸는지는 바다 그림으로 짐작한다.
  첫 시험과 바다가 똑같다 → PC에서 --dry --reuse로 만든 것으로 본다 (pc)
  바다가 다르다           → 서버에서 새로 그린 것으로 본다 (gpu)
짐작이 틀리면 --fish pc 또는 --fish gpu로 직접 정한다.
"""
import argparse
import base64
import csv
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
OUT = HERE / "_gpu_story.html"
TRIAL = HERE / "art_trial"
LEVELS = {"easy": "쉬움", "normal": "보통", "hard": "어려움"}

# 파일에 없는 값과 출처
SERVER_GPU = "RTX 6000 Ada 48GB"      # 출처: 작업 기록(서버 nvidia-smi)
SERVER_COUNT = 4                      # 출처: 작업 기록(서버에 있는 GPU 수)
PC_GPU = "GTX 1660 SUPER 6GB"         # 출처: 작업 기록(내 PC)
FIND_MODEL = "DeepLabV3-ResNet50"     # 출처: train_fish.py의 build()
DRAW_MODEL = "SDXL"                   # 출처: info.json의 model(stable-diffusion-xl-base-1.0)을 줄여 부른 이름
UNFAIR = {"f_r_1632_", "f_r_1900_"}   # 출처: build_game.py의 UNFAIR
MISSED = {"f_r_2033_", "f_r_1488_", "f_r_1733_"}   # SUIM.zip이 없을 때만 쓴다. 출처: build_game.py의 채점 결과
# 찾는 AI가 다른 만화 그림을 푼 결과 (맞힘, 그림 수). 출처: python art_solve.py --art 폴더 --no-save (CSV로는 저장하지 않음)
CARTOON_TRIED = {"art_trial": (2, 10), "art_v2": (0, 10)}
# 물고기를 지운 같은 바다에서도 같은 곳을 누른 그림 수. 출처: 위와 같은 실행의 마지막 줄
SAME_SPOT = {"art_v3": 10}
LUCKY_IOU, LUCKY_SURE = 0.01, 0.5     # 맞혔어도 겹침과 확신이 모두 이보다 낮으면 '운에 가깝다'고 적는다


def data_uri(image, kind="WEBP", **options):
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def outline(shape, width):
    """노란 윤곽선만 있는 투명한 그림"""
    away = ndi.distance_transform_edt(~shape)
    layer = np.zeros((*shape.shape, 4), np.uint8)
    layer[(away > 0) & (away <= width * 2)] = (27, 27, 0, 255)
    layer[(away > width * 0.5) & (away <= width * 1.5)] = (255, 230, 0, 255)
    return Image.fromarray(layer)


def read_art(folder):
    """번호 → 그림, 정답, 잰 값. 크기와 색 차이는 그림 파일에서 직접 잰다."""
    info = {r["name"]: r for r in json.loads((folder / "info.json").read_text(encoding="utf-8"))["items"]}
    found = {}
    for path in sorted(folder.glob("*_puzzle.png")):
        name = path.name.removesuffix("_puzzle.png")
        match = re.fullmatch(r"(\d+)_(easy|normal|hard)", name)
        if not match:
            sys.exit(f"파일 이름이 NN_level_puzzle.png 규칙과 다릅니다: {path.name}")
        puzzle, sea = (Image.open(folder / f"{name}_{k}.png").convert("RGB") for k in ("puzzle", "sea"))
        whole = np.asarray(Image.open(folder / f"{name}_mask.png").convert("L")) > 127
        shown = folder / f"{name}_visible.png"
        visible = np.asarray(Image.open(shown).convert("L")) > 127 if shown.is_file() else whole
        if not visible.any():
            sys.exit(f"정답에 물고기가 없습니다: {name}")
        gap = np.abs(np.asarray(puzzle, int) - np.asarray(sea, int)).mean(2)
        found[match[1]] = dict(
            name=name, level=LEVELS[match[2]], puzzle=puzzle, sea=sea, whole=whole, visible=visible,
            size=100 * float(visible.mean()), covered=100 * (1 - float(visible.sum() / whole.sum())),
            color=float(gap[visible].mean()), layout=info[name].get("layout"), seconds=info[name].get("seconds"))
    if not found:
        sys.exit(f"그림이 없습니다: {folder.name}")
    return found


def grade(points):
    """사진 게임과 같은 규칙으로 AI의 한 번 클릭을 채점한다. (맞힘, 다시 계산했는지)"""
    if not (HERE.parent / "SUIM.zip").is_file():
        return {r["id"]: r["id"] not in MISSED for r in points}, False
    from build_game import FISH, load, zones
    hits = {}
    for r in points:
        zone = zones(load(r["id"])[1] == FISH)
        h, w = zone.shape
        hits[r["id"]] = bool(zone[int(float(r["y_ratio"]) * h), int(float(r["x_ratio"]) * w)] > 0)
    return hits, True


def check_pairs(total):
    archive = HERE.parent / "SUIM.zip"
    if not archive.is_file():
        print("주의: SUIM.zip이 없어 사진 수를 split.json으로만 셌습니다.")
        return
    with ZipFile(archive) as z:
        names = z.namelist()
    pairs = 0
    for part in ("train_val", "TEST"):
        photos, answers = ({Path(n).stem for n in names if n.startswith(f"SUIM/{part}/{k}/") and n.endswith(e)}
                           for k, e in (("images", ".jpg"), ("masks", ".bmp")))
        pairs += len(photos & answers)
    if pairs != total:
        sys.exit(f"split.json의 합({total})과 SUIM.zip의 쌍({pairs})이 다릅니다.")


def close_up(item):
    """숨기는 과정을 보여 줄 확대 그림"""
    ys, xs = np.nonzero(item["whole"])
    h, w = item["whole"].shape
    side = min(h, w, int(2.3 * max(np.ptp(xs), np.ptp(ys))))
    x = int(np.clip(xs.mean() - side / 2, 0, w - side))
    y = int(np.clip(ys.mean() - side / 2, 0, h - side))
    size = 880
    cut = (slice(y, y + side), slice(x, x + side))

    def big(shape):
        im = Image.fromarray(shape[cut].astype(np.uint8) * 255).resize((size, size), Image.BICUBIC)
        return np.asarray(im) > 127

    whole, visible = big(item["whole"]), big(item["visible"])
    hidden = np.asarray(outline(visible, 5)).copy()
    yy, xx = np.mgrid[:size, :size]
    behind = whole & ~visible & (hidden[..., 3] == 0)
    hidden[behind] = (27, 27, 0, 110)
    hidden[behind & ((xx + yy) % 26 < 9)] = (255, 255, 255, 255)
    photo = {k: data_uri(item[k].crop((x, y, x + side, y + side)).resize((size, size), Image.LANCZOS), quality=86)
             for k in ("sea", "puzzle")}
    return dict(photo, whole=data_uri(outline(whole, 5), "PNG", optimize=True),
                hidden=data_uri(Image.fromarray(hidden), "PNG", optimize=True))


def read_answers(folder, art):
    """찾는 AI가 만화 그림에서 누른 곳. 게임과 같은 규칙으로 다시 채점해 파일과 맞는지 본다."""
    path = folder / "ai_art_results.csv"
    if not path.is_file():
        return {}
    from build_art_game import zones
    names, answers = {v["name"]: k for k, v in art.items()}, {}
    for r in read_csv(path):
        if r["id"] not in names:
            sys.exit(f"{path.name}의 {r['id']}가 {folder.name}에 없습니다.")
        item, hit, spot = art[names[r["id"]]], int(r["hit"]), None
        if r["x"].strip() and r["y"].strip():
            x, y = round(float(r["x"])), round(float(r["y"]))
            if hit != int(zones(item["visible"])[y, x] > 0):
                sys.exit(f"{r['id']}의 AI 채점이 그림과 맞지 않습니다. 같은 그림의 답인지 확인하세요.")
            h, w = item["visible"].shape
            spot = [round(100 * x / w, 2), round(100 * y / h, 2)]
        answers[names[r["id"]]] = dict(hit=hit, spot=spot)
    if len(answers) != len(art):
        sys.exit(f"{path.name}의 답({len(answers)})이 그림 수({len(art)})와 다릅니다.")
    return answers


def average(items, key):
    return float(np.mean([i[key] for i in items]))


def main():
    ap = argparse.ArgumentParser(description="GPU와 그림 활용 발표 화면 만들기")
    ap.add_argument("--art", type=Path, default=Path("art_v3"), help="새 그림 폴더 (기본 art_v3)")
    ap.add_argument("--fish", choices=["pc", "gpu"], help="새 그림의 물고기를 그린 곳 (안 적으면 바다 그림으로 짐작)")
    a = ap.parse_args()
    folder = a.art if a.art.is_dir() else HERE / a.art
    if not folder.is_dir():
        sys.exit(f"그림 폴더가 없습니다: {a.art}")

    # 재료
    split = {k: len(v) for k, v in json.loads((HERE / "split.json").read_text(encoding="utf-8")).items()}
    total = sum(split.values())
    check_pairs(total)

    # 물고기 찾는 AI
    log = [{k: float(v) for k, v in r.items()} for r in read_csv(HERE / "train_log.csv")]
    test = json.loads((HERE / "test_score.json").read_text(encoding="utf-8"))
    best = max(log, key=lambda r: r["val_iou"])
    if int(best["epoch"]) != test["best_epoch"] or (test["n_clean"], test["n_all"]) != (
            split["test_clean"], split["test_clean"] + split["test_similar"]):
        sys.exit("train_log.csv, test_score.json, split.json이 서로 맞지 않습니다. 같은 학습의 결과인지 확인하세요.")
    later = [r["seconds"] for r in log[1:]]

    points = [r for r in read_csv(HERE / "ai_points.csv") if r["id"] not in UNFAIR]
    hits, regraded = grade(points)
    if not regraded:
        print("주의: SUIM.zip이 없어 사진 게임 채점은 적어 둔 결과를 썼습니다.")
    photos = []
    for r in points:
        sure, iou = float(r["confidence"]), float(r["iou"])
        kind = "miss" if not hits[r["id"]] else "luck" if iou < LUCKY_IOU and sure < LUCKY_SURE else "hit"
        photos.append(dict(id=r["id"], sure=sure, iou=iou, kind=kind))
    photos.sort(key=lambda p: (["hit", "luck", "miss"].index(p["kind"]), -p["iou"]))
    count = {k: sum(p["kind"] == k for p in photos) for k in ("hit", "luck", "miss")}

    # 그림
    old, new = read_art(TRIAL), read_art(folder)
    both = sorted(set(old) & set(new))
    if not both:
        sys.exit("첫 시험과 번호가 같은 그림이 없습니다.")
    if len(both) < max(len(old), len(new)):
        print(f"주의: 번호가 짝이 맞는 {len(both)}장만 비교에 넣습니다.")
    before, after = [old[n] for n in both], [new[n] for n in both]
    same_sea = all(o["sea"].size == n["sea"].size and not np.any(np.asarray(o["sea"]) != np.asarray(n["sea"]))
                   for o, n in zip(before, after))
    fish = a.fish or ("pc" if same_sea else "gpu")
    answers = read_answers(folder, new)
    found = sum(v["hit"] for v in answers.values())
    draw_info = json.loads((TRIAL / "info.json").read_text(encoding="utf-8"))
    width, height = next(iter(old.values()))["sea"].size
    seconds = [o["seconds"] for o in old.values()]

    pc = fish == "pc"
    words = dict(
        total=f"{total:,}", train=f"{split['train']:,}", val=split["val"], game=split["game"],
        clean=split["test_clean"], similar=split["test_similar"], tests=test["n_all"],
        server_gpu=SERVER_GPU, server_count=SERVER_COUNT, pc_gpu=PC_GPU, find_model=FIND_MODEL, draw_model=DRAW_MODEL,
        epochs=len(log), best=test["best_epoch"], best_val=f"{best['val_iou']:.3f}",
        minutes=f"{sum(r['seconds'] for r in log) / 60:.0f}", first_seconds=f"{log[0]['seconds']:.0f}",
        low_seconds=f"{min(later):.0f}", high_seconds=f"{max(later):.0f}",
        iou_clean=f"{test['clean']['iou']:.3f}", iou_all=f"{test['all']['iou']:.3f}",
        photos=len(photos), unfair=len(UNFAIR), right=count["hit"] + count["luck"], **count,
        seas=len(old), sea_seconds=f"{np.mean(seconds):.0f}", sea_min=f"{min(seconds):.1f}", sea_max=f"{max(seconds):.1f}",
        steps=draw_info["steps"], width=width, height=height, pairs=len(both),
        covered=f"{average(after, 'covered'):.0f}",
        title="바다는 GPU가 그리고, 물고기는 PC가 숨겼다" if pc else "바다는 GPU가 그리고, 숨길 자리는 코드가 정했다",
        legend="이 화면에서 청록 바탕은 서버 GPU로 한 일, 노란 바탕은 PC로 한 일입니다." if pc else "이 화면에서 청록 바탕은 서버 GPU를 쓴 일입니다.",
        hide_nav="PC에서 한 일" if pc else "코드와 GPU가 함께 한 일",
        hide_title="물고기는 PC에서 코드로 숨겼다" if pc else "코드가 숨길 자리를 정하고, GPU가 물고기를 다듬었다",
        hide_where="여기부터는 GPU를 쓰지 않았습니다. GPU가 그려 둔 바다를 PC로 가져와, 파이썬 코드가 숨길 자리를 찾고 물고기를 그려 넣었습니다."
        if pc else "숨길 자리, 가릴 산호, 물고기 색은 코드가 계산했습니다. 그 자리의 물고기를 다듬는 일은 서버 GPU의 그림 AI가 했습니다.",
        compare_title="같은 바다, 다른 물고기" if same_sea else "첫 시험과 새 그림",
        compare_lead="두 그림의 바다는 똑같고 물고기만 다릅니다." if same_sea else "새 그림은 바다도 다시 그렸습니다. 같은 번호끼리 나란히 놓았습니다.",
        new_by="PC에서 코드로 그린 물고기" if pc else "코드가 자리를 정하고 GPU에서 다듬은 물고기",
        cartoon=len(answers), cartoon_right=found,
        same_spot=f"물고기를 지운 같은 바다를 보여 줘도 {len(answers)}장 중 {SAME_SPOT[folder.name]}장에서 같은 곳을 눌렀습니다. 숨긴 물고기를 알아보지 못했다는 뜻입니다."
        if folder.name in SAME_SPOT else "", solved_hidden="" if answers else "hidden",
        solved_title="사진 점수와 만화 점수를 그대로 견줄 수는 없습니다" if answers else "만화 그림에서의 실력은 아직 모릅니다",
        solved="그림 수도 다르고 숨긴 정도도 다릅니다. 그림체 때문인지, 더 잘 숨겨서인지도 이 결과만으로는 나눌 수 없습니다."
        if answers else "찾는 AI는 아직 만화 그림을 풀지 않았습니다. 진짜 사진으로만 배웠으니 만화 그림에서도 잘 찾을지는 모릅니다.",
        size_old=f"{average(before, 'size'):.2f}", size_new=f"{average(after, 'size'):.2f}",
        color_old=f"{average(before, 'color'):.0f}", color_new=f"{average(after, 'color'):.0f}",
        covered_old=f"{average(before, 'covered'):.0f}",
        new_class="pc" if pc else "gpu",
    )
    pairs = []
    for number, o, n in zip(both, before, after):
        pair = dict(number=int(number), ai=answers.get(number), ratio=o["sea"].width / o["sea"].height)
        for key, item in (("old", o), ("new", n)):
            pair[key] = dict(level=item["level"], size=round(item["size"], 2), color=round(item["color"], 1),
                             covered=round(item["covered"]), image=data_uri(item["puzzle"], quality=86),
                             line=data_uri(outline(item["visible"], 4), "PNG", optimize=True))
        pairs.append(pair)
    cartoons = []
    if answers:
        earlier = [("첫 시험 그림", "art_trial"), ("두 번째 그림", "art_v2")]
        cartoons = [[name, *CARTOON_TRIED[key]] for name, key in earlier if key != folder.name]
        cartoons.append(["새 그림", found, len(answers)])
    data = dict(
        cartoons=cartoons,
        log=[dict(epoch=int(r["epoch"]), iou=r["val_iou"], seconds=r["seconds"]) for r in log], best=test["best_epoch"],
        dots=[["학습", split["train"], "AI가 보고 배운 사진"], ["검증", split["val"], "배우는 도중 점수를 확인한 사진"],
              ["시험, 깨끗한 장면", split["test_clean"], "학습과 검증에 비슷한 장면이 없는 사진"],
              ["시험, 비슷한 장면", split["test_similar"], "학습이나 검증에 닮은 장면이 있는 사진"],
              ["게임", split["game"], "사람과 AI가 겨룰 사진"]],
        photos=photos, pairs=pairs, demo=close_up(after[0]),
        seas=[dict(number=int(k), seconds=v["seconds"], image=data_uri(v["sea"].resize((480, 480 * height // width), Image.LANCZOS), quality=82))
              for k, v in old.items()])
    hero = list(old.values())[-1]["sea"]

    page = (HERE / "gpu_story_template.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: data_uri(hero, quality=88) if m[1] == "hero" else str(words[m[1]]), page)
    assert page.count("/*DATA*/{}") == 1
    page = page.replace("/*DATA*/{}", json.dumps(data, ensure_ascii=False))
    OUT.write_text(page, encoding="utf-8")
    print(f"{OUT.name}: {len(page) / 1e6:.1f}MB, 새 그림 {folder.name}, 비교 {len(pairs)}장, "
          f"바다 {'같음' if same_sea else '다름'}, 물고기 {fish}{'' if a.fish else ' (짐작)'}")
    print(f"시험 IoU {words['iou_clean']} (깨끗한 {split['test_clean']}장), {words['iou_all']} (전체) | "
          f"사진 게임 {words['right']}/{len(photos)}, 운에 가까운 것 {count['luck']}")
    print(f"만화 그림을 푼 AI {found}/{len(answers)}" if answers else "만화 그림을 푼 AI 결과 없음")
    print(f"보이는 크기 {words['size_old']}% → {words['size_new']}%, 색 차이 {words['color_old']} → {words['color_new']}, "
          f"가린 비율 {words['covered']}%")


if __name__ == "__main__":
    main()
