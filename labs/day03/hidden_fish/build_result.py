"""게임 기록과 AI의 답을 비교하는 발표용 화면을 파일 하나(_result.html)로 만든다.

실행: python build_result.py 기록1.csv 기록2.csv     → _result.html을 더블클릭해 연다.
      python build_result.py                          → 이 폴더의 *records*.csv를 모두 쓴다.
      python build_result.py 기록.csv --art art_v2    → 다른 그림 폴더로 만든다.
      python build_result.py --demo                   → 가짜 기록으로 _result_demo.html을 만든다.

AI의 답은 ai_art_results.csv에서 읽는다(그림 폴더에서 먼저 찾고, 없으면 이 폴더). 없으면 사람 결과만 보인다.
참가자 이름과 그림이 들어 있으므로 결과 파일은 공개 저장소에 올리지 않는다.
"""
import argparse
import base64
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
RECORD_COLUMNS = ["player", "played_at", "order", "id", "level", "hit", "gave_up", "timed_out",
                  "wrong_clicks", "x", "y", "answer_ms", "limit_ms"]
AI_COLUMNS = ["id", "level", "hit", "x", "y", "confidence"]
LEVELS = {"easy": "쉬움", "normal": "보통", "hard": "어려움"}
FEW_PEOPLE = 10      # 참가자가 이보다 적으면 표본이 적다고 밝힌다
FEW_PUZZLES = 30     # 그림이 이보다 적으면 우연일 수 있다고 밝힌다
FAR = 0.05           # '찾음'인데 물고기에서 화면 너비의 5%보다 멀면 그림 폴더가 다른지 의심한다


# ---------- 읽기 ----------

def read_csv(path):
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    except UnicodeDecodeError:      # 한글 엑셀에서 다시 저장한 파일
        return pd.read_csv(path, dtype=str, encoding="cp949", keep_default_na=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def need(frame, columns, name):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise SystemExit(f"{name}에 필요한 열이 없습니다: {', '.join(missing)}")


def flag(series, name):
    text = series.str.strip().str.lower()
    bad = ~text.isin(["1", "0", "1.0", "0.0", "true", "false", ""])
    if bad.any():
        raise SystemExit(f"{name} 열에는 1과 0만 쓸 수 있습니다: {series[bad].iloc[0]!r}")
    return text.isin(["1", "1.0", "true"])


def number(series):
    return pd.to_numeric(series.str.strip(), errors="coerce")


def clean_records(frame):
    out = pd.DataFrame({c: frame[c].str.strip() for c in ["player", "played_at", "id", "level"]})
    for c in ["hit", "gave_up", "timed_out"]:
        out[c] = flag(frame[c], c)
    for c in ["order", "wrong_clicks", "x", "y", "answer_ms", "limit_ms"]:
        out[c] = number(frame[c])
    return out


def load_records(paths, automatic):
    frames = []
    for path in paths:
        frame = read_csv(path)
        if automatic and not set(RECORD_COLUMNS) <= set(frame.columns):
            print(f"건너뜀: {path.name} (이 게임의 기록 형식이 아님)")
            continue
        need(frame, RECORD_COLUMNS, path.name)
        frames.append(frame[RECORD_COLUMNS])
    if not frames:
        raise SystemExit("게임 기록 CSV가 없습니다. 파일 이름을 함께 적거나, 예시를 보려면 --demo를 붙이세요.")
    return clean_records(pd.concat(frames, ignore_index=True))


def load_ai(path):
    if not path.is_file():
        return None
    frame = read_csv(path)
    need(frame, AI_COLUMNS, path.name)
    out = pd.DataFrame({"id": frame["id"].str.strip(), "hit": flag(frame["hit"], "hit")})
    for c in ["x", "y", "confidence"]:
        out[c] = number(frame[c])
    if out["id"].duplicated().any():
        raise SystemExit(f"{path.name}에 같은 id가 두 번 있습니다: {out['id'][out['id'].duplicated()].iloc[0]}")
    return out.set_index("id") if len(out) else None


# ---------- 그림 ----------

def data_uri(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def outline(mask):
    """마스크 경계를 SVG 선으로 바꾼다. 가로 경계와 세로 경계를 따로 이어 그린다."""
    m = np.pad(mask, 1).astype(np.int8)
    parts = []
    for edges, letter in ((np.diff(m, axis=0), "h"), (np.diff(m, axis=1).T, "v")):
        for line in np.nonzero(edges.any(axis=1))[0]:
            steps = np.diff(np.concatenate([[0], np.abs(edges[line]), [0]]))
            for a, b in zip(np.nonzero(steps == 1)[0], np.nonzero(steps == -1)[0]):
                start = (a - 1, line) if letter == "h" else (line, a - 1)
                parts.append(f"M{start[0]} {start[1]}{letter}{b - a}")
    return "".join(parts)


def load_art(folder):
    puzzles = {}
    for path in sorted(folder.glob("*_puzzle.png")):
        match = re.fullmatch(r"((\d+)_(easy|normal|hard))_puzzle\.png", path.name)
        if not match:
            continue
        pid, num, level = match.groups()
        image = Image.open(path).convert("RGB")
        w, h = image.size
        mask_path = folder / f"{pid}_mask.png"
        if not mask_path.is_file():
            raise SystemExit(f"정답 그림이 없습니다: {mask_path.name}")
        whole = np.asarray(Image.open(mask_path).convert("L")) > 127
        seen_path = folder / f"{pid}_visible.png"
        seen = np.asarray(Image.open(seen_path).convert("L")) > 127 if seen_path.is_file() else whole
        if whole.shape != (h, w) or seen.shape != (h, w) or not whole.any():
            raise SystemExit(f"{pid}: 정답 그림의 크기가 다르거나 물고기가 없습니다.")
        if not seen.any():
            seen = whole
        ys, xs = np.nonzero(whole)
        side = round(h * .29)      # 작은 그림은 물고기 둘레만 정사각형으로 잘라 둥글게 보여 준다
        left = int(np.clip((xs.min() + xs.max()) // 2 - side // 2, 0, w - side))
        top = int(np.clip((ys.min() + ys.max()) // 2 - side // 2, 0, h - side))
        puzzles[pid] = dict(
            id=pid, num=int(num), level=level, w=w, h=h, image=data_uri(image, 86),
            thumb=data_uri(image.crop((left, top, left + side, top + side)), 88), crop=[left, top, side],
            outline=outline(seen), whole=outline(whole) if (seen != whole).any() else None,
            distance=ndi.distance_transform_edt(~whole))
    if not puzzles:
        raise SystemExit(f"{folder}에 NN_level_puzzle.png 그림이 없습니다.")
    return dict(sorted(puzzles.items(), key=lambda kv: kv[1]["num"]))


# ---------- 판 고르기 ----------

def split_runs(records, ids):
    """참가자별로 판을 나눈다. 첫 판이면서 모든 그림을 푼 판만 비교에 쓴다."""
    records = records.copy()
    blank = records["player"] == ""
    records.loc[blank, "player"] = "이름 없음"
    records["when"] = pd.to_datetime(records["played_at"], errors="coerce", utc=True, format="mixed")
    used, dropped = [], []
    for player, mine in records.groupby("player", sort=False):
        runs = sorted((run for _, run in mine.groupby("played_at", sort=False)),
                      key=lambda r: (pd.isna(r["when"].iloc[0]), r["when"].iloc[0] if pd.notna(r["when"].iloc[0]) else 0))
        for i, run in enumerate(runs):
            if run["id"].duplicated().any():
                raise SystemExit(f"{player}의 {run['played_at'].iloc[0]} 판에 같은 그림이 두 번 있습니다. 기록 파일을 확인하세요.")
            done = len(run)
            why = ([f"{i + 1}번째 판"] if i else []) + ([f"{len(ids)}장 중 {done}장만 풂"] if done < len(ids) else [])
            if why:
                dropped.append(dict(name=player, at=run["played_at"].iloc[0], why=", ".join(why),
                                    repeat=i > 0, unfinished=done < len(ids), hits=int(run["hit"].sum()), done=done))
            else:
                used.append((player, run.set_index("id").loc[ids]))
    return used, dropped, int(blank.sum())


# ---------- 계산 ----------

def half_up(value, digits=0):
    scale = 10 ** digits
    return math.floor(value * scale + 0.5 + 1e-9) / scale


def show(value, digits=1):
    return f"{half_up(value, digits):.{digits}f}".removesuffix(".0")


def median_seconds(series):
    good = series.dropna()
    return None if good.empty else half_up(float(good.median()) / 1000, 1)


def point(x, y, puzzle):
    if pd.isna(x) or pd.isna(y) or not (0 <= x < puzzle["w"] and 0 <= y < puzzle["h"]):
        return None
    return [float(x), float(y)]


def summarize(puzzles, records, ai, demo):
    warnings = []
    unknown = sorted(set(records["id"]) - set(puzzles))
    if unknown:
        warnings.append(f"그림 폴더에 없는 그림의 기록은 뺐습니다: {', '.join(unknown)}")
        records = records[records["id"].isin(puzzles)]
    before = len(records)
    records = records.drop_duplicates()
    if before > len(records):
        warnings.append(f"여러 파일에 겹쳐 들어 있던 똑같은 기록 {before - len(records)}줄은 한 번만 셌습니다.")
    ids = list(puzzles)
    used, dropped, blank = split_runs(records, ids)
    if blank:
        warnings.append("이름이 빈 기록은 모두 '이름 없음' 한 사람으로 보았습니다.")
    if not used:
        raise SystemExit(f"비교할 기록이 없습니다. 그림 {len(ids)}장을 끝까지 푼 첫 판이 하나 이상 필요합니다. (뺀 판 {len(dropped)}개)")
    n = len(used)
    if ai is not None:
        extra = sorted(set(ai.index) - set(ids))
        if extra:
            warnings.append(f"그림 폴더에 없는 그림의 AI 답은 뺐습니다: {', '.join(extra)}")
        ai = ai[ai.index.isin(ids)]
        ai = ai if len(ai) else None
    base = [i for i in ids if ai is None or i in ai.index]     # 사람과 AI를 비교하는 그림
    if len(base) < len(ids):
        warnings.append(f"AI의 답이 {len(base)}장에만 있어, 결론과 난이도 비교는 그 {len(base)}장으로 계산했습니다.")

    far = 0
    items = []
    for pid in ids:
        p = puzzles[pid]
        clicks = []
        for name, run in used:
            r = run.loc[pid]
            at = point(r["x"], r["y"], p)
            far += bool(r["hit"] and at and p["distance"][int(at[1]), int(at[0])] > FAR * p["w"])
            clicks.append(dict(name=name, hit=bool(r["hit"]), at=at, gave_up=bool(r["gave_up"]), timed_out=bool(r["timed_out"]),
                               sec=None if pd.isna(r["answer_ms"]) else half_up(r["answer_ms"] / 1000, 1)))
        hits = sum(c["hit"] for c in clicks)
        human = hits * 2 >= n
        answer = None
        if ai is not None and pid in ai.index:
            r = ai.loc[pid]
            at = point(r["x"], r["y"], p)
            far += bool(r["hit"] and at and p["distance"][int(at[1]), int(at[0])] > FAR * p["w"])
            answer = dict(hit=bool(r["hit"]), at=at, confidence=None if pd.isna(r["confidence"]) else round(float(r["confidence"]), 4))
        cell = ("human" if human else "none") if answer is None else \
            {(1, 1): "both", (1, 0): "human", (0, 1): "ai", (0, 0): "none"}[int(human), int(answer["hit"])]
        items.append({**{k: v for k, v in p.items() if k != "distance"}, "levelName": LEVELS[p["level"]],
                      "hits": hits, "human": human, "ai": answer, "cell": cell, "clicks": clicks})
    if far:
        warnings.append(f"'찾음'인데 물고기와 멀리 떨어진 자리가 {far}개 있습니다. 기록과 그림 폴더가 같은 문제인지 확인하세요.")

    compared = [q for q in items if q["id"] in base]
    count = {c: sum(q["cell"] == c for q in compared) for c in ("both", "human", "ai", "none")}
    mean = sum(q["hits"] for q in compared) / n
    ai_hits = None if ai is None else sum(q["ai"]["hit"] for q in compared)
    total = len(base)

    levels = []
    for level, name in LEVELS.items():
        group = [q for q in compared if q["level"] == level]
        if not group:
            continue
        rows = pd.concat([run.loc[[q["id"] for q in group]] for _, run in used])
        found = rows[rows["hit"]]
        levels.append(dict(name=name, puzzles=len(group), hits=int(rows["hit"].sum()), tries=len(rows),
                           human=half_up(100 * rows["hit"].mean()),
                           aiHits=None if ai is None else sum(q["ai"]["hit"] for q in group),
                           ai=None if ai is None else half_up(100 * sum(q["ai"]["hit"] for q in group) / len(group)),
                           sec=median_seconds(found["answer_ms"]), timed=int(found["answer_ms"].notna().sum())))

    players = [dict(name=name, hits=int(run["hit"].sum()), marks=[bool(v) for v in run["hit"]],
                    sec=median_seconds(run.loc[run["hit"], "answer_ms"]), wrong=int(run["wrong_clicks"].fillna(0).sum()),
                    gave_up=int(run["gave_up"].sum()), timed_out=int(run["timed_out"].sum())) for name, run in used]
    players.sort(key=lambda p: -p["hits"])

    who = f"사람 {n}명은 평균" if n > 1 else "참가자 1명은"
    if ai is None:
        headline = f"{who} {total}마리 중 {show(mean)}마리를 찾았습니다"
        lines = ["찾는 AI의 답은 아직 없습니다. AI의 답을 넣으면 서로 다르게 놓친 물고기가 보입니다."]
    else:
        split = count["human"] + count["ai"]
        headline = (f"{total}마리 중 {split}마리에서 갈렸습니다" if split
                    else f"{total}마리 모두 결과가 같았습니다")
        a, b = count["ai"] + count["none"], count["human"] + count["none"]
        if a and b:
            tail = f"둘이 함께 놓친 것은 {count['none']}마리입니다." if count["none"] else "함께 놓친 물고기는 없습니다."
            lines = [f"사람은 {a}마리, AI는 {b}마리를 놓쳤고, {tail}"]
        elif a or b:
            lines = [f"{'사람' if a else 'AI'}만 {a or b}마리를 놓쳤고, {'AI' if a else '사람'}는 모두 찾았습니다.".replace("사람는", "사람은")]
        else:
            lines = ["둘 다 모든 물고기를 찾았습니다."]
    if n == 1:
        caution = "참가자가 1명뿐이라 '사람'의 특징이 아니라 한 사람의 기록입니다."
    elif n < FEW_PEOPLE:
        caution = f"참가자가 {n}명으로 적어, 몇 명만 더 참여해도 결과가 달라질 수 있습니다."
    else:
        caution = ""
    if total < FEW_PUZZLES:
        caution += f"{' ' if caution else ''}그림이 {total}장뿐이라 우연히 생긴 차이일 수도 있습니다."

    limits = sorted({v for _, run in used for v in run["limit_ms"].dropna() if v > 0})
    limit = (f"한 장에 {show(limits[0] / 1000)}초" if len(limits) == 1 else
             f"한 장에 {show(limits[0] / 1000)}~{show(limits[-1] / 1000)}초" if limits else "")
    return dict(demo=demo, n=n, total=total, puzzleCount=len(ids), hasAI=ai is not None, mean=show(mean), aiHits=ai_hits,
                headline=headline, lines=lines, caution=caution, limit=limit, count=count, items=items, levels=levels,
                players=players, dropped=dropped, warnings=warnings,
                repeats=sum(d["repeat"] for d in dropped),
                unfinished=sum(d["unfinished"] and not d["repeat"] for d in dropped))


# ---------- 예시 데이터 ----------

def demo_data(puzzles, seed=7):
    """화면을 미리 보기 위한 가짜 기록. 파일로 저장하지 않는다."""
    rng = np.random.default_rng(seed)
    rows, answers = [], []
    chance = {"easy": .95, "normal": .7, "hard": .42}
    twist = {pid: rng.uniform(-.3, .3) for pid in puzzles}

    def spot(p, hit):
        near = p["distance"] == 0 if hit else p["distance"] > 90
        ys, xs = np.nonzero(near)
        k = rng.integers(len(xs))
        return int(xs[k]), int(ys[k])

    def play(name, day, stop=None):
        for order, pid in enumerate(rng.permutation(list(puzzles))[:stop], 1):
            p = puzzles[pid]
            hit = rng.random() < chance[p["level"]] + twist[pid]
            timed_out = not hit and rng.random() < .6
            x, y = ("", "") if not hit and rng.random() < .3 else spot(p, hit)
            ms = 30000 if timed_out else int(rng.gamma(4, {"easy": 900, "normal": 2000, "hard": 3300}[p["level"]]) + 800)
            rows.append([name, day, order, pid, p["level"], int(hit), int(not hit and not timed_out), int(timed_out),
                         int(rng.poisson(.4 if hit else 1.6)), x, y, min(ms, 30000), 30000])

    for i in range(6):
        play(f"예시 {i + 1}", f"2000-01-01T0{i}:00:00Z")
    play("예시 2", "2000-01-02T00:00:00Z")
    play("예시 7", "2000-01-02T01:00:00Z", max(1, len(puzzles) // 2))
    for i, (pid, p) in enumerate(puzzles.items()):
        hit = i % 10 not in (1, 6, 8)
        answers.append([pid, p["level"], int(hit), *spot(p, hit), round(float(rng.uniform(.75, .99) if hit else rng.uniform(.1, .6)), 3)])
    records = clean_records(pd.DataFrame(rows, columns=RECORD_COLUMNS).astype(str))
    ai = pd.DataFrame(answers, columns=AI_COLUMNS).set_index("id")
    ai["hit"] = ai["hit"].astype(bool)
    return records, ai


def main():
    parser = argparse.ArgumentParser(description="사람과 AI가 놓친 물고기를 비교하는 화면을 만든다.")
    parser.add_argument("records", nargs="*", type=Path, help="게임 기록 CSV (여러 개 가능)")
    parser.add_argument("--art", type=Path, default=Path("art_v3"), help="그림 폴더 (기본 art_v3)")
    parser.add_argument("--ai", type=Path, help="AI의 답 CSV (기본: 그림 폴더, 없으면 이 폴더의 ai_art_results.csv)")
    parser.add_argument("--out", type=Path, help="만들 파일 (기본 _result.html)")
    parser.add_argument("--demo", action="store_true", help="가짜 기록으로 화면을 미리 본다")
    a = parser.parse_args()
    if a.demo and a.records:
        parser.error("--demo는 실제 기록과 함께 쓸 수 없습니다.")
    for path in a.records:
        if not path.is_file():
            raise SystemExit(f"파일이 없습니다: {path}")
    art = a.art if a.art.is_dir() else HERE / a.art
    puzzles = load_art(art)
    if a.demo:
        records, ai = demo_data(puzzles)
        if a.ai:                      # 사람 기록만 가짜, AI 답은 실제 파일을 쓴다
            ai = load_ai(a.ai)
    else:
        records = load_records(a.records or sorted(HERE.glob("*records*.csv")), automatic=not a.records)
        inside = art / "ai_art_results.csv"      # 게임 화면과 같은 순서로 찾는다
        ai = load_ai(a.ai or (inside if inside.is_file() else HERE / "ai_art_results.csv"))
    result = summarize(puzzles, records, ai, a.demo)
    result["realAI"] = bool(a.demo and a.ai)
    page = (HERE / "result_template.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
    page = page.replace("/*DATA*/null", json.dumps(result, ensure_ascii=False).replace("<", "\\u003c"))
    out = a.out or HERE / ("_result_demo.html" if a.demo else "_result.html")
    out.write_text(page, encoding="utf-8")

    print(f"{out.name}: 참가자 {result['n']}명, 그림 {result['puzzleCount']}장, {len(page) / 1e6:.1f}MB" + (" [예시 데이터]" if a.demo else ""))
    print(f"정답: 사람 평균 {result['mean']} / {result['total']}, AI " +
          (f"{result['aiHits']} / {result['total']}" if result["hasAI"] else "아직 없음"))
    if result["hasAI"]:
        c = result["count"]
        print(f"둘 다 찾음 {c['both']}, 사람만 {c['human']}, AI만 {c['ai']}, 둘 다 놓침 {c['none']} (합 {sum(c.values())})")
    print(f"뺀 판: 끝까지 하지 않은 첫 판 {result['unfinished']}개, 두 번째 이후 판 {result['repeats']}개")
    for w in result["warnings"]:
        print("확인:", w)


if __name__ == "__main__":
    main()
