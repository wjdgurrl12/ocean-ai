"""측정 CSV를 그래프로 그린다.

python plot.py            timing_pc.csv → speed_pc.png
python plot.py server     timing_server_gpu.csv + timing_server_cpu.csv → speed_server.png (PC와 같은 조건인지도 검사)
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sea

LIMIT = 1000 / 30
LOOK = {"cpu": ("CPU", "#f47230", "s"), "cuda": ("GPU", "#257de0", "o")}


def read(name):
    path = sea.HERE / f"timing_{name}.csv"
    if not path.exists():
        print(path.name, "없음")
        return []
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"] = int(r["n"])
        r.update({k: float(v) for k, v in r.items() if k.startswith(("calc_", "draw_"))})
    return rows


def best(rows):
    """1/30초 안에 계산되는 최대 마릿수. 잰 범위 안에서 끝을 못 봤으면 '이상'을 붙인다."""
    good = [r["n"] for r in rows if r["calc_ms"] <= LIMIT]
    if not good:
        return "없음"
    more = " 이상" if max(good) == max(r["n"] for r in rows) else ""
    return f"{max(good):,}마리{more}"


def compare(pc, server):
    """같은 마릿수끼리 출발 장면과 계산식이 같은지 본다."""
    start = {r["n"]: r["start_id"] for r in pc}
    both = [r for r in server if r["n"] in start]
    same = all(r["start_id"] == start[r["n"]] and r["rule_id"] == pc[0]["rule_id"] for r in both)
    print(f"PC와 겹치는 {len(both)}줄의 식별값:", "모두 같다" if both and same else "다르거나 비교할 줄이 없다. 속도를 비교하면 안 된다")


def main(where="pc"):
    rows = read("pc") if where == "pc" else read("server_gpu") + read("server_cpu")
    if where != "pc":
        compare(read("pc"), rows)
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
    data = {d: [r for r in rows if r["device"] == d] for d in LOOK}
    data = {d: sorted(r, key=lambda r: r["n"]) for d, r in data.items() if r}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, part, title in zip(axes, ("calc", "draw"), ("떼 움직임 계산", "그림 그리기")):
        for d, rs in data.items():
            name, color, mark = LOOK[d]
            y = [r[f"{part}_ms"] for r in rs]
            err = [[r[f"{part}_ms"] - r[f"{part}_min"] for r in rs], [r[f"{part}_max"] - r[f"{part}_ms"] for r in rs]]
            ax.errorbar([r["n"] for r in rs], y, yerr=err, color=color, marker=mark, ms=8, lw=2, elinewidth=1,
                        markeredgecolor="white", label=name)
        ax.axhline(LIMIT, color="#555555", lw=1, ls="--")
        ax.text(.02, LIMIT * 1.12, "1/30초 (33.3 ms)", color="#444444", fontsize=10,
                transform=ax.get_yaxis_transform())
        ax.set(xscale="log", yscale="log", xlabel="물고기 수(마리)", title=title)
        ax.minorticks_off()
        ax.grid(color="#e6e6e6", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    top = max(r["n"] for r in rows)
    ticks = {1e3: "1천", 1e4: "1만", 1e5: "10만", 1e6: "100만", 5e6: "500만"}
    axes[0].set_xticks([t for t in ticks if t <= top], [v for t, v in ticks.items() if t <= top])
    axes[1].set_xticks([t for t in ticks if t <= top], [v for t, v in ticks.items() if t <= top])
    axes[0].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    axes[0].set_ylabel("한 장면에 걸린 시간(ms)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("1/30초 안에 계산되는 최대 마릿수: " + ", ".join(f"{LOOK[d][0]} {best(r)}" for d, r in data.items()),
                 fontsize=15, fontweight="bold")
    fig.text(.5, .01, f"{'내 PC' if where == 'pc' else '학교 서버'} · 점은 {rows[0]['repeat']}번 잰 중앙값, 세로 막대는 최소~최대 · 약 4만 마리부터는 물고기 그림 대신 점으로 그려 그리기가 빨라진다",
             ha="center", color="#555555", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(sea.HERE / f"speed_{where}.png", dpi=150)
    print(f"speed_{where}.png 저장")


if __name__ == "__main__":
    main(*sys.argv[1:2])
