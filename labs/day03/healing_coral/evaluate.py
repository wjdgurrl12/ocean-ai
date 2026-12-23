"""회복 품질 평가: 상처 직후와 회복 뒤 오차, 오래 두었을 때의 오차. 결과 CSV·그래프·GIF를 runs/이름/에 만든다.

사용: python evaluate.py --run big   (일부만: --only gif quality longrun)
"""
import argparse, csv
from nca import NCA, World, circle, error, load_model, load_run, pick_device, run, stages_of   # torch보다 먼저
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
NAMES = {"grow": "1단계 자라기만", "persist": "2단계 +유지", "heal": "3단계 +회복"}
COLORS = {"grow": "#eda100", "persist": "#1baf7a", "heal": "#2a78d6"}
KINDS = {"trained": "학습 범위 (비교용)", "position": "안 쓴 위치", "size": "안 쓴 크기", "half": "안 쓴 모양 (절반 자르기)"}
PLAIN = lambda v, _: f"{v:g}"
SOME = lambda v, _: f"{v:g}" if f"{v:e}"[0] in "25" else ""      # 로그 축의 작은 눈금은 2와 5만 적는다
N = 48                      # 상처 종류마다 반복 횟수
p = argparse.ArgumentParser(); p.add_argument("--run", default="small"); p.add_argument("--only", nargs="+", choices=["gif", "quality", "longrun"])
p.add_argument("--n", type=int, default=N); p.add_argument("--long-steps", type=int, default=10000)
args = p.parse_args(); N = args.n
dev = pick_device(); OUT, CFG = load_run(args.run); W = World(CFG); G = W.grid
STAGES = stages_of(OUT); LAST = STAGES[-1]        # 아직 없는 단계는 건너뛴다
load = lambda name: load_model(OUT, CFG, name, dev)
seed = lambda n: W.start(n, dev)

def wounds(kind, target, rng):
    """N개의 상처. 목표 산호의 5% 이상을 지우는 것만 쓴다."""
    al = (target[:, 3:] > .1).float(); out = []; info = []
    while len(out) < N:
        if kind == "half":                         # 좌우는 가운데 열, 위아래는 산호의 가운데 행에서 자른다
            side = len(out) % 4; k = torch.ones(1, 1, G, G, device=dev); c = G // 2 if side < 2 else round(float(torch.nonzero(al[0, 0])[:, 0].float().mean()))
            if side == 0: k[..., :c] = 0
            if side == 1: k[..., c:] = 0
            if side == 2: k[..., :c, :] = 0
            if side == 3: k[..., c:, :] = 0
            out.append(k); info.append(["왼쪽", "오른쪽", "위", "아래"][side]); continue
        k, c = W.circles(rng, 1, dev, col=dict(position=(W.held_col, G - W.pad), size=(W.pad, G - W.pad)).get(kind), radius=W.big_r if kind == "size" else None)
        if ((1 - k) * al).sum() / al.sum() >= .05: out.append(k); info.append("/".join(f"{v:.1f}" for v in c[0]))
    return torch.cat(out), info

def quality(target):
    rows = []; summary = []; curves = {}
    # 회복 판정: 늘어난 오차의 90% 이상을 되돌렸고, 그림 자체도 빈 화면 오차의 10%보다 목표에 가깝다.
    blank = (target ** 2).mean().item()
    for name in STAGES:
        m = load(name)
        for kind in KINDS:
            torch.manual_seed(1); rng = np.random.default_rng(1234)      # 모델마다 같은 상처
            x = run(m, seed(N), W.grow)
            k, info = wounds(kind, target, rng)
            inside = lambda x: (((x[:, :4] - target) ** 2) * (1 - k)).sum((1, 2, 3)) / (4 * (1 - k).sum((1, 2, 3)))
            e = {"before": error(x, target)}; x = x * k
            e["after"], ins0 = error(x, target), inside(x)
            hist = [e["after"].cpu().numpy()]
            T = [round(v * W.k) for v in (100, 200, 400)]
            for t in range(T[2]):
                x = run(m, x, 1); hist.append(error(x, target).cpu().numpy())
                if t + 1 in T: e[("mid", "heal", "late")[T.index(t + 1)]] = error(x, target)
            ins1 = inside(x); curves[name, kind] = np.array(hist)
            e = {a: b.cpu().numpy() for a, b in e.items()}
            # 회복한 비율(recovered): 1이면 지우기 전 수준으로 돌아옴, 0이면 그대로, 음수면 더 나빠짐
            rec = (e["after"] - e["heal"]) / (e["after"] - e["before"])
            grown = (e["before"] < .1 * blank) & (e["after"] > e["before"])     # 애초에 못 자랐으면 회복을 따질 수 없어 빈칸
            rec = np.where(grown, rec, np.nan); show = lambda v: f"{v:.3f}" if grown.any() else ""
            for i in range(N):
                rows.append([name, kind, i, info[i]] + [f"{e[c][i]:.6f}" for c in ("before", "after", "mid", "heal", "late")]
                            + [f"{ins0[i].item():.6f}", f"{ins1[i].item():.6f}", f"{rec[i]:.4f}" if grown[i] else ""])
            s = [name, kind, N] + [f"{np.median(e[c]):.6f}" for c in ("before", "after", "mid", "heal", "late")]
            s += [f"{e['heal'].max():.6f}", show(np.nanmedian(rec) if grown.any() else 0), show(np.nanmin(rec) if grown.any() else 0), int(((rec >= .9) & (e["heal"] < .1 * blank)).sum())]
            summary.append(s); print(*s)
    write("recovery_each.csv", ["model", "wound", "i", "center_row/col/radius", "err_before", "err_after_wound", "err_mid", "err_healed", "err_late", "inside_err_after", "inside_err_late", "recovered"], rows)
    write("recovery_summary.csv", ["model", "wound", "n", "err_before", "err_after_wound", "err_mid", "err_healed", "err_late", "worst_err_healed", "recovered_median", "recovered_min", "n_recovered"], summary)
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for a, (kind, label) in zip(ax, KINDS.items()):
        for name in STAGES:
            h = curves[name, kind]; t = np.arange(len(h))
            a.fill_between(t, h.min(1), h.max(1), color=COLORS[name], alpha=.12, lw=0)
            a.plot(t, np.median(h, 1), color=COLORS[name], lw=2, label=NAMES[name])
        a.set(yscale="log", title=label, xlabel="지운 뒤 걸음 수"); a.yaxis.set_major_formatter(PLAIN); a.yaxis.set_minor_formatter(SOME); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("목표와의 오차 (로그, 낮을수록 좋음)"); ax[0].legend(frameon=False)
    fig.suptitle(f"상처별 회복: 굵은 선은 {N}번의 중앙값, 옅은 띠는 최소~최대"); fig.tight_layout(); fig.savefig(OUT / "heal_curves.png", dpi=130)

def longrun(target):
    total = args.long_steps
    marks = [100, 200, 500, 1000, 2000, 5000, 10000]; rows = []; fig, ax = plt.subplots(figsize=(8, 4.2))
    for name in STAGES:
        torch.manual_seed(2); m = load(name); x = seed(16); t = 0; ts, md, lo, hi = [], [], [], []
        while t < total:
            x = run(m, x, 20); t += 20; e = error(x, target).cpu().numpy()
            ts.append(t); md.append(np.median(e)); lo.append(e.min()); hi.append(e.max())
            if t in marks: rows.append([name, t, 16, f"{np.median(e):.6f}", f"{e.min():.6f}", f"{e.max():.6f}"]); print(*rows[-1])
        ax.fill_between(ts, lo, hi, color=COLORS[name], alpha=.12, lw=0); ax.plot(ts, md, color=COLORS[name], lw=2, label=NAMES[name])
    blank = (target ** 2).mean().item(); ax.axhline(blank, color="#777", lw=1, ls="--"); ax.text(total, blank, "빈 화면의 오차", ha="right", va="bottom", color="#555")
    ax.set(yscale="log", xlabel="걸음 수", ylabel="목표와의 오차 (로그)", title="건드리지 않고 오래 두었을 때 (16번, 중앙값과 최소~최대)")
    ax.yaxis.set_major_formatter(PLAIN); ax.yaxis.set_minor_formatter(SOME); ax.grid(alpha=.25); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "longrun.png", dpi=130)
    write("longrun.csv", ["model", "step", "n", "err_median", "err_min", "err_max"], rows)
    print("빈 화면 오차", round(blank, 6))

def write(name, head, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as f: csv.writer(f).writerows([head] + rows)

def picture(x, scale=6):
    bg = torch.tensor([0xE3, 0xF0, 0xF2], device=x.device).view(3, 1, 1) / 255
    im = (x[0, :3] + (1 - x[0, 3:4].clamp(0, 1)) * bg).clamp(0, 1)
    im = Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    return im.resize((G * scale,) * 2, Image.NEAREST)

def gif(target):
    torch.manual_seed(3); m = load(LAST); x = seed(1); fr = [picture(x)] * 8; key = [("씨앗", picture(x))]
    def go(n):
        nonlocal x
        for t in range(round(n * W.k)):
            x = run(m, x, 1)
            if t % 3 == 2: fr.append(picture(x))
    go(150); key.append((f"{round(150 * W.k)}걸음", picture(x)))
    x = x * circle(W.pad + 19 * W.k, W.pad + 38 * W.k, 9 * W.k, G, dev); fr += [picture(x)] * 10; key.append(("오른쪽 가지 지움", picture(x)))
    go(40); key.append((f"{round(40 * W.k)}걸음 뒤", picture(x))); go(110); key.append((f"{round(150 * W.k)}걸음 뒤", picture(x)))
    x[..., :G // 2] = 0; fr += [picture(x)] * 10; key.append(("왼쪽 절반 지움", picture(x)))
    go(210); key.append((f"{round(210 * W.k)}걸음 뒤", picture(x))); fr += [fr[-1]] * 12
    pal = [i.quantize(128) for i in fr]
    pal[0].save(OUT / "healing.gif", save_all=True, append_images=pal[1:], duration=60, loop=0)
    key.append(("목표 그림", picture(target)))
    fig, ax = plt.subplots(1, 8, figsize=(18, 2.8))
    for a, (t, im) in zip(ax, key): a.imshow(im); a.set_title(t); a.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "growth_steps.png", dpi=110)

if __name__ == "__main__":
    t = W.target(dev); print("실행", args.run, "있는 단계", STAGES)
    if "heal" not in STAGES: print("주의: 회복 단계를 아직 배우지 않은 모델입니다. 최종 결과가 아닙니다.")
    for j in args.only or ("gif", "quality", "longrun"): globals()[j](t)
