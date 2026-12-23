"""같은 학습 1회(64칸 격자, 64걸음, 규칙 8,320개)를 CPU와 GPU에서 잰다. 예열 3회, 동기화, 10회 반복.

수업 노트북 measure()와 같은 방식. PC는 timing_pc.csv, 서버는 timing_server.csv로 저장한다.
사진을 쓰지 않고 정해진 무작위 그림으로 재므로 어느 컴퓨터에서나 같은 작업이다.
"""
import argparse, csv, os, statistics, subprocess, time
from nca import HERE, NCA, SERVER, pick_device, train_step   # torch보다 먼저
import torch

FLAG = HERE.parent / ".gpu_measuring"
STEPS, GRID = 64, 64

def gpu_busy():
    ids = ["-i", os.environ["CUDA_VISIBLE_DEVICES"]] if SERVER else []
    q = lambda: int(subprocess.check_output(["nvidia-smi", *ids, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True).split()[0])
    v = []
    for _ in range(5): time.sleep(1); v.append(q())
    print("측정 전 GPU 사용률(%)", v, flush=True)
    return statistics.median(v) >= 15

def measure(n, scope, reps):
    dev = "cuda" if scope == "GPU" else "cpu"
    torch.manual_seed(0)                            # CPU에서 만든 뒤 옮겨서 두 장치의 시작 값이 같다
    model = NCA(); torch.nn.init.normal_(model.fc2.weight, std=.001); x = torch.rand(n, 16, GRID, GRID).to(dev); target = torch.rand(1, 4, GRID, GRID).to(dev)
    model.to(dev); opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    wait = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    for _ in range(3): train_step(model, opt, x, target, STEPS)
    wait()
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        wait(); t = time.perf_counter_ns(); _, e = train_step(model, opt, x, target, STEPS); wait()
        ts.append((time.perf_counter_ns() - t) / 1e6)
        assert torch.isfinite(e).all() and len(e) == n       # 검산은 측정 구간 밖에서
    med = statistics.median(ts)
    return dict(machine="server" if SERVER else "pc", batch=n, scope=scope, warmup=3, reps=reps, ms=round(med, 2), low=round(min(ts), 2), high=round(max(ts), 2),
                per_s=round(1000 * n / med, 3), peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else "",
                cpu_threads=torch.get_num_threads(), gpu=torch.cuda.get_device_name(), torch=torch.__version__)

def plot(rows, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    ko = "Malgun Gothic" in {f.name for f in fm.fontManager.ttflist}      # 서버에 한글 글꼴이 없으면 영어로 쓴다
    if ko: plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    T = (["학습 1회 시간 (점: 중앙값, 막대: 최소~최대)", "초 (낮을수록 빠름)", "1초에 학습한 그림 수", "장/초 (높을수록 빠름)", "배치 크기 (한 번에 키우는 산호 수)"] if ko else
         ["One training step (dot: median, bar: min-max)", "seconds", "Images trained per second", "images/s", "batch size"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); sizes = sorted({q["batch"] for q in rows})
    for s, c in (("CPU", "#2a78d6"), ("GPU", "#1baf7a")):
        r = [q for q in rows if q["scope"] == s]
        if not r: continue
        b = [q["batch"] for q in r]; m = [q["ms"] / 1000 for q in r]
        ax[0].errorbar(b, m, [[(q["ms"] - q["low"]) / 1000 for q in r], [(q["high"] - q["ms"]) / 1000 for q in r]], color=c, lw=2, marker="o", ms=8, capsize=3)
        ax[1].plot(b, [q["per_s"] for q in r], color=c, lw=2, marker="o", ms=8, label=s)
        for a, v, t in ((ax[0], m[-1], f"{s} {m[-1]:.2f}"), (ax[1], r[-1]["per_s"], f"{s} {r[-1]['per_s']:.1f}")):
            a.annotate(t, (b[-1], v), xytext=(-6, 10), textcoords="offset points", ha="right")
    ax[0].set(title=T[0], ylabel=T[1]); ax[1].set(title=T[2], ylabel=T[3])
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks(sizes, sizes); a.minorticks_off(); a.set_xlabel(T[4]); a.margins(y=.15); a.set_ylim(0)
        a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
    ax[1].legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(path, dpi=130)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16]); p.add_argument("--reps", type=int, default=10)
    p.add_argument("--cpu-threads", type=int, default=8 if SERVER else 0, help="서버는 공용이라 기본 8개만 쓴다. 0이면 torch 기본값")
    p.add_argument("--out", default="timing_server" if SERVER else "timing_pc"); a = p.parse_args()
    if pick_device() != "cuda": raise SystemExit("GPU가 없어 측정하지 않습니다.")
    if a.cpu_threads: torch.set_num_threads(a.cpu_threads)
    mine = False
    try:
        if not SERVER:
            while not mine:
                try: os.close(os.open(FLAG, os.O_CREAT | os.O_EXCL)); mine = True
                except FileExistsError: print("다른 측정이 끝나기를 기다림", flush=True); time.sleep(10)
        for i in range(12):
            if not gpu_busy(): break
            time.sleep(10)
        else: raise SystemExit("GPU가 비지 않아 측정하지 않았습니다.")
        rows = []
        for n in a.sizes:
            for scope in ("GPU", "CPU"):
                try: r = measure(n, scope, a.reps)
                except torch.cuda.OutOfMemoryError: print(n, scope, "메모리 부족으로 제외"); continue
                finally: torch.cuda.empty_cache()
                rows.append(r); print(r["batch"], scope, r["ms"], r["low"], r["high"], r["peak_MiB"], flush=True)
    finally:
        if mine: FLAG.unlink()
    with open(HERE / f"{a.out}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    try: plot(rows, HERE / f"{a.out}.png")
    except ImportError: print("matplotlib이 없어 그래프는 건너뜁니다. CSV는 저장했습니다.")

if __name__ == "__main__":
    main()
