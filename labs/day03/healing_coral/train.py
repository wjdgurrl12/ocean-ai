"""1단계 자라기 → 2단계 모양 유지 → 3단계 지운 뒤 회복.

같은 명령을 다시 실행하면 저장한 곳부터 이어 간다. 멈추기: Ctrl+C, kill, 또는 runs/이름/STOP 파일 만들기.
서버: CUDA_VISIBLE_DEVICES=3 python train.py --preset big --run big
"""
import argparse, csv, json, os, signal, time
from nca import HERE, NCA, OLD, PLACES, PRESETS, SERVER, World, error, pick_device, run, train_step   # torch보다 먼저
import numpy as np
import torch
from PIL import Image

STAGES = ["grow", "persist", "heal"]
PC_FLAG = HERE.parent / ".gpu_measuring"           # 이 PC의 두 작업이 GPU를 나눠 쓰는 약속. 서버에서는 쓰지 않는다.
stop = False

def ask_stop(*_):
    global stop
    stop = True; print("멈춤 요청을 받음. 저장하고 끝냅니다.", flush=True)

def save(obj, path):
    tmp = path.with_suffix(".tmp"); torch.save(obj, tmp); os.replace(tmp, path)   # 저장 도중 끊겨도 앞 파일이 남는다

def parse():
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--run", help="결과 폴더 이름(runs/이름). 안 쓰면 preset 이름")
    for k, h in dict(size="산호 그림 한 변", pad="바깥 여백", channels="칸마다 가진 숫자 수(5 이상)", hidden="규칙의 중간 크기", batch="한 번에 키우는 수", pool="보관함 크기").items():
        p.add_argument(f"--{k}", type=int, help=h)
    p.add_argument("--coral", choices=PLACES); p.add_argument("--segments", type=int, help="메모리가 모자라면 늘린다(시간이 더 걸린다)")
    p.add_argument("--steps", type=int, nargs=2, metavar=("최소", "최대"), help="학습 1회의 걸음 수")
    p.add_argument("--iters", type=int, nargs=3, metavar=("자라기", "유지", "회복"))
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--min-free-gb", type=float, default=24, help="서버에서 시작하는 데 필요한 빈 GPU 메모리")
    p.add_argument("--probe", action="store_true", help="저장하지 않고 짧게 돌려 시간과 메모리만 잰다")
    a = p.parse_args(); a.run = a.run or a.preset
    given = {k: getattr(a, k) for k in PRESETS["small"] if getattr(a, k) is not None}
    d = HERE / "runs" / a.run; f = d / "config.json"; cfg = {**PRESETS[a.preset], **given}
    if f.exists() and not a.probe:
        old = {**OLD, **json.loads(f.read_text(encoding="utf-8"))}
        if old != cfg: raise SystemExit(f"runs/{a.run}은 다른 설정으로 시작했습니다.\n저장된 설정: {old}\n이번 설정:   {cfg}\n새 설정은 --run 에 다른 이름을 쓰세요.")
    if cfg["channels"] < 5 or min(cfg["iters"]) < 1 or cfg["batch"] < 4 or cfg["pool"] < cfg["batch"]:
        raise SystemExit("channels는 5 이상, batch는 4 이상, pool은 batch 이상, 학습 횟수는 1 이상이어야 합니다.")
    return a, cfg, d

def preview(path, target, *xs):
    """왼쪽부터 목표, 학습한 걸음만큼 자란 모습, 상처 직후, 회복 뒤. VS Code에서 눌러 바로 볼 수 있다."""
    bg = torch.tensor([6, 40, 61], device=target.device).view(3, 1, 1) / 255
    im = torch.cat([x[0, :3] + (1 - x[0, 3:4].clamp(0, 1)) * bg for x in (target, *xs)], 2).clamp(0, 1)
    im = Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)); im.resize((im.width * 4, im.height * 4), Image.NEAREST).save(path)

def validate(model, w, target, path):
    """고정된 시험: 자란 직후, 오래 둔 뒤, 상처에서 회복한 뒤 오차의 평균. 평가용 위치·크기의 상처는 쓰지 않는다."""
    dev = target.device; devs = [0] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):      # 학습의 무작위 순서를 건드리지 않는다
        torch.manual_seed(777); rng = np.random.default_rng(777)
        x = run(model, w.start(8, dev), w.steps[1]); shown = x; x = run(model, x, max(0, w.grow - w.steps[1])); a = error(x, target).mean().item()
        b = error(run(model, x, w.grow * 3), target).mean().item()
        k, _ = w.circles(rng, 8, dev); y = run(model, x * k, w.grow); c = error(y, target).mean().item()
        preview(path, target, shown, x * k, y)
    return a, b, c

def make_batch(s, pool, w, target, n, rng):
    dev = target.device
    if s == 0: return None, w.start(n, dev)
    idx = torch.from_numpy(rng.choice(len(pool), n, replace=False)).to(dev); x = pool[idx]
    order = error(x, target).argsort(descending=True); idx, x = idx[order], x[order].clone()
    x[:1] = w.start(1, dev)                        # 가장 못 그린 것은 씨앗으로 바꿔 자라기를 잊지 않게 한다
    if s == 2:                                     # 가장 잘 그린 약 3/8에 상처를 낸다
        h = max(1, n * 3 // 8); x[-h:] *= w.circles(rng, h, dev)[0]
    return idx, x

def probe(cfg, w, target, model, opt):
    pool = w.start(cfg["pool"], target.device); rng = np.random.default_rng(0); hi = w.steps[1]; ts = []
    sync = torch.cuda.synchronize if target.device.type == "cuda" else (lambda: None)
    for i in range(13):
        sync(); t = time.perf_counter(); _, x = make_batch(2, pool, w, target, cfg["batch"], rng)
        train_step(model, opt, x, target, hi, cfg["segments"]); sync()
        if i >= 3: ts.append(time.perf_counter() - t)
    med = float(np.median(ts)); mean = med * sum(w.steps) / 2 / hi
    print(f"예열 3회 뒤 10회: 가장 긴 {hi}걸음 학습 1회 중앙값 {med:.3f}초 (최소 {min(ts):.3f}, 최대 {max(ts):.3f})")
    if target.device.type == "cuda": print(f"GPU 최고 메모리 {torch.cuda.max_memory_allocated()/2**30:.2f} GB (torch가 잡아 둔 양 {torch.cuda.max_memory_reserved()/2**30:.2f} GB)")
    print(f"전체 {sum(cfg['iters'])}회 예상 시간 약 {mean*sum(cfg['iters'])/3600:.2f}시간 (평균 걸음 수로 계산한 추정, 중간 시험·저장 시간 제외)")

def main():
    a, cfg, d = parse(); dev = pick_device(a.min_free_gb)
    print("설정", cfg, "장치", dev, flush=True)
    torch.manual_seed(0); w = World(cfg); target = w.target(dev)
    model = NCA(cfg["channels"], cfg["hidden"]).to(dev); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    print("규칙의 파라미터", sum(p.numel() for p in model.parameters()), "격자", w.grid, "걸음", w.steps, f"빈 화면 오차 {(target ** 2).mean().item():.4f}", flush=True)
    if a.probe: return probe(cfg, w, target, model, opt)
    d.mkdir(parents=True, exist_ok=True); (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8"); (d / "STOP").unlink(missing_ok=True)
    signal.signal(signal.SIGINT, ask_stop); signal.signal(signal.SIGTERM, ask_stop)
    ends = np.cumsum(cfg["iters"]); total = int(ends[-1]); n = cfg["batch"]
    it, best, pool, rng = 0, float("inf"), w.start(cfg["pool"], dev), np.random.default_rng(0); ck = d / "checkpoint.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=True)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); it, best, pool = c["it"], c.get("best", best), c["pool"].float()
        rng = np.random.default_rng(it); torch.manual_seed(it); print(f"{it}회부터 이어서 시작", flush=True)
    def checkpoint():
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise SystemExit(f"멈춤: {it}회에서 규칙이 망가졌습니다(NaN). 망가진 값은 저장하지 않았습니다. 다시 실행하면 앞 저장부터 이어 갑니다.")
        save(dict(model=model.state_dict(), opt=opt.state_dict(), it=it, best=best, pool=pool.half()), ck)
    def table(name, head):
        f = open(d / name, "a", newline="", encoding="utf-8"); wr = csv.writer(f)
        if f.tell() == 0: wr.writerow(head)
        return lambda row: (wr.writerow(row), f.flush())
    log = table("train_log.csv", ["iter", "stage", "loss", "sec_per_iter"]); vlog = table("val_log.csv", ["iter", "stage", "err_grown", "err_long", "err_healed", "score", "best"])
    t0 = time.perf_counter(); acc = []; every = min(100, max(1, total // 5))
    while it < total and not stop:
        if not SERVER and PC_FLAG.exists():
            checkpoint(); print(it, "PC에서 속도 측정 중이라 기다림", flush=True); torch.cuda.empty_cache()
            while PC_FLAG.exists() and not stop: time.sleep(2)
            t0 = time.perf_counter(); acc = []; continue
        s = int(np.searchsorted(ends, it, side="right"))
        lr = 2e-3 if it < ends[0] + cfg["iters"][1] // 5 else (6e-4 if it < ends[1] + cfg["iters"][2] // 2 else 2e-4)
        for g in opt.param_groups: g["lr"] = lr
        idx, x = make_batch(s, pool, w, target, n, rng)
        x, each = train_step(model, opt, x, target, int(rng.integers(w.steps[0], w.steps[1] + 1)), cfg["segments"])
        if s: pool[idx] = x
        acc.append(each.mean()); it += 1
        if it % every == 0 or it == total:
            loss = torch.stack(acc).mean().item(); sec = (time.perf_counter() - t0) / len(acc)
            log([it, STAGES[s], f"{loss:.6f}", f"{sec:.3f}"])
            print(f"{time.strftime('%H:%M:%S')} {it}/{total} {STAGES[s]} 오차 {loss:.5f}  1회 {sec:.3f}초  남은 시간 약 {(total-it)*sec/60:.0f}분", flush=True)
            acc = []; t0 = time.perf_counter()
        if it in ends: checkpoint(); save(model.state_dict(), d / f"model_{STAGES[s]}.pt")
        if it % a.save_every == 0 or it == total:
            v = validate(model, w, target, d / "preview.png"); score = sum(v) / 3
            if s == 2 and score < best: best = score; save(model.state_dict(), d / "best_heal.pt")
            vlog([it, STAGES[s], *(f"{e:.6f}" for e in v), f"{score:.6f}", f"{best:.6f}"])
            print(f"   시험 {it}: 자란 뒤 {v[0]:.5f}, 오래 둔 뒤 {v[1]:.5f}, 회복 뒤 {v[2]:.5f}", flush=True)
            checkpoint(); acc = []; t0 = time.perf_counter()
        if (d / "STOP").exists(): ask_stop()
    checkpoint(); (d / "STOP").unlink(missing_ok=True)
    if dev == "cuda": print(f"GPU 최고 메모리 {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
    print("전체 완료" if it >= total else f"{it}회에서 저장하고 멈춤. 같은 명령으로 이어 갑니다.", flush=True)

if __name__ == "__main__":
    main()
