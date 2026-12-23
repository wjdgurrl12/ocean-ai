"""배운 규칙, 목표 그림, 측정 결과를 넣어 인터넷 없이 열리는 runs/이름/coral.html을 만든다. 사용: python build_html.py --run big

회복 오차표(recovery_summary.csv)는 evaluate.py를 먼저 실행해야 들어간다.
"""
import argparse, base64, csv, json
import numpy as np
from nca import HERE, World, load_model, load_run, stages_of

p = argparse.ArgumentParser(); p.add_argument("--run", default="small"); p.add_argument("--stages", nargs="+", help="이 단계만 넣는다")
a = p.parse_args(); d, cfg = load_run(a.run); w = World(cfg)
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()
rows = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig"))) if f.exists() else None
models = {}
for k in a.stages or stages_of(d):
    s = load_model(d, cfg, k).state_dict()
    models[k] = b64(np.concatenate([s[n].numpy().ravel() for n in ("fc1.weight", "fc1.bias", "fc2.weight")]))
rec = [r for r in rows(d / "recovery_summary.csv") or [] if r["model"] == "heal"] if "heal" in models else []
# 절반 자르기는 방향마다 결과가 크게 달라 평균 내지 않고 따로 보여 준다
each = [r for r in rows(d / "recovery_each.csv") or [] if r["model"] == "heal" and r["wound"] == "half"]
if rec and each:
    blank = (w.target() ** 2).mean().item(); rec = [r for r in rec if r["wound"] != "half"]; med = lambda q, k: float(np.median([float(r[k]) for r in q]))
    for side in ("위", "오른쪽", "왼쪽", "아래"):
        q = [r for r in each if r["center_row/col/radius"] == side]
        good = sum(bool(r["recovered"]) and float(r["recovered"]) >= .9 and float(r["err_healed"]) < .1 * blank for r in q)
        rec.append(dict(wound=side, n=len(q), err_after_wound=med(q, "err_after_wound"), err_healed=med(q, "err_healed"), n_recovered=good))
timing = [dict(name=n, rows=r) for n, f in (("이 PC", "timing_pc.csv"), ("학교 서버", "timing_server.csv")) if (r := rows(HERE / f))]
data = dict(grid=w.grid, pad=w.pad, channels=cfg["channels"], hidden=cfg["hidden"], seed=w.seed, steps=w.steps, trial="heal" not in models,
            target=b64(w.target()[0].permute(1, 2, 0).numpy()), models=models, recovery=rec or None, timing=timing)
html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
(d / "coral.html").write_text(html, encoding="utf-8")
print(f"runs/{d.name}/coral.html", len(html) // 1024, "KB, 들어간 단계:", *models)
