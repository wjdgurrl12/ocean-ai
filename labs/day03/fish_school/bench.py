"""속도 측정. 계산과 그리기를 따로 잰다(예열 3회, 동기화, 20회 반복, 중앙값·최소·최대).

PC에서 실행: python bench.py          (1천·1만·10만 마리. 서버는 server.py가 이 파일을 부른다)
떼를 이룬 뒤의 상태를 재야 이웃 수가 실제와 같다. 떼 만들기(5초 분량)는 GPU에서 한 번 하고
그 상태를 CPU에도 똑같이 넘겨 두 장치가 같은 장면에서 출발하게 한다.
"""
import csv
import hashlib
import os
import platform
import statistics
import subprocess
import time

import torch

import sea
from render import Painter
from school import School

LIMIT = 1000 / 30
SETTLE = 150
LOCK = sea.HERE.parent / ".gpu_measuring"      # PC에서 다른 세션과 GPU를 나눠 쓰는 약속


def rule_id():
    """계산식 식별값: school.py 내용이 한 글자라도 다르면 달라진다(줄바꿈 방식은 무시)."""
    return hashlib.sha256((sea.HERE / "school.py").read_text(encoding="utf-8").encode()).hexdigest()[:10]


def start_id(data, school):
    """장면 식별값: 장애물 지도, 마릿수, 처음 위치가 같으면 PC와 서버에서 같은 값이 나온다."""
    h = hashlib.sha256(data["water"].tobytes())
    h.update(str(school.n).encode())
    h.update(school.pos.cpu().numpy().astype("<f4").tobytes())
    return h.hexdigest()[:10]


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":")[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def cpu_busy():
    """측정 직전 컴퓨터 전체의 CPU 사용률(%). 다른 작업이 함께 도는지 알아보는 값이다."""
    try:
        import psutil
        return round(psutil.cpu_percent(1))
    except ImportError:
        return round(100 * os.getloadavg()[0] / os.cpu_count())


def gpus_busy(skip=None):
    """GPU 번호:사용률(%). skip은 우리가 쓰는 번호로, 방금 끝난 우리 계산이 섞이므로 뺀다."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        rows = [l.split(", ") for l in out.strip().splitlines()]
        return " ".join(f"{i}:{u}" for i, u in rows if i != skip)
    except OSError:
        return ""


def timed(func, device, repeat):
    wait = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for _ in range(3):
        func()
    wait()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeat):
        wait()
        t = time.perf_counter_ns()
        func()
        wait()
        times.append((time.perf_counter_ns() - t) / 1e6)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else 0
    return statistics.median(times), min(times), max(times), peak


class Bench:
    def __init__(self, where, repeat=20, settle=SETTLE):
        self.data, self.where, self.repeat, self.settle = sea.load(), where, repeat, settle
        self.path = sea.HERE / f"timing_{where}.csv"
        self.rows = []
        self.mine = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        self.at_start = gpus_busy()        # 우리 계산을 시작하기 전의 모든 GPU
        print("시작 전 GPU 사용률:", self.at_start, flush=True)

    def measure(self, n, device):
        s = School(self.data, n, "cuda" if torch.cuda.is_available() else "cpu")
        first = start_id(self.data, s)
        for _ in range(self.settle):
            s.step()
        if s.device.type != device:
            c = School(self.data, n, device)
            c.pos, c.vel, c.id, c.time = s.pos.to(device), s.vel.to(device), s.id.to(device), s.time
            s = c
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        painter = Painter(self.data, s)
        busy = dict(cpu_busy=cpu_busy(), other_gpus=gpus_busy(self.mine), gpus_at_start=self.at_start)
        step, draw = timed(s.step, device, self.repeat), timed(lambda: painter.draw(s), device, self.repeat)
        assert s.stuck() == 0, "장애물 안에 물고기가 있다"
        row = dict(where=self.where, device=device, n=n, neighbors=round(float(s.sums[:, 0].mean()), 1))
        for name, r in (("calc", step), ("draw", draw)):
            row |= {f"{name}_ms": round(r[0], 2), f"{name}_min": round(r[1], 2), f"{name}_max": round(r[2], 2)}
        row |= dict(peak_MiB=round(max(step[3], draw[3])) if device == "cuda" else "",
                    repeat=self.repeat, threads=torch.get_num_threads(), torch=torch.__version__,
                    hardware=torch.cuda.get_device_name() if device == "cuda" else cpu_name(),
                    start_id=first, rule_id=rule_id(), **busy)
        self.rows.append(row)
        self.save()                    # 중간에 끊겨도 잰 것은 남는다
        print(f"{device:4} {n:>9,}마리  계산 {row['calc_ms']:8.2f} ms  그리기 {row['draw_ms']:7.2f} ms  "
              f"이웃 {row['neighbors']}  다른 작업: CPU {busy['cpu_busy']}%, 다른 GPU {busy['other_gpus'] or '없음'}", flush=True)
        return row

    def save(self):
        with open(self.path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, self.rows[0])
            w.writeheader()
            w.writerows(sorted(self.rows, key=lambda r: (r["device"], r["n"])))

    def run(self, device, sizes):
        """크기별로 재고, 계산 중앙값이 1/30초 이하인 최대 마릿수를 3% 간격까지 좁힌다."""
        good = bad = None
        for n in sizes:
            try:
                ms = self.measure(n, device)["calc_ms"]
            except torch.cuda.OutOfMemoryError:
                print(f"{n:,}마리는 GPU 메모리가 모자라 여기서 멈춘다")
                break
            if ms <= LIMIT:
                good = n
            else:
                bad = bad or n
            if ms > 3000:
                break
        while good and bad and good < bad and bad / good > 1.03:
            n = int(round((good * bad) ** .5, -2 if good < 1e5 else -3))
            if n in (good, bad):
                break
            if self.measure(n, device)["calc_ms"] <= LIMIT:
                good = n
            else:
                bad = n
        more = "" if bad else " 이상(더 큰 수는 재지 않음)"
        print(f"==> {device}: 1/30초 안에 계산되는 최대 {good or 0:,}마리{more}", flush=True)


if __name__ == "__main__":
    LOCK.open("x").close()             # 이미 있으면 다른 세션이 측정 중이므로 여기서 멈춘다
    try:
        b = Bench("pc")
        for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
            b.run(dev, [1_000, 10_000, 100_000])
    finally:
        LOCK.unlink()
