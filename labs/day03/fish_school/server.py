"""학교 서버(Linux, 공용 GPU)에서 화면 없이 실행한다. 자세한 순서는 SERVER.md.

CUDA_VISIBLE_DEVICES=2 python server.py quick    1분짜리 시험
CUDA_VISIBLE_DEVICES=2 python server.py          검산 → 큰 측정 → 영상
CUDA_VISIBLE_DEVICES=2 python server.py gpu | cpu | video    한 부분만
"""
import os
import subprocess
import sys

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # GPU 번호를 nvidia-smi와 같게 한다(torch보다 먼저)
ALLOWED = ("1", "2", "3")                        # 0번은 쓰면 안 된다
NEED_FREE = 12                                   # 필요한 빈 메모리(GiB)
THREADS = 16                                     # 공용 서버라 CPU를 다 쓰지 않는다


def problem(asked, count, free_gib, used_mib, busy):
    """시작하면 안 되는 이유를 돌려준다. 괜찮으면 None."""
    if asked not in ALLOWED:
        return f"CUDA_VISIBLE_DEVICES가 {asked!r}입니다. 1, 2, 3 가운데 배정받은 번호 하나만 적으세요. 0번은 금지입니다."
    if count != 1:
        return f"보이는 GPU가 {count}장입니다. 정확히 1장이어야 합니다."
    if used_mib > 1000 or busy > 10:
        return f"GPU {asked}번을 다른 사람이 쓰는 것 같습니다(메모리 {used_mib} MiB, 사용률 {busy}%). 시작하지 않습니다."
    if free_gib < NEED_FREE:
        return f"빈 메모리가 {free_gib:.1f} GiB뿐입니다. {NEED_FREE} GiB 이상 필요합니다."


def guard():
    asked = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    why = problem(asked, 1, 99, 0, 0)            # 번호가 틀리면 GPU를 건드리기 전에 멈춘다
    if why:
        sys.exit("중단: " + why)
    out = subprocess.run(["nvidia-smi", "-i", asked, "--query-gpu=memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    try:
        used, busy = map(int, out.strip().split(","))
    except ValueError:
        sys.exit(f"중단: nvidia-smi로 GPU {asked}번을 확인하지 못했습니다. {out.strip()}")
    import torch
    count = torch.cuda.device_count()
    free = torch.cuda.mem_get_info()[0] / 2 ** 30 if count == 1 else 0
    why = problem(asked, count, free, used, busy)
    if why:
        sys.exit("중단: " + why)
    print(f"GPU {asked}번 {torch.cuda.get_device_name()}  빈 메모리 {free:.1f} GiB  torch {torch.__version__}", flush=True)


def work(part):
    import torch
    torch.set_num_threads(min(THREADS, os.cpu_count()))
    import check
    import record
    from bench import Bench
    if part == "quick":
        check.check_neighbors()
        b = Bench("server_quick", repeat=10, settle=30)
        b.run("cuda", [1_000, 100_000])
        b.measure(1_000, "cpu")
        record.main([(3000, 5, 30, 5)], "fish_school_quick")
        return
    if part == "all":
        check.check_neighbors()
        check.check_walls_and_shark()
    # CPU와 GPU 결과를 다른 파일에 두면 한쪽만 다시 재도 다른 쪽이 지워지지 않는다.
    if part in ("all", "gpu"):
        Bench("server_gpu").run("cuda", [1_000, 10_000, 100_000, 300_000, 1_000_000, 2_000_000, 5_000_000])
    if part in ("all", "video"):
        record.main([(3000, 20, 130, 70), (100_000, 10, 120, 60), (1_000_000, 10, 120, 60)], "fish_school_server")
    if part in ("all", "cpu"):
        Bench("server_cpu").run("cpu", [1_000, 10_000, 100_000, 1_000_000])


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part not in ("all", "quick", "gpu", "cpu", "video"):
        sys.exit("quick, gpu, cpu, video 가운데 하나를 적거나 비워 두세요.")
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    guard()
    work(part)
    print("모두 끝났습니다.")
