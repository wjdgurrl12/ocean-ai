"""신경 세포 자동자(NCA). 방법 참고: Mordvintsev 등, Growing Neural Cellular Automata (Distill, 2020).

칸마다 숫자를 여러 개(기본 16개) 가진다: 색 3, 투명도(살아 있는 정도) 1, 나머지는 세포끼리 쓰는 숨은 신호.
모든 칸이 같은 작은 규칙으로 이웃 3x3만 보고 자기 값을 고친다. 기본 크기의 규칙은 파라미터 8,320개다.
"""
import json, os, sys
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # nvidia-smi의 번호와 맞춘다. torch보다 먼저 정해야 한다.
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from PIL import Image

HERE = Path(__file__).resolve().parent
SERVER = sys.platform.startswith("linux")
FIRE = 0.5
# size: 산호 그림 한 변, pad: 바깥 여백, iters: 자라기/유지/회복 학습 횟수
# steps: 학습 1회의 걸음 수(최소, 최대). segments: 되짚기를 몇 토막으로 나눌지(클수록 메모리는 줄고 시간은 는다)
PRESETS = {
    "tiny":  dict(coral="fan", size=24, pad=4,  channels=8,  hidden=32,  batch=4, pool=16,  steps=[40, 56],   segments=2, iters=[6, 6, 8]),
    "small": dict(coral="branch", size=48, pad=8, channels=16, hidden=128, batch=8, pool=512, steps=[64, 96], segments=1, iters=[1500, 2500, 6000]),
    "big":   dict(coral="fan", size=96, pad=16, channels=32, hidden=256, batch=8, pool=512, steps=[160, 224], segments=4, iters=[4000, 8000, 24000]),
}
OLD = dict(coral="branch", steps=[64, 96], segments=1)       # 처음 PC 학습의 설정 파일에 없던 항목
# 산호마다 씨앗 자리(줄기)와, 학습에 쓰지 않을 오른쪽 구역의 시작. 그림 크기에 대한 비율이다.
PLACES = {"fan": dict(seed=(85 / 96, 61 / 96), held=.72), "soft": dict(seed=(74 / 96, 40 / 96), held=.72), "branch": dict(seed=(28 / 48, 20 / 48), held=34 / 48)}

def pick_device(min_free_gb=0, server=SERVER, env=None):
    """서버(Linux)에서는 허락된 GPU 1장만 쓴다. 조건이 하나라도 어긋나면 멈춘다."""
    if not server:
        return "cuda" if torch.cuda.is_available() else "cpu"
    v = os.environ.get("CUDA_VISIBLE_DEVICES") if env is None else env
    if v not in ("1", "2", "3"):
        raise SystemExit(f"멈춤: CUDA_VISIBLE_DEVICES가 {v!r}입니다. 배정받은 번호 하나(1, 2, 3 중)를 붙여 실행하세요. 0번은 금지입니다.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit(f"멈춤: 보이는 GPU가 {torch.cuda.device_count()}장입니다. 정확히 1장이어야 합니다.")
    free, total = (b / 2**30 for b in torch.cuda.mem_get_info())
    print(f"GPU {v}번 {torch.cuda.get_device_name()}: 빈 메모리 {free:.1f} / {total:.1f} GB", flush=True)
    if total - free > 2:
        raise SystemExit("멈춤: 이 GPU에서 이미 2GB 넘게 쓰고 있습니다. 다른 사람이 쓰는지 nvidia-smi로 확인하세요.")
    if free < min_free_gb:
        raise SystemExit(f"멈춤: 빈 메모리가 {min_free_gb}GB보다 적습니다.")
    return "cuda"

class World:
    """격자 크기에 따라 정해지는 값. 48칸 산호를 기준으로 비율을 맞춘다."""
    def __init__(self, cfg):
        self.cfg = cfg; self.pad = cfg["pad"]; self.size = cfg["size"]; self.grid = self.size + 2 * self.pad
        k = self.k = self.size / 48
        p = PLACES[cfg["coral"]]; self.seed = tuple(self.pad + round(v * self.size) for v in p["seed"])   # 줄기 자리
        self.held_col = self.pad + p["held"] * self.size          # 이 열부터 오른쪽이 중심인 상처는 학습에 쓰지 않는다
        self.train_r = (4 * k, 10 * k)             # 학습에 쓰는 상처 반지름
        self.big_r = (12 * k, 16 * k)              # 평가에만 쓰는 큰 상처
        self.steps = tuple(cfg["steps"])           # 씨앗의 신호가 가장 먼 가지까지 갈 만큼 길어야 한다
        self.grow = round(200 * k)

    def target(self, device="cpu"):
        f = HERE / f"targets/target_{self.cfg['coral']}_{self.size}.png"
        if not f.exists(): raise SystemExit(f"목표 그림이 없습니다: {f.name}. PC에서 python make_target.py --coral {self.cfg['coral']} --size {self.size} 로 만드세요.")
        t = np.array(Image.open(f)).astype(np.float32) / 255
        t[..., :3] *= t[..., 3:]                   # 색에 투명도를 곱해 둔다
        return F.pad(torch.from_numpy(t).permute(2, 0, 1), (self.pad,) * 4)[None].to(device)

    def start(self, n, device="cpu"):
        x = torch.zeros(n, self.cfg["channels"], self.grid, self.grid, device=device)
        x[:, 3:, self.seed[0], self.seed[1]] = 1
        return x

    def circles(self, rng, n, device, col=None, radius=None):
        """상처 자리는 0, 나머지는 1. 따로 정하지 않으면 학습에 쓰는 범위에서 뽑는다."""
        lo, hi = self.pad, self.grid - self.pad
        cy, cx = rng.uniform(lo, hi, n), rng.uniform(*(col or (lo, self.held_col)), n)
        r = rng.uniform(*(radius or self.train_r), n)
        return circle(cy, cx, r, self.grid, device), np.stack([cy, cx, r], 1)

def circle(cy, cx, r, grid, device="cpu"):
    cy, cx, r = (torch.as_tensor(np.atleast_1d(v), dtype=torch.float32, device=device).view(-1, 1, 1) for v in (cy, cx, r))
    g = torch.arange(grid, device=device, dtype=torch.float32)
    return ((g[None, :, None] - cy) ** 2 + (g[None, None, :] - cx) ** 2 > r ** 2).float()[:, None]

class NCA(nn.Module):
    def __init__(self, channels=16, hidden=128):
        super().__init__()
        self.ch = channels
        ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8
        self.register_buffer("kernel", torch.stack([ident, sx, sx.T]).repeat(channels, 1, 1)[:, None])
        self.fc1 = nn.Conv2d(channels * 3, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.fc2.weight)      # 처음에는 아무것도 바꾸지 않는 규칙에서 출발

    @staticmethod
    def alive(x):
        return F.max_pool2d(x[:, 3:4], 3, 1, 1) > 0.1

    def forward(self, x):
        before = self.alive(x)
        y = F.conv2d(x, self.kernel, padding=1, groups=self.ch)
        dx = self.fc2(F.relu(self.fc1(y)))
        fire = torch.rand_like(x[:, :1]) < FIRE     # 칸마다 절반 확률로만 움직인다
        x = x + dx * fire
        return x * (before & self.alive(x))

def error(x, target):
    return ((x[:, :4] - target) ** 2).mean((1, 2, 3))

def grow_steps(model, x, steps):
    for _ in range(steps): x = model(x)
    return x

def train_step(model, opt, x, target, steps, segments=1):
    """학습 1회: steps번 자라게 한 뒤 목표와 비교하고 규칙을 고친다.

    segments가 2 이상이면 중간 값을 다 기억하지 않고, 되짚을 때 토막마다 다시 계산한다. 결과는 같다.
    """
    opt.zero_grad(set_to_none=True)
    if segments == 1: x = grow_steps(model, x, steps)
    else:
        for part in np.diff(np.linspace(0, steps, segments + 1).round().astype(int)):
            x = checkpoint(grow_steps, model, x, int(part), use_reentrant=False)
    each = error(x, target)
    # 숨은 신호가 끝없이 커지지 않도록 아주 약한 벌점을 더한다.
    over = (x - x.clamp(-2, 2)).abs().mean()
    (each.mean() + 0.1 * over).backward()
    for p in model.parameters():
        p.grad /= p.grad.norm() + 1e-8
    opt.step()
    return x.detach(), each.detach()

@torch.no_grad()
def run(model, x, n):
    for _ in range(n): x = model(x)
    return x

# ---- 저장된 실행(runs/이름) 읽기 ----
MODEL_FILES = {"grow": ["model_grow.pt"], "persist": ["model_persist.pt"], "heal": ["best_heal.pt", "model_heal.pt"]}

def load_run(name):
    d = HERE / "runs" / name
    if not (d / "config.json").exists(): raise SystemExit(f"runs/{name}/config.json이 없습니다.")
    return d, {**OLD, **json.loads((d / "config.json").read_text(encoding="utf-8"))}

def stages_of(d):
    return [s for s, fs in MODEL_FILES.items() if any((d / f).exists() for f in fs)]

def load_model(d, cfg, stage, device="cpu"):
    f = next(d / f for f in MODEL_FILES[stage] if (d / f).exists())
    m = NCA(cfg["channels"], cfg["hidden"]).to(device)
    m.load_state_dict(torch.load(f, map_location=device, weights_only=True))
    return m.eval()
