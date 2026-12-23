"""수중 사진에서 물고기(범주 6)를 칠하는 AI를 학습하고, 게임 사진의 답을 만든다.

서버 실행 예 (배정받은 GPU 번호 한 개만 적는다):
  CUDA_VISIBLE_DEVICES=1 python train_fish.py

만드는 파일
  fish_model.pt    검증 점수가 가장 좋았던 모델
  train_log.csv    에폭별 손실과 검증 점수
  ai_masks/*.png   게임 사진에서 AI가 물고기라고 칠한 곳
  ai_points.csv    AI가 한 번만 클릭한다면 고를 자리와 IoU
  test_score.json  시험용 사진 점수 (학습이 끝난 뒤 한 번만 계산)

IoU: AI가 칠한 곳과 정답이 겹친 정도. 0이면 전혀 안 겹치고 1이면 똑같다.
"""
import argparse
import csv
import io
import json
import os
import platform
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "SUIM.zip"
FISH = 6
W, H = 640, 480
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device():
    if platform.system() == "Linux" and os.environ.get("CUDA_VISIBLE_DEVICES") not in {"1", "2", "3"}:
        raise SystemExit("배정받은 GPU 한 장을 정해 실행하세요. 예: CUDA_VISIBLE_DEVICES=1 python train_fish.py")
    if not torch.cuda.is_available():
        raise SystemExit("GPU를 찾지 못했습니다. PyTorch 설치와 GPU 번호를 확인하세요.")
    free, total = (v / 2**30 for v in torch.cuda.mem_get_info())
    print(f"{torch.cuda.get_device_name()} | 빈 메모리 {free:.1f} / {total:.1f} GiB", flush=True)
    return torch.device("cuda")


def load(ids, folder):
    """사진과 정답을 640x480으로 맞춰 메모리에 올린다."""
    photos = torch.empty((len(ids), 3, H, W), dtype=torch.uint8)
    masks = torch.empty((len(ids), 1, H, W), dtype=torch.uint8)
    with ZipFile(ARCHIVE) as z:
        for i, pid in enumerate(ids):
            im = Image.open(io.BytesIO(z.read(f"SUIM/{folder}/images/{pid}.jpg"))).convert("RGB")
            photos[i] = torch.from_numpy(np.array(im.resize((W, H), Image.BILINEAR))).permute(2, 0, 1)
            m = Image.open(io.BytesIO(z.read(f"SUIM/{folder}/masks/{pid}.bmp"))).resize((W, H), Image.NEAREST)
            masks[i, 0] = torch.from_numpy((np.asarray(m) == FISH).astype(np.uint8))
    return photos, masks


def augment(x, y):
    """좌우 뒤집기, 확대와 이동, 밝기와 색 바꾸기. 사진마다 다르게 적용한다."""
    n, dev = len(x), x.device
    scale = torch.empty(n, device=dev).uniform_(0.5, 1.1)      # 1보다 작으면 확대
    flip = (torch.rand(n, device=dev) < 0.5).float() * -2 + 1
    room = (1 - scale).clamp(min=0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = scale * flip, scale
    theta[:, 0, 2] = (torch.rand(n, device=dev) * 2 - 1) * room
    theta[:, 1, 2] = (torch.rand(n, device=dev) * 2 - 1) * room
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="reflection", align_corners=False)
    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.85, 1.15) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    mid = x.mean((1, 2, 3), keepdim=True)
    contrast = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    return (((x - mid) * contrast + mid) * gain).clamp(0, 1), y


def build(pretrained):
    weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
    model = deeplabv3_resnet50(weights=weights, weights_backbone=None, aux_loss=True)
    model.classifier[-1] = torch.nn.Conv2d(256, 1, 1)
    model.aux_classifier[-1] = torch.nn.Conv2d(256, 1, 1)
    return model


def loss_of(logit, y):
    logit = logit.float()
    p = logit.sigmoid()
    dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logit, y) + dice.mean()


class Runner:
    def __init__(self, model, device, batch):
        self.model, self.device, self.batch = model, device, batch
        self.mean, self.std = MEAN.to(device), STD.to(device)
        # bfloat16을 직접 지원하는 GPU(서버)에서만 빠른 계산을 쓴다
        self.amp = torch.cuda.is_bf16_supported(including_emulation=False)

    def forward(self, x):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            return self.model((x - self.mean) / self.std)

    @torch.no_grad()
    def predict(self, photos):
        self.model.eval()
        out = [self.forward(photos[i:i + self.batch].to(self.device).float() / 255)["out"].float().sigmoid().cpu()
               for i in range(0, len(photos), self.batch)]
        return torch.cat(out)


def score(prob, masks):
    """사진 전체를 합친 IoU, 정밀도, 재현율"""
    p, y = prob > 0.5, masks.bool()
    both, either = int((p & y).sum()), int((p | y).sum())
    return dict(iou=both / max(either, 1), precision=both / max(int(p.sum()), 1), recall=both / max(int(y.sum()), 1))


def game_answers(runner, ids, out):
    photos, masks = load(ids, "train_val")
    prob = runner.predict(photos)
    folder = out / "ai_masks"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(ARCHIVE) as z:
        for i, pid in enumerate(ids):
            w, h = Image.open(io.BytesIO(z.read(f"SUIM/train_val/images/{pid}.jpg"))).size
            Image.fromarray((prob[i, 0] > 0.5).numpy().astype(np.uint8) * 255).resize((w, h), Image.NEAREST).save(folder / f"{pid}.png")
            # 주변까지 물고기라고 믿는 정도가 가장 높은 한 점
            near = F.avg_pool2d(prob[i:i + 1], 21, stride=1, padding=10, count_include_pad=False)[0, 0]
            k = int(near.argmax())
            rows.append([pid, round((k % W + 0.5) / W, 5), round((k // W + 0.5) / H, 5),
                         round(float(near.max()), 4), round(score(prob[i:i + 1], masks[i:i + 1])["iou"], 4)])
    with open(out / "ai_points.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["id", "x_ratio", "y_ratio", "confidence", "iou"], *rows])
    print("게임 사진 평균 IoU", round(float(np.mean([r[4] for r in rows])), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--limit", type=int, default=0, help="시험 실행용: 사진을 이만큼만 쓴다")
    ap.add_argument("--no-pretrained", action="store_true", help="시험 실행용: 사전학습 가중치를 받지 않는다")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    device = pick_device()
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    a.out.mkdir(parents=True, exist_ok=True)

    split = json.loads((HERE / "split.json").read_text(encoding="utf-8"))
    assert not set(split["train"] + split["val"]) & set(split["game"] + split["excluded"])
    cut = a.limit or None
    x, y = load(split["train"][:cut], "train_val")
    vx, vy = load(split["val"][:cut], "train_val")
    print(f"학습 {len(x)}장, 검증 {len(vx)}장", flush=True)

    model = build(not a.no_pretrained).to(device)
    runner = Runner(model, device, a.batch)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    steps = len(x) // a.batch
    if steps < 1:
        raise SystemExit("사진 수가 batch보다 적습니다.")
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.1)
    best, log = -1.0, []
    for epoch in range(1, a.epochs + 1):
        began, total = time.perf_counter(), 0.0
        model.train()
        order = torch.randperm(len(x))
        for s in range(steps):
            pick = order[s * a.batch:(s + 1) * a.batch]
            bx, by = augment(x[pick].to(device).float() / 255, y[pick].to(device).float())
            out = runner.forward(bx)
            loss = loss_of(out["out"], by) + 0.4 * loss_of(out["aux"], by)
            if not torch.isfinite(loss):
                raise SystemExit(f"{epoch}에폭에서 손실이 숫자가 아닙니다. --lr을 낮춰 다시 실행하세요.")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            total += loss.item()
        val = score(runner.predict(vx), vy)
        took = time.perf_counter() - began
        mark = val["iou"] > best
        if mark:
            best = val["iou"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val}, a.out / "fish_model.pt")
        log.append([epoch, round(total / steps, 4), *(round(v, 4) for v in val.values()), round(took, 1)])
        with open(a.out / "train_log.csv", "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["epoch", "loss", "val_iou", "val_precision", "val_recall", "seconds"], *log])
        print(f"{epoch}/{a.epochs} 손실 {total / steps:.3f} 검증 IoU {val['iou']:.3f}{' (최고)' if mark else ''} | "
              f"{took:.0f}초, 남은 시간 약 {took * (a.epochs - epoch) / 60:.0f}분, "
              f"GPU 최고 {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)

    saved = torch.load(a.out / "fish_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    print("가장 좋은 에폭", saved["epoch"])
    game_answers(runner, split["game"], a.out)
    names = split["test_clean"] + split["test_similar"]
    tx, ty = load(names, "TEST")
    prob, clean = runner.predict(tx), len(split["test_clean"])
    result = dict(all=score(prob, ty), clean=score(prob[:clean], ty[:clean]),
                  n_all=len(names), n_clean=clean, best_epoch=saved["epoch"], val=saved["val"])
    (a.out / "test_score.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("시험용 IoU", {k: round(result[k]["iou"], 3) for k in ("all", "clean")})


if __name__ == "__main__":
    main()
