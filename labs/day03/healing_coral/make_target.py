"""고른 산호 1개를 오려 투명 배경의 작은 목표 그림(targets/target_산호_크기.png)으로 만든다.

fan: 붉은 부채산호. 밝기와 채도를 높여 보정한다.  soft: 붉은 연산호(예비). 같은 보정.
branch: 처음 시험에 쓴 가지 산호. 원래 색 그대로다.
먼저 find_coral.py와 find_branching.py를 실행해 둔다.
"""
import argparse
from PIL import Image
from choose_coral import load, shrink, vivid
from find_coral import HERE

CORALS = {"fan": ("f_r_602_", True), "soft": ("f_r_173_", True), "branch": ("n_l_24_", False)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coral", choices=CORALS, default="fan"); p.add_argument("--size", type=int, default=96)
    a = p.parse_args(); name, boost = CORALS[a.coral]
    rgb, al = load(name); t = shrink(vivid(rgb, al) if boost else rgb, al, a.size)
    (HERE / "targets").mkdir(exist_ok=True); Image.fromarray(t, "RGBA").save(HERE / f"targets/target_{a.coral}_{a.size}.png")
    print(a.coral, t.shape, "산호 칸(투명도>0.1):", int((t[..., 3] > 25).sum()))
