"""물고기 떼 화면. 마우스를 올리면 상어가 된다.

실행: python app.py   (--n 마릿수, --device cpu|cuda)
"""
import argparse
import math
import time
import tkinter as tk
from collections import deque
from statistics import median

import torch
from PIL import ImageTk

import sea
from render import SCALE, Painter, finish
from school import School

SIZES = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
FRAME = 1 / 30


class App:
    def __init__(self, n=3000, device=None):
        self.gpu = torch.cuda.is_available()
        self.device = device or ("cuda" if self.gpu else "cpu")
        self.sea = sea.load()
        self.root = tk.Tk()
        self.root.title("내 GPU 바다에는 물고기가 몇 마리까지 살 수 있을까?")
        self.root.resizable(False, False)
        self.view = tk.Label(self.root, bd=0, cursor="none")
        self.view.pack()
        tk.Label(self.root, font=("Malgun Gothic", 11), pady=6,
                 text="마우스 = 상어    1~7 = 1천·3천·1만·3만·10만·30만·100만 마리    "
                      "G = GPU/CPU 바꾸기    스페이스 = 멈춤    R = 다시").pack()
        self.shark, self.angle, self.paused, self.photo = None, 0.0, False, None
        self.view.bind("<Motion>", self.on_move)
        self.view.bind("<Leave>", lambda e: setattr(self, "shark", None))
        self.root.bind("<Key>", self.on_key)
        self.reset(n)
        self.root.after(1, self.loop)

    def reset(self, n):
        self.n = n
        self.school = self.painter = None
        if self.gpu:
            torch.cuda.empty_cache()
        self.school = School(self.sea, n, self.device)
        self.painter = Painter(self.sea, self.school)
        self.calc, self.paint, self.frames = deque(maxlen=15), deque(maxlen=15), deque(maxlen=15)

    def on_move(self, e):
        new = (e.x / SCALE, e.y / SCALE)
        if self.shark:
            dx, dy = new[0] - self.shark[0], new[1] - self.shark[1]
            if math.hypot(dx, dy) > 1.5:      # 움직인 쪽으로 머리를 천천히 돌린다
                turn = math.atan2(dy, dx) - self.angle
                self.angle += .35 * math.atan2(math.sin(turn), math.cos(turn))
        self.shark = new

    def on_key(self, e):
        key = e.keycode                       # 한글 입력 상태에서도 되도록 글자 대신 키 번호를 본다
        if ord("1") <= key <= ord("7"):
            self.reset(SIZES[key - ord("1")])
        elif key == ord("G") and self.gpu:
            self.device = "cpu" if self.device == "cuda" else "cuda"
            self.reset(self.n)
        elif key == ord("R"):
            self.reset(self.n)
        elif key == ord(" "):
            self.paused = not self.paused

    def wait(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def loop(self):
        t0 = time.perf_counter()
        if not self.paused:
            self.school.step(self.shark)
            self.wait()
        t1 = time.perf_counter()
        array = self.painter.draw(self.school)
        t2 = time.perf_counter()
        if not self.paused:
            self.calc.append(t1 - t0)
        self.paint.append(t2 - t1)
        self.frames.append(t0)
        gap = (self.frames[-1] - self.frames[0]) / max(1, len(self.frames) - 1)
        self.image = finish(
            array, self.shark, self.angle, f"{'GPU' if self.device == 'cuda' else 'CPU'} 바다  {self.n:,}마리",
            f"계산 {median(self.calc or [0]) * 1e3:.0f} ms   그리기 {median(self.paint) * 1e3:.0f} ms   "
            f"1초에 {1 / gap if gap else 0:.0f}장" + ("   멈춤" if self.paused else ""))
        if self.photo is None:
            self.photo = ImageTk.PhotoImage(self.image)
            self.view.configure(image=self.photo)
        else:
            self.photo.paste(self.image)
        rest = FRAME - (time.perf_counter() - t0)
        self.root.after(max(1, int(rest * 1000)), self.loop)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=3000)
    a.add_argument("--device", choices=["cpu", "cuda"])
    a = a.parse_args()
    App(a.n, a.device).root.mainloop()
