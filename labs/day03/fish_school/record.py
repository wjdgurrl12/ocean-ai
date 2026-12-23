"""발표용 영상을 화면 없이 만든다. 정해진 길로 상어가 지나간다.

GIF는 항상 만들고, ffmpeg가 있는 컴퓨터에서는 더 선명한 MP4도 만든다.
사진이 들어 있으므로 공개 저장소에 올리지 않는다.
"""
import math
import shutil
import subprocess

import torch
from PIL import Image

import sea
from render import Painter, finish, say
from school import School

SIZE = (640, 480)


def shark_path(t):
    """t: 0~1. 왼쪽 밖에서 들어와 물결치며 오른쪽 밖으로 나간다."""
    at = lambda u: (-70 + 780 * u, 105 + 45 * math.sin(u * 7))
    (x0, y0), (x1, y1) = at(t), at(t + .01)
    return (x0, y0), math.atan2(y1 - y0, x1 - x0)


def scene(data, n, before, passing, after):
    s = School(data, n, "cuda" if torch.cuda.is_available() else "cpu")
    p = Painter(data, s)
    for _ in range(150):
        s.step()
    for k in range(before + passing + after):
        t = (k - before) / passing
        shark, angle = shark_path(t) if 0 <= t < 1 else (None, 0)
        s.step(shark)
        yield finish(p.draw(s), shark, angle, say(f"{n:,}마리", f"{n:,} fish"),
                     say("사진 속 산호를 피해 헤엄치는 물고기 떼", "A fish school swimming around real coral"))


def main(scenes=((3000, 20, 130, 70), (100_000, 10, 120, 60)), name="fish_school"):
    """scenes: (마릿수, 상어 전, 상어 지나는 동안, 떠난 뒤의 장면 수)"""
    data, small, movie = sea.load(), [], None
    if shutil.which("ffmpeg"):
        movie = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", "960x720", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20",
                                  sea.HERE / f"{name}.mp4"], stdin=subprocess.PIPE)
    k = 0
    for one in scenes:
        for im in scene(data, *one):
            if movie:
                try:
                    movie.stdin.write(im.tobytes())
                except OSError:
                    movie = None
                    print("MP4를 만들지 못해 GIF만 만든다")
            if k % 2 == 0:
                small.append(im.resize(SIZE, Image.LANCZOS))
            k += 1
    if movie:
        movie.stdin.close()
        print(f"{name}.mp4", "완성" if movie.wait() == 0 else "실패(GIF는 따로 저장한다)")
    # 모든 장면의 색을 함께 담은 팔레트 하나를 써서 색이 출렁이지 않게 한다.
    picks = [small[len(small) * (2 * i + 1) // (2 * len(scenes))] for i in range(len(scenes))]
    both = Image.new("RGB", (SIZE[0], SIZE[1] * len(picks)))
    for i, im in enumerate(picks):
        both.paste(im, (0, SIZE[1] * i))
    pal = both.quantize(128)
    small = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in small]
    small[0].save(sea.HERE / f"{name}.gif", save_all=True, append_images=small[1:], duration=70, loop=0)
    print(f"{name}.gif {len(small)}장 완성", flush=True)


if __name__ == "__main__":
    main()
