"""물고기 떼를 사진 위에 그린다. 그림도 계산과 같은 장치(CPU 또는 GPU)에서 만든다."""
import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCALE = 1.5          # 640x480 사진을 960x720으로 키워 그린다
SPRITE_MIN = 6       # 물고기 길이가 이보다 짧아지면(픽셀) 점으로 그린다


class Painter:
    def __init__(self, sea, school):
        self.device = school.device
        photo = Image.fromarray(sea["photo"])
        self.w, self.h = round(photo.width * SCALE), round(photo.height * SCALE)
        back = np.array(photo.resize((self.w, self.h), Image.LANCZOS), dtype="float32")
        self.back = torch.from_numpy(back).reshape(-1, 3).to(self.device)
        spacing = math.sqrt(float(sea["water"].sum()) / school.n) * SCALE
        self.length = min(1.9 * spacing, 34)
        self.sprite_mode = self.length >= SPRITE_MIN
        self.per_pixel = school.n / (float(sea["water"].sum()) * SCALE ** 2)
        kinds = len(sea["sprites"])
        kind = torch.from_numpy(np.random.default_rng(1).choice(kinds, school.n, p=[.4, .15, .1, .2, .15]))
        self.kind = kind.to(self.device)
        if self.sprite_mode:
            self.tw = max(8, round(self.length * 1.5))
            self.th = round(self.tw * sea["sprites"].shape[1] / sea["sprites"].shape[2])
            small = [np.array(Image.fromarray(s).resize((self.tw, self.th), Image.LANCZOS)) for s in sea["sprites"]]
            self.atlas = torch.from_numpy(np.stack(small)).float().reshape(-1, 4).to(self.device)
            half = math.ceil(self.length / 2)
            r = torch.arange(-half, half + 1, device=self.device)
            dy, dx = torch.meshgrid(r, r, indexing="ij")
            self.dx, self.dy = dx.flatten(), dy.flatten()
        else:
            body = [s[s[..., 3] > 128][:, :3] for s in sea["sprites"]]
            mean = np.stack([b[b.sum(1) >= np.median(b.sum(1))].mean(0) for b in body]).astype("float32")
            self.color = torch.from_numpy(mean).to(self.device)[self.kind]

    def draw(self, school):
        """완성된 그림을 CPU 배열(높이, 너비, 3)로 돌려준다."""
        flat = self._sprites(school) if self.sprite_mode else self._points(school)
        return flat.clamp(0, 255).to(torch.uint8).reshape(self.h, self.w, 3).cpu().numpy()

    def _sprites(self, school):
        p = school.pos * SCALE
        head = school.vel / school.vel.square().sum(1, keepdim=True).sqrt().clamp(min=1e-6)
        c, s = head[:, :1], head[:, 1:]
        base = p.floor()
        ox, oy = self.dx - (p - base)[:, :1], self.dy - (p - base)[:, 1:]
        k = self.tw / self.length
        u = ((ox * c + oy * s) * k + self.tw / 2).floor().long()
        # 왼쪽으로 갈 때는 위아래를 뒤집어 배가 하늘을 보지 않게 한다.
        v = ((oy * c - ox * s) * torch.where(c < 0, -1., 1.) * k + self.th / 2).floor().long()
        x, y = base[:, :1].long() + self.dx, base[:, 1:].long() + self.dy
        ok = (u >= 0) & (u < self.tw) & (v >= 0) & (v < self.th) & (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
        texel = (self.kind[school.id][:, None] * self.th + v) * self.tw + u
        fish = school.id[:, None].expand_as(texel)[ok]
        texel, where = texel[ok], (y * self.w + x)[ok]
        rgba = self.atlas[texel]
        solid = rgba[:, 3] > 60
        fish, texel, where = fish[solid], texel[solid], where[solid]
        # 겹치면 번호가 큰 물고기가 앞에 온다. 매번 같은 순서라 깜빡이지 않는다.
        total = len(self.atlas)
        top = torch.full((self.w * self.h,), -1, dtype=torch.long, device=self.device)
        top.scatter_reduce_(0, where, fish * total + texel, "amax")
        rgba = self.atlas[top.clamp(min=0) % total]
        alpha = rgba[:, 3:] / 255 * (top >= 0)[:, None]
        return self.back * (1 - alpha) + rgba[:, :3] * alpha

    def _points(self, school):
        p = (school.pos * SCALE).long()
        # 몸을 돌릴 때 비늘이 반짝이는 것처럼 방향에 따라 밝기를 바꾼다.
        v = school.vel
        shine = .6 + .8 * (v[:, 0] / v.square().sum(1).sqrt().clamp(min=1e-6) * .5 + .5)
        paint = torch.zeros(self.w * self.h, 4, device=self.device)
        ink = torch.cat([self.color[school.id] * shine[:, None], torch.ones_like(shine)[:, None]], 1)
        wide = 2 if self.per_pixel < .8 else 1       # 덜 빽빽하면 2x2 점으로 키워 잘 보이게 한다
        for dy in range(wide):
            for dx in range(wide):
                where = (p[:, 1] + dy).clamp(0, self.h - 1) * self.w + (p[:, 0] + dx).clamp(0, self.w - 1)
                paint.index_add_(0, where, ink)
        many = paint[:, 3:]
        alpha = 1 - torch.exp(-many * min(2.5, 1.1 / self.per_pixel ** .8))
        return self.back * (1 - alpha) + paint[:, :3] / many.clamp(min=1) * alpha


def _shark_image(length=150):
    """오른쪽을 보는 상어 그림자."""
    k = 4
    im = Image.new("RGBA", (length * k, length * k))
    d = ImageDraw.Draw(im)
    p = lambda pts: [(x * length * k, (y + .5) * length * k) for x, y in pts]
    dark, belly = (38, 52, 66, 255), (150, 168, 180, 255)
    d.polygon(p([(.17, 0), (.02, -.17), (.07, -.01), (.03, .11), (.17, .025)]), fill=dark)   # 꼬리
    d.polygon(p([(.45, -.07), (.47, -.2), (.60, -.08)]), fill=dark)                           # 등지느러미
    d.polygon(p([(.66, .05), (.50, .2), (.56, .04)]), fill=dark)                              # 가슴지느러미
    top = [(.12, -.012), (.3, -.055), (.5, -.088), (.7, -.085), (.88, -.045), (.985, .005)]
    low = [(.9, .04), (.72, .068), (.5, .07), (.3, .042), (.12, .015)]
    d.polygon(p(top + low), fill=dark)
    d.polygon(p([(.94, .022), (.72, .03), (.4, .028), (.3, .042), (.5, .07), (.72, .068), (.9, .04)]), fill=belly)
    d.ellipse([.865 * length * k, .478 * length * k, .88 * length * k, .493 * length * k], fill=(240, 240, 240, 255))
    for x in (.70, .725, .75):
        d.line(p([(x, -.03), (x - .012, .025)]), fill=(20, 28, 36, 255), width=k)
    return im.resize((length, length), Image.LANCZOS)


SHARK = _shark_image()
SHARK_LEFT = SHARK.transpose(Image.FLIP_TOP_BOTTOM)
_fonts = {}


def _find_font():
    """한글 글꼴을 찾는다. 없으면(서버) None을 돌려주고 글씨를 영어로 쓴다."""
    for name in ("malgunbd.ttf", "NanumGothicBold.ttf", "NanumGothic.ttf", "NotoSansCJK-Bold.ttc",
                 "NotoSansCJK-Regular.ttc", "NotoSansKR-Bold.otf"):
        try:
            ImageFont.truetype(name, 20)
            return name
        except OSError:
            pass


FONT = _find_font()


def say(korean, english):
    return korean if FONT else english


def _font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default(size)
    return _fonts[size]


def finish(array, shark=None, angle=0.0, title="", detail=""):
    """상어와 글씨를 얹은 PIL 그림을 만든다. shark는 사진 좌표, angle은 라디안."""
    im = Image.fromarray(array)
    if shark is not None:
        body = SHARK if math.cos(angle) >= 0 else SHARK_LEFT
        body = body.rotate(-math.degrees(angle), Image.BICUBIC)
        im.paste(body, (round(shark[0] * SCALE - body.width / 2), round(shark[1] * SCALE - body.height / 2)), body)
    if title:
        d = ImageDraw.Draw(im)
        d.text((18, 12), title, font=_font(28), fill="white", stroke_width=2, stroke_fill=(0, 40, 60))
        d.text((18, 50), detail, font=_font(17), fill="white", stroke_width=2, stroke_fill=(0, 40, 60))
    return im
