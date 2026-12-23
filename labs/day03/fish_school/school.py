"""물고기 떼 계산. 같은 코드가 CPU와 CUDA에서 돈다.

이웃 찾기: 바다를 한 변이 '보는 거리'인 칸으로 나누고 칸 번호로 물고기를 정렬한다.
그러면 자기 칸과 옆 칸(3x3)에 있는 물고기만 확인하면 된다.
"""
import math

import torch

DT = 1 / 30            # 한 번 계산할 때 흐르는 시간(초)
MEAN_NEIGHBORS = 8     # 고르게 퍼졌을 때 보는 거리 안의 평균 마릿수
CROWDED = 14           # 이웃이 이보다 많으면 모이는 대신 흩어진다
PUSH = 9.0             # 밀어내는 힘의 세기
CHUNK = 12_000_000     # 한 번에 펼치는 후보 쌍의 수(메모리 한도)

SPEED = 55.0           # 평소 속도(사진 픽셀/초)
SHARK_RADIUS = 95.0    # 상어를 알아채는 거리(사진 픽셀)


def neighbor_sums_all_pairs(pos, vel, radius):
    """검산용: 모든 쌍을 비교한다. 마릿수의 제곱만큼 느리다."""
    d = pos[None] - pos[:, None]
    d2 = d.square().sum(-1)
    near, dist = d2 < radius * radius, d2.sqrt()
    near.fill_diagonal_(False)
    push = near * (1 - dist / radius).clamp(min=0) / dist.clamp(min=1e-6)
    return torch.cat([near.sum(1, keepdim=True).to(pos.dtype),
                      (near[..., None] * d).sum(1),
                      near.to(pos.dtype) @ vel,
                      -(push[..., None] * d).sum(1)], 1)


def sort_into_cells(pos, radius, width, height):
    """칸 번호 순서와, 각 칸이 정렬된 배열의 어디서 시작하는지를 돌려준다."""
    nx, ny = int(width / radius) + 1, int(height / radius) + 1
    cx = (pos[:, 0] / radius).long().clamp(0, nx - 1)
    cy = (pos[:, 1] / radius).long().clamp(0, ny - 1)
    key, order = torch.sort(cy * nx + cx)
    start = torch.zeros(nx * ny + 1, dtype=torch.long, device=pos.device)
    torch.cumsum(torch.bincount(key, minlength=nx * ny), 0, out=start[1:])
    return order, key, start, nx, ny


def neighbor_sums(pos, vel, radius, key, start, nx, ny):
    """칸 순서로 정렬된 물고기의 이웃 합계 [수, 상대 위치 합, 속도 합, 밀어내기 합].

    서로 이웃인 관계는 양쪽이 같으므로 절반만 찾아 두 물고기에 함께 더한다.
    """
    n, dev = len(pos), pos.device
    out = torch.zeros(n, 7, device=dev, dtype=pos.dtype)
    cx, cy = key % nx, key // nx
    left, right = (cx - 1).clamp(min=0), (cx + 1).clamp(max=nx - 1)
    me = torch.arange(n, device=dev)
    row = cy * nx
    below = (cy + 1).clamp(max=ny - 1) * nx
    has_below = cy + 1 < ny
    # 같은 줄: 나보다 뒤에 있는 물고기부터 오른쪽 칸 끝까지. 아랫줄: 세 칸 전부.
    ranges = [(me + 1, start[row + right + 1]),
              (start[below + left], torch.where(has_below, start[below + right + 1],
                                                start[below + left]))]
    for lo, hi in ranges:
        count = hi - lo
        ends = torch.cumsum(count, 0)
        total = int(ends[-1])
        cuts = [0, n]
        if total > CHUNK:
            marks = torch.arange(CHUNK, total, CHUNK, device=dev)
            cuts = [0, *torch.searchsorted(ends, marks).tolist(), n]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a == b:
                continue
            c = count[a:b]
            i = torch.repeat_interleave(me[a:b], c)
            if len(i) == 0:
                continue
            first = lo[a:b] - (ends[a:b] - c - (ends[a] - c[0]))
            j = torch.arange(len(i), device=dev) + first[i - a]
            d = pos[j] - pos[i]
            d2 = d.square().sum(1)
            hit = (d2 < radius * radius).nonzero().squeeze(1)
            i, j, d, dist = i[hit], j[hit], d[hit], d2[hit].sqrt()
            push = (1 - dist / radius).clamp(min=0) / dist.clamp(min=1e-6)
            push = d * push[:, None]
            one = torch.ones_like(dist)[:, None]
            out.index_add_(0, i, torch.cat([one, d, vel[j], -push], 1))
            out.index_add_(0, j, torch.cat([one, -d, vel[i], push], 1))
    return out


class School:
    def __init__(self, sea, n, device="cuda", seed=0):
        self.device = torch.device(device)
        t = lambda a: torch.from_numpy(a).to(self.device)
        self.height, self.width = sea["water"].shape
        self.water = t(sea["water"]).flatten()
        self.wall = t(sea["dist"]).flatten()
        self.away = t(sea["away"]).reshape(-1, 2)
        self.n = n
        self.radius = math.sqrt(MEAN_NEIGHBORS * float(sea["water"].sum()) / (math.pi * n))
        # 처음 위치는 CPU에서 뽑아 두 장치가 똑같이 출발하게 한다.
        g = torch.Generator().manual_seed(seed)
        spots = torch.from_numpy(sea["water"]).flatten().nonzero().squeeze(1)
        p = spots[torch.randint(len(spots), (n,), generator=g)]
        pos = torch.stack([p % self.width, p // self.width], 1) + torch.rand(n, 2, generator=g) * .98 + .01
        a = torch.rand(n, generator=g) * 2 * math.pi
        self.pos = pos.float().to(self.device)
        self.vel = (torch.stack([a.cos(), a.sin()], 1) * SPEED).to(self.device)
        self.id = torch.arange(n, device=self.device)
        self.time = 0.0
        self.mean_neighbors = 0.0

    def pixel(self, pos):
        x = pos[:, 0].long().clamp(0, self.width - 1)
        y = pos[:, 1].long().clamp(0, self.height - 1)
        return y * self.width + x

    def current(self, pos):
        """아주 약한 물흐름. 떼가 한곳에 머물지 않게 한다."""
        # 한곳으로 모이거나 빠져나가지 않는 소용돌이만 쓴다(발산 0).
        x, y, t = pos[:, 0] / 90, pos[:, 1] / 90, self.time
        a = torch.cos(.7 * x + 1.6 * y - .23 * t)
        b = torch.cos(1.5 * x - .8 * y + .37 * t)
        return torch.stack([torch.sin(y + .31 * t) + .8 * a + .4 * b,
                            torch.sin(x - .27 * t) - .35 * a + .75 * b], 1)

    def step(self, shark=None):
        r = self.radius
        order, key, start, nx, ny = sort_into_cells(self.pos, r, self.width, self.height)
        pos, vel, self.id = self.pos[order], self.vel[order], self.id[order]
        s = neighbor_sums(pos, vel, r, key, start, nx, ny)
        self.sums = s
        many = s[:, :1].clamp(min=1)
        alone = s[:, :1] == 0

        crowd = many / CROWDED                                       # 붐비면 덜 모이고 더 벌린다
        together = s[:, 1:3] / many / r * (1 - crowd)                # 무리에 머물기
        align = torch.where(alone, 0., s[:, 3:5] / many - vel)       # 방향 맞추기
        apart = s[:, 5:7]                                            # 충돌 피하기
        force = 3.0 * align + SPEED * (2.5 * together + PUSH * apart + 1.1 * self.current(pos))

        here = self.pixel(pos)                                       # 벽에서 돌아서기
        wall, away = self.wall[here], self.away[here]
        near_wall = (1 - wall / 22).clamp(min=0)[:, None]
        force = force + away * near_wall * SPEED * 14

        top = torch.full_like(wall, 1.35 * SPEED)
        if shark is not None:                                        # 상어 피하기
            d = pos - torch.tensor(shark, device=self.device, dtype=pos.dtype)
            dist = d.square().sum(1).sqrt().clamp(min=1)
            fear = (1 - dist / SHARK_RADIUS).clamp(min=0)
            force = force + d / dist[:, None] * (fear * SPEED * 60)[:, None]
            top = top + fear * SPEED * 5

        vel = vel + force * DT
        speed = vel.square().sum(1).sqrt().clamp(min=1e-6)
        vel = vel * (speed.clamp(min=.6 * SPEED).minimum(top) / speed)[:, None]

        # 산호와 바위 속으로는 절대 들어가지 않는다: 벽 쪽 속도를 없애고, 그래도 막히면 제자리에서 돌아선다.
        new = pos + vel * DT
        ok = self.free(new)
        into = (vel * away).sum(1, keepdim=True).clamp(max=0)
        slide = vel - into * away
        vel = torch.where(ok[:, None], vel, slide)
        new = torch.where(ok[:, None], new, pos + vel * DT)
        ok = self.free(new)
        self.vel = torch.where(ok[:, None], vel, away * SPEED)
        self.pos = torch.where(ok[:, None], new, pos)
        self.time += DT

    def free(self, pos):
        inside = ((pos >= 0) & (pos < self.bounds())).all(1)
        return inside & self.water[self.pixel(pos)]

    def bounds(self):
        if not hasattr(self, "_b"):
            self._b = torch.tensor([self.width, self.height], device=self.device, dtype=torch.float32)
        return self._b

    def stuck(self):
        """장애물이나 사진 밖에 있는 물고기 수. 항상 0이어야 한다."""
        return int((~self.free(self.pos)).sum())
