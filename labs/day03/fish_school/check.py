"""검산: 칸으로 찾은 이웃 = 모든 쌍을 비교한 이웃인지, 장애물·상어 규칙이 지켜지는지 확인한다."""
import torch

import school as S
import sea

SEA = sea.load()


def devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def check_neighbors():
    normal = S.CHUNK
    for dev in devices():
        for n in (2, 50, 1000, 3000):
            for steps in (0, 40):                 # 고르게 퍼진 때와 떼를 이룬 때
                for chunk in (normal, 997):       # 나눠 계산해도 같은지
                    s = S.School(SEA, n, dev, seed=n)
                    for _ in range(steps):
                        s.step()
                    pos, vel, r = s.pos.double(), s.vel.double(), s.radius
                    order, *cells = S.sort_into_cells(pos, r, s.width, s.height)
                    S.CHUNK = chunk
                    fast = S.neighbor_sums(pos[order], vel[order], r, *cells)
                    S.CHUNK = normal
                    slow = S.neighbor_sums_all_pairs(pos[order], vel[order], r)
                    assert torch.equal(fast[:, 0], slow[:, 0]), "이웃 수가 다르다"
                    assert torch.allclose(fast, slow, rtol=1e-9, atol=1e-6), "이웃 합계가 다르다"
            print(f"[통과] 이웃 계산 {dev:4} {n:5}마리  이웃 관계 {int(slow[:, 0].sum()):6}개 모두 일치")


def check_walls_and_shark():
    for dev in devices():
        s = S.School(SEA, 3000, dev)
        spot = (330.0, 95.0)
        near = lambda: int(((s.pos - torch.tensor(spot, device=dev)).square().sum(1) < 45 ** 2).sum())
        worst, log = 0, []
        for shark, steps in ((None, 150), (spot, 60), (None, 240)):
            total = 0
            for k in range(steps):
                s.step(shark)
                worst = max(worst, s.stuck())
                if k >= steps - 30:
                    total += near()
            log.append(total / 30)
        assert worst == 0, f"장애물 안에 {worst}마리"
        assert log[1] < .1 * log[0] and log[2] > .4 * log[0], log
        print(f"[통과] {dev:4} 450번 움직이는 동안 장애물 안 물고기 최대 {worst}마리")
        print(f"[통과] {dev:4} 상어 자리 반경 45픽셀 안: 오기 전 {log[0]:.0f} → 있을 때 {log[1]:.0f} → 떠난 뒤 {log[2]:.0f}마리")


if __name__ == "__main__":
    import sys
    if "walls" not in sys.argv:
        check_neighbors()
    if "neighbors" not in sys.argv:
        check_walls_and_shark()
