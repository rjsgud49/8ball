"""pymunk 간이 당구 물리: 공-공 탄성 충돌, 쿠션 반사, 일정 구름 감속, 포켓 낙하. 스핀/스로우 없음."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python sim/physics.py 단독 실행용

import numpy as np
import pymunk

from sim.render import BallSpec, Layout


class PoolSim:
    def __init__(self, specs: list[BallSpec], lay: Layout, cfg: dict) -> None:
        s = cfg["sim"]
        self.lay, self.decel, self.dt = lay, s["decel"], 1.0 / s["steps_per_sec"]
        self.space = pymunk.Space()
        x0, y0, x1, y1 = lay.play
        r, mx = lay.r, (x0 + x1) / 2
        g, h = s["corner_mouth_ratio"] * r, s["side_mouth_ratio"] * r  # 코너 입구 길이, 중간 입구 반폭
        segs = [((x0 + g, y0), (mx - h, y0)), ((mx + h, y0), (x1 - g, y0)),
                ((x0 + g, y1), (mx - h, y1)), ((mx + h, y1), (x1 - g, y1)),
                ((x0, y0 + g), (x0, y1 - g)), ((x1, y0 + g), (x1, y1 - g))]
        for a, b in segs:
            seg = pymunk.Segment(self.space.static_body, a, b, 0)
            seg.elasticity, seg.friction = s["cushion_elasticity"], 0.0
            self.space.add(seg)
        self.bodies: dict[int, pymunk.Body] = {}
        for x, y, n in specs:
            body = pymunk.Body(1.0, float("inf"))
            body.position = (x, y)
            body.velocity_func = self._rolling
            shape = pymunk.Circle(body, r)
            shape.elasticity, shape.friction = s["ball_elasticity"], 0.0
            self.space.add(body, shape)
            self.bodies[n] = body
        self.potted: dict[int, int] = {}  # 번호 → 포켓 인덱스

    def _rolling(self, body: pymunk.Body, gravity, damping, dt) -> None:
        v = body.velocity
        sp = v.length
        body.velocity = v * (max(sp - self.decel * dt, 0.0) / sp) if sp > 0 else v

    def _check_pockets(self) -> None:
        x0, y0, x1, y1 = self.lay.play
        pk = self.lay.pockets
        for n, body in list(self.bodies.items()):
            x, y = body.position
            d = np.linalg.norm(pk - (x, y), axis=1)
            outside = x < x0 - self.lay.r or x > x1 + self.lay.r or y < y0 - self.lay.r or y > y1 + self.lay.r
            if d.min() < self.lay.pocket_r or outside:
                self.potted[n] = int(d.argmin())
                self.space.remove(body, *body.shapes)
                del self.bodies[n]

    def moving(self) -> bool:
        return any(b.velocity.length > 0.5 for b in self.bodies.values())

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self.space.step(self.dt)
            self._check_pockets()

    def strike(self, direction: np.ndarray, power: float, cfg: dict) -> None:
        """큐볼에 초속 부여. 파워 1 = 감속 decel 로 full_power_distance_ratio × 긴 변 만큼 굴러가는 속도."""
        v_max = np.sqrt(2 * self.decel * cfg["planner"]["full_power_distance_ratio"] * (self.lay.play[2] - self.lay.play[0]))
        d = np.asarray(direction, np.float64)
        self.bodies[0].velocity = tuple(d / max(float(np.linalg.norm(d)), 1e-9) * power * v_max)

    def shoot(self, direction: np.ndarray, power: float, cfg: dict, max_time: float = 20.0) -> None:
        self.strike(direction, power, cfg)
        t = 0.0
        while self.moving() and t < max_time:
            self.step()
            t += self.dt

    def specs(self) -> list[BallSpec]:
        return [(b.position.x, b.position.y, n) for n, b in self.bodies.items()]


def simulate_shot(specs: list[BallSpec], lay: Layout, direction: np.ndarray, power: float,
                  number: int, pocket_xy: np.ndarray, cfg: dict) -> bool:
    """목적구가 의도한 포켓에 들어가고 큐볼은 안 빠지면 성공."""
    sim = PoolSim(specs, lay, cfg)
    sim.shoot(np.asarray(direction, np.float64), power, cfg)
    want = int(np.linalg.norm(lay.pockets - pocket_xy, axis=1).argmin())
    return sim.potted.get(number) == want and 0 not in sim.potted


if __name__ == "__main__":
    # 시뮬 애니메이션: 무작위 배치에서 planner 1순위 샷을 쳐서 out/sim_*.png 로 저장 (cv2 창이 되면 창으로도 표시)
    ROOT = Path(__file__).resolve().parent.parent
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    import cv2

    from balls import detect_balls
    from config import load_config
    from debug_view import draw
    from planner import plan
    from sim.render import random_balls, render
    from table import detect_table

    cfg, lay = load_config(), Layout()
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    specs = random_balls(rng, lay)
    img = render(specs, lay)
    t = detect_table(img, cfg)
    bs = detect_balls(img, t, cfg)
    shots = plan(bs, t, "any", cfg)
    if not shots:
        raise SystemExit("칠 수 있는 샷 없음")
    s = shots[0]
    cv2.imwrite(str(out / "sim_0_plan.png"), draw(img, t, bs, shots, labels=True))
    sim = PoolSim(specs, lay, cfg)
    sim.strike(s.cue_path[1] - s.cue_path[0], s.power, cfg)
    frames, gui = 0, True
    while sim.moving() and frames < 2000:
        sim.step(8)
        frames += 1
        if gui:
            try:
                cv2.imshow("sim", render(sim.specs(), lay, noise=0))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            except cv2.error:  # GUI 없는 OpenCV 빌드: 그림 없이 끝까지 진행
                gui = False
    cv2.imwrite(str(out / "sim_1_result.png"), render(sim.specs(), lay, noise=0))
    print(f"{s.number}번 → 포켓{s.pocket_index}, 커트 {s.cut:.0f}°, 파워 {s.power:.0%}: 들어간 공 {sim.potted}  (out/sim_*.png)")
