"""스핀 포함 당구 물리 (순수 numpy, 시간 단계 적분).
좌표는 화면 픽셀(x 오른쪽, y 아래) 그대로, z 는 테이블 속으로 → 오른손 좌표계. 공 크기는 실제 규격(지름 57.15mm)으로 보고
픽셀↔미터 비율을 공 반지름에서 구해서 마찰 상수는 실제 값(SI) 그대로 씀.

모델 (표준 당구 물리: Leckie & Greenspan, Han 2005 단순화):
- 미끄러짐: 천과 접점이 미끄러지면 운동마찰 mu_slide. 접점 속도가 0 이 되면 구름으로 전환 (초속의 5/7 로 구름)
- 구름: 구름저항 mu_roll 로 감속, 회전은 속도에 맞춰 유지
- 옆회전(z): mu_spin 으로 감쇠
- 공-공: 법선 반발 e_ball + 접점 마찰 mu_ball (스로우, 회전 전달)
- 쿠션: 포켓 모서리(조)에서 끊긴 선분. 법선 반발 e_cushion + 접점 마찰 mu_cushion (옆회전이 반사각을 바꿈)
- 포켓: 공 중심이 포켓 중심에서 pocket_ratio × r 안에 들어오면 들어감
shortcut: 큐 스쿼트/스윙, 쿠션 접촉 높이(공 중심보다 위), 공 점프는 없음. 실제와 차이가 크면 Han 2005 쿠션 모델로
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from geometry import cushion_segments  # noqa: E402

BALL_R_M = 0.028575  # 규격 공 반지름 (m)
G = 9.81


@dataclass
class Params:
    mu_slide: float = 0.2      # 천 미끄럼 마찰
    mu_roll: float = 0.01      # 구름 저항
    mu_spin: float = 0.044     # 옆회전 감쇠
    e_ball: float = 0.95       # 공-공 반발
    mu_ball: float = 0.06      # 공-공 접점 마찰 (스로우)
    e_cushion: float = 0.85    # 쿠션 반발
    mu_cushion: float = 0.2    # 쿠션 접점 마찰
    pocket_ratio: float = 2.0  # 포켓 흡입 반경 (× 공 반지름). bloob.io 구멍 반지름 ≈ 2r
    corner_jaw: float = 3.0    # planner 와 같은 의미 (× r)
    side_jaw: float = 2.1
    v_max: float = 7.0         # 파워 100% 큐볼 초속 (m/s)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Params":
        p = cls(**cfg.get("spin", {}))
        p.corner_jaw, p.side_jaw = cfg["planner"]["corner_jaw_ratio"], cfg["planner"]["side_jaw_ratio"]
        return p


@dataclass
class SpinSim:
    pos: dict[int, tuple[float, float]]   # 공 번호 → 중심 (px). 0 = 큐볼
    corners: np.ndarray                   # 플레이 영역 (4,2) tl, tr, br, bl
    pockets: np.ndarray                   # (6,2)
    r: float                              # 공 반지름 (px)
    prm: Params = field(default_factory=Params)

    def __post_init__(self) -> None:
        self.ids = list(self.pos)
        n = len(self.ids)
        self.P = np.array([self.pos[i] for i in self.ids], np.float64).reshape(n, 2)
        self.V = np.zeros((n, 2))
        self.W = np.zeros((n, 3))
        self.alive = np.ones(n, bool)
        self.potted: dict[int, int] = {}       # 번호 → 포켓 인덱스
        self.first_hit: int | None = None      # 큐볼이 처음 맞힌 공 번호 (파울 판정용)
        self.cushion_hits: list[int] = []      # 쿠션 맞은 공 번호 순서
        self.px_per_m = self.r / BALL_R_M
        self.g = G * self.px_per_m
        self.I = 0.4 * self.r ** 2  # 질량 1
        self.cush = cushion_segments(self.corners, self.pockets, self.r,
                                     self.prm.corner_jaw * self.r, self.prm.side_jaw * self.r)
        self.t = 0.0

    # --- 큐 ---
    def strike(self, direction, power: float, side: float = 0.0, height: float = 0.0) -> None:
        """direction 으로 큐볼 타격. power 0~1, side = 오른쪽(+) 당점 (× r, -0.5~0.5), height = 위(+, 밀어치기)/아래(-, 끌어치기)."""
        i = self.ids.index(0)
        d = np.asarray(direction, np.float64)
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        v0 = power * self.prm.v_max * self.px_per_m
        self.V[i] = v0 * d
        k = 2.5 * v0 / self.r  # 큐 충격 → 회전: w = (5/2) × 당점 오프셋 × v0 / r²  (오프셋 단위 r)
        self.W[i, :2] = k * height * np.array([d[1], -d[0]])  # height = 0.4 이면 바로 구름 상태
        self.W[i, 2] = -k * side  # 오른쪽 당점 = 위에서 보면 반시계 = -z (z 가 테이블 속)

    # --- 적분 ---
    def moving(self) -> bool:
        a = self.alive
        return bool(a.any() and (np.abs(self.V[a]).max() > 1e-3 * self.r or np.abs(self.W[a]).max() > 1e-2))

    def run(self, max_time: float = 30.0) -> "SpinSim":
        while self.moving() and self.t < max_time:
            self.step()
        return self

    def step(self) -> None:
        mov = self.alive & ((np.abs(self.V) > 1e-3 * self.r).any(1) | (np.abs(self.W) > 1e-2).any(1))
        a = np.flatnonzero(mov)  # 멈춘 공은 마찰/쿠션/포켓 계산 생략 (대부분의 공은 서 있음)
        vmax = float(np.abs(self.V[a]).max()) if len(a) else 0.0
        dt = float(np.clip(0.2 * self.r / max(vmax, 1e-9), 2e-4, 0.02))  # 한 단계에 0.2r 이하 이동
        self._cloth(dt, a)
        self.P[a] += self.V[a] * dt
        self.t += dt
        self._balls(mov)
        self._cushions(a)
        self._pockets(a)

    def _cloth(self, dt: float, a: np.ndarray) -> None:
        """천과의 마찰 (움직이는 공 a 한 번에). 미끄럼 → 구름 전환, 구름 감속, 옆회전 감쇠."""
        p, r, g = self.prm, self.r, self.g
        V, W = self.V[a], self.W[a]
        u = V + r * np.stack([W[:, 1], -W[:, 0]], 1)  # 천과 닿는 점의 미끄럼 속도
        su = np.hypot(u[:, 0], u[:, 1])[:, None]
        slide = su > 3.5 * p.mu_slide * g * dt        # 이번 단계 안에 미끄럼이 안 멈춤
        f = np.where(slide, -p.mu_slide * g * u / np.maximum(su, 1e-12), 0.0)
        V = V + f * dt - np.where(slide, 0.0, u * (2 / 7))  # 멈춤 → 구름으로 (v 는 u 의 2/7 만큼 줄어듦)
        sp = np.hypot(V[:, 0], V[:, 1])[:, None]
        V = np.where(slide, V, V * np.maximum(sp - p.mu_roll * g * dt, 0) / np.maximum(sp, 1e-12))
        roll = slide[:, 0] == 0
        W[:, 0] = np.where(roll, V[:, 1] / r, W[:, 0] - r * f[:, 1] / self.I * dt)  # 토크 = r_c × F, r_c = (0,0,r)
        W[:, 1] = np.where(roll, -V[:, 0] / r, W[:, 1] + r * f[:, 0] / self.I * dt)
        W[:, 2] = np.sign(W[:, 2]) * np.maximum(np.abs(W[:, 2]) - 2.5 * p.mu_spin * g / r * dt, 0)
        self.V[a], self.W[a] = V, W

    def _impulse_t(self, i: int, rvec: np.ndarray, j_vec: np.ndarray) -> None:
        """공 i 의 접점 rvec(3D) 에 수평 충격 j_vec(3D) → 속도·회전 변화."""
        self.V[i] += j_vec[:2]
        self.W[i] += np.cross(rvec, j_vec) / self.I

    def _balls(self, mov: np.ndarray) -> None:
        idx = np.flatnonzero(self.alive)
        if len(idx) < 2 or not mov.any():
            return
        P = self.P[idx]
        d = P[:, None] - P[None]
        dist = np.hypot(d[..., 0], d[..., 1])
        m = mov[idx]
        ii, jj = np.nonzero(np.triu((dist < 2 * self.r) & (m[:, None] | m[None]), 1))
        p, r = self.prm, self.r
        for a_, b_ in zip(ii, jj):
            i, j = idx[a_], idx[b_]
            # 겹친 만큼 접촉 순간으로 되감기: 겹친 위치로 법선을 구하면 커트각이 틀어짐 (한 단계 최대 0.2r)
            d0, dv = self.P[j] - self.P[i], self.V[j] - self.V[i]
            qa, qb, qc = float(dv @ dv), float(d0 @ dv), float(d0 @ d0) - 4 * r * r
            tau = (qb + np.sqrt(max(qb * qb - qa * qc, 0.0))) / qa if qa > 1e-12 and qb < 0 else 0.0
            tau = min(tau, 0.25 * r / np.sqrt(max(qa, 1e-12)))
            self.P[i] -= self.V[i] * tau
            self.P[j] -= self.V[j] * tau
            n2 = self.P[j] - self.P[i]
            dn = float(np.hypot(*n2))
            if dn < 1e-9:
                continue
            n = np.array([n2[0] / dn, n2[1] / dn, 0.0])
            r1, r2 = r * n, -r * n
            vc1 = np.append(self.V[i], 0) + np.cross(self.W[i], r1)
            vc2 = np.append(self.V[j], 0) + np.cross(self.W[j], r2)
            rel = vc1 - vc2
            vn = float(rel @ n)
            overlap = 2 * r - dn
            self.P[i] -= n[:2] * overlap / 2  # 겹침 풀기
            self.P[j] += n[:2] * overlap / 2
            if vn <= 0:
                self.P[i] += self.V[i] * tau
                self.P[j] += self.V[j] * tau
                continue
            jn = (1 + p.e_ball) * vn / 2
            self.V[i] -= jn * n[:2]
            self.V[j] += jn * n[:2]
            rel_t = rel - vn * n
            rel_t[2] = 0.0  # 수직 성분은 무시 (공이 뜨지 않음)
            st = float(np.linalg.norm(rel_t))
            if st > 1e-9:
                jt = min(p.mu_ball * jn, st / 7.0) * rel_t / st  # 유효 질량: 공마다 1/m + r²/I = 3.5
                self._impulse_t(i, r1, -jt)
                self._impulse_t(j, r2, jt)
            num_i, num_j = self.ids[i], self.ids[j]
            if self.first_hit is None and 0 in (num_i, num_j):
                self.first_hit = num_j if num_i == 0 else num_i
            self.P[i] += self.V[i] * tau  # 되감은 시간만큼 새 속도로 진행
            self.P[j] += self.V[j] * tau

    def _cushions(self, idx: np.ndarray) -> None:
        p, r = self.prm, self.r
        if not len(idx):
            return
        a, ab = self.cush[:, 0], self.cush[:, 1] - self.cush[:, 0]
        rel = self.P[idx, None] - a[None]                                  # (n, segs, 2)
        tt = np.clip(np.einsum("nsk,sk->ns", rel, ab) / np.einsum("sk,sk->s", ab, ab), 0, 1)
        dv = rel - tt[..., None] * ab[None]                                 # 쿠션 위 최근접점 → 공
        dist = np.hypot(dv[..., 0], dv[..., 1])
        k = dist.argmin(1)
        near = dist[np.arange(len(idx)), k] < r
        for m in np.flatnonzero(near):
            i, d = idx[m], dist[m, k[m]]
            n = np.append(dv[m, k[m]] / max(d, 1e-9), 0.0)  # 쿠션 → 공 (테이블 안쪽)
            self.P[i] += n[:2] * (r - d)
            vn = float(self.V[i] @ n[:2])
            if vn >= 0:
                continue
            jn = -(1 + p.e_cushion) * vn
            self.V[i] += jn * n[:2]
            rc = -r * n  # 쿠션과 닿는 점
            vc = np.append(self.V[i], 0) + np.cross(self.W[i], rc)
            vt = vc - (vc @ n) * n
            vt[2] = 0.0
            st = float(np.linalg.norm(vt))
            if st > 1e-9:
                self._impulse_t(i, rc, -min(p.mu_cushion * jn, st / 3.5) * vt / st)
            self.cushion_hits.append(self.ids[i])

    def _pockets(self, idx: np.ndarray) -> None:
        if not len(idx):
            return
        d = np.hypot(*(self.P[idx, None] - self.pockets[None]).transpose(2, 0, 1))  # (n, 6)
        # 쿠션은 포켓 입구에서 끊김 → 포켓 원을 비켜 입구로 빠져나간 공(중심이 쿠션선 밖으로 r 이상)도 들어간 것
        c = np.asarray(self.corners, np.float32)
        out = np.array([cv2.pointPolygonTest(c, (float(x), float(y)), True) < -self.r for x, y in self.P[idx]])
        for m in np.flatnonzero((d.min(1) < self.prm.pocket_ratio * self.r) | out):
            i = idx[m]
            self.alive[i] = False
            self.V[i] = 0.0
            self.W[i] = 0.0
            self.potted[self.ids[i]] = int(d[m].argmin())

    def positions(self) -> dict[int, np.ndarray]:
        return {n: self.P[i].copy() for i, n in enumerate(self.ids) if self.alive[i]}
