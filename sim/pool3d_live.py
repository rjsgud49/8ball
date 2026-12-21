"""친구와 대전: 상대가 조준하는 모습(큐 방향·당기기·당점·공 옮기기)을 바로바로 보여 줌.
치는 쪽이 초당 HZ 번 aim 메시지를 보내고, 보는 쪽은 마지막 것을 향해 부드럽게 움직임. 보여 주기만 함: 실제 샷은 shot 메시지의 값으로.
번호 없는 메시지라 잃어버려도 되고, 이 기능이 없는 v1.2.1 이하는 그냥 무시함 → 섞여도 대전 가능."""
from __future__ import annotations

import math

HZ = 20
KEEP = 1.0  # 초: 안 움직여도 이만큼마다 한 번 (끊겼다 다시 이어진 상대도 따라오게)
SMOOTH = 20.0  # 1/초: 클수록 빨리 따라감 (약 0.05초 뒤처짐)
FIELDS = {"phi": (-360.0, 360.0), "theta": (0.0, 90.0), "a": (-0.7, 0.7), "b": (-0.7, 0.7),
          "x": (0.0, 1.0)}  # x = 큐를 뒤로 당긴 거리 (m)


def message(key: list, cue, x: float, ball_xy, show_cue: bool) -> dict:
    """key = [판 번호, 샷 번호]: 앞 샷의 늦은 메시지를 다음 차례에 쓰지 않게."""
    vals = {"phi": cue.phi, "theta": cue.theta, "a": cue.a, "b": cue.b, "x": x}
    return {"t": "aim", "key": key, "cue": show_cue, "ball": [round(float(v), 4) for v in ball_xy],
            **{k: round(float(v), 4) for k, v in vals.items()}}


def check(msg, key: list, table) -> dict | None:
    """상대가 보낸 값 중 이번 샷의 것만, 범위 안으로. 이상하면 None (화면이 깨지거나 게임이 죽지 않게)."""
    if not isinstance(msg, dict) or msg.get("key") != key:
        return None
    try:
        got = {k: (float(msg[k]), lo, hi) for k, (lo, hi) in FIELDS.items()}
        bx, by = msg["ball"]
        got.update(bx=(float(bx), 0.0, table.w), by=(float(by), 0.0, table.l))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v, _, _ in got.values()):
        return None
    return {k: min(max(v, lo), hi) for k, (v, lo, hi) in got.items()} | {"cue": msg.get("cue") is True}


def step(cur: dict, to: dict, dt: float) -> dict:
    """cur 에서 to 쪽으로 dt 초만큼. 방향(phi)은 가까운 쪽으로 돎."""
    k = 1 - math.exp(-dt * SMOOTH)
    out = {n: cur[n] + (to[n] - cur[n]) * k for n in to if n != "cue"}
    out["phi"] = (cur["phi"] + ((to["phi"] - cur["phi"] + 180) % 360 - 180) * k) % 360
    return out | {"cue": to["cue"]}
