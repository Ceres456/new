"""탑다운 슈터 환경 (Unity <-> Python TCP lockstep, Gym 스타일).

Python이 TCP 서버(127.0.0.1:5555), Unity(ShooterAgent)가 클라이언트.
메시지: UTF-8 JSON 한 줄 + "\\n".
Unity는 원본 값만 보내고, 상대좌표 변환/정규화(_state), 보상(_reward), 종료(_done)는 여기서 한다.

좌표 규약 (Unity와 동일):
  yaw(도): 0 = +z 방향, 오른쪽(시계 방향)으로 증가
  몸 기준 좌표: x = 오른쪽, z = 앞
"""
import json
import math
import socket

# ---- Unity 씬/인스펙터 값과 맞출 것 ----
ARENA = 20.0            # 아레나 한 변
MAX_SPEED = 5.0         # ShooterUnit.moveSpeed
BULLET_SPEED = 15.0     # ShooterUnit.bulletSpeed
MAX_HP = 3.0            # ShooterUnit.maxHealth
FIRE_COOLDOWN = 0.5     # ShooterUnit.fireCooldown
RAY_LENGTH = 15.0       # ShooterAgent.RayLength
MAX_BULLETS = 4
N_RAYS = 8

# ---- 보상 튜닝 값 ----
AIM_TOLERANCE = 20.0          # 이 각도(도) 안에 상대가 있어야 "겨눈 발사"로 인정
WASTED_SHOT_PENALTY = 0.03    # 안 겨누고 쏜 발사에 붙는 추가 벌점
EXPLORE_CELL = 2.5            # 탐색 보상용 격자 한 칸 크기 (아레나 20 → 8x8칸)
MEMORY_STEPS = 50            # 상대를 놓친 시간을 이 결정 수(= 5초)로 나눠 0~1로 정규화
MAP_SLOTS = 2                # 맵 원-핫 칸 수 (맵 1~2). 지금은 맵 1만 있음
TERRAIN_H = 1.5              # ShooterTerrain.platformHeight (높이 정규화용). 평지에서 유닛 중심 높이는 1


def _to_body(yaw_deg, dx, dz):
    """월드 벡터(dx, dz)를 yaw 기준 몸 좌표(오른쪽, 앞)로 변환"""
    y = math.radians(yaw_deg)
    fx, fz = math.sin(y), math.cos(y)        # 앞
    rx, rz = math.cos(y), -math.sin(y)       # 오른쪽
    return dx * rx + dz * rz, dx * fx + dz * fz


class ShooterEnv:
    STATE_DIM = 4 + 10 + MAX_BULLETS * 5 + N_RAYS + 1   # = 43 (높이 관측을 켜면 +2 = 45, state_dim() 참고)
    ACTION_DIM = 4                                       # mx, mz, turn, fire

    @staticmethod
    def state_dim(height_obs=False, map_obs=False):
        """43 (기본) / 45 (높이 2개) / 50 (높이 2개 + 절대위치 2 + 진영 1 + 맵 원-핫 2). map_obs는 높이도 포함"""
        return (ShooterEnv.STATE_DIM + (2 if (height_obs or map_obs) else 0)
                + (3 + MAP_SLOTS if map_obs else 0))

    def __init__(self, host="127.0.0.1", port=5555, max_steps=300, wasted_shot_penalty=WASTED_SHOT_PENALTY,
                 explore_bonus=0.0, terrain=False, height_obs=False, map_obs=False):
        """max_steps: 결정 횟수 기준 (decisionPeriod 5 → 300 = 물리 1500스텝 ≈ 30초)
        wasted_shot_penalty: 겨누지 않고 쏜 발사의 추가 벌점 (0이면 끔 — 비교 실험용)
        explore_bonus: 상대가 안 보일 때 판마다 '처음 가 보는 격자 칸'에 주는 보상 (0이면 끔 = 기존 A/C/E와 동일)
        terrain: True면 Unity에 높이 지형(단 + 경사로)을 켜라고 한다 (엄폐물은 지형을 피해 무작위 배치). False = 평지(기존)
        height_obs: True면 상태에 높이 2개(내 높이, 마지막으로 본 상대와의 높이 차)를 덧붙여 45차원으로 만든다.
                    False면 43차원 그대로 (기존 A/C/E 모델을 지형에서 시험할 때 terrain만 켜고 이건 끈다)
        map_obs: True면 고정 맵용 정보(내 절대 위치 x,z, 진영, 맵 번호 원-핫)까지 덧붙여 50차원 (높이 2개 포함).
                 고정 맵에서는 '어디서 시작했고 어느 맵인지'를 알아야 위치별 전술을 쓸 수 있다"""
        self.max_steps = max_steps
        self.wasted_shot_penalty = wasted_shot_penalty
        self.explore_bonus = explore_bonus
        self.terrain = terrain
        self.height_obs = height_obs
        self.map_obs = map_obs
        self.map_id = 0              # 지금 판의 고정 맵 번호 (0 = 없음)
        self.side = 0                # 지금 판에서 에이전트의 진영 (0 = A, 1 = B)
        self.visited = set()
        self.steps = 0
        self.prev = None
        self.bot_level = 1
        self.aim_shaping = None      # None이면 bot_level <= 1일 때 자동 켬
        self.done_reason = ""
        self.truncated = False
        self.fired = False
        self.mem = self._new_mem()

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(1)
        print(f"Unity 접속 대기 중... ({host}:{port})  → Unity에서 Play를 누르세요", flush=True)

        self.conn, addr = self.server.accept()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.conn.makefile("r", encoding="utf-8", newline="\n")
        print(f"Unity 연결됨: {addr}", flush=True)

        self._recv()    # Unity가 처음 보내는 관측 한 줄은 버린다

    # ------------------------------------------------------------ 통신
    def _send(self, msg):
        self.conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def _recv(self):
        line = self.rfile.readline()
        if not line:
            raise ConnectionError("Unity 연결이 끊어졌습니다.")
        return json.loads(line)

    # ------------------------------------------------------------ Gym API
    def reset(self, bot_level=None, obstacles=None, speed=0.0, random_map=None, map_id=None, side=None):
        """bot_level: 0~3 (None이면 유지) / obstacles: True·False·None(유지) / speed: timeScale (0이면 무시)
        random_map: True면 엄폐물 배치를 판마다 무작위로, False면 고정 맵, None이면 유지
        map_id: 고정 맵 번호 1~ (None/0이면 사용 안 함). 켜면 엄폐물/무작위 지형은 Unity에서 꺼지고 스폰이 진영별로 고정됨
        side: 고정 맵에서 에이전트의 진영 0(A, 고지대) / 1(B, 저지대). None이면 0"""
        msg = {"cmd": "reset", "speed": float(speed), "terrain": 1 if self.terrain else 0}   # 매번 명시 (이전 판 설정이 남지 않게)
        self.map_id = int(map_id) if map_id else 0
        self.side = int(side) if side else 0
        msg["map"] = self.map_id
        msg["side"] = self.side
        if random_map is not None:
            msg["randomMap"] = 1 if random_map else 0
        if bot_level is not None:
            msg["botLevel"] = int(bot_level)
            self.bot_level = int(bot_level)
        if obstacles is not None:
            msg["obstacles"] = 1 if obstacles else 0
        self._send(msg)
        obs = self._recv()
        self.steps = 0
        self.prev = obs
        self.done_reason = ""
        self.truncated = False
        self.mem = self._new_mem()
        self._update_memory(obs)
        self.visited = set()
        if self.explore_bonus > 0:
            self._explore(obs)          # 시작 칸은 방문으로만 표시 (보상 없음)
        return self._state(obs)

    def step(self, action):
        a = [max(-1.0, min(1.0, float(v))) for v in action]
        self._send({"cmd": "step", "mx": a[0], "mz": a[1], "turn": a[2], "fire": a[3]})
        obs = self._recv()
        self.steps += 1
        self.fired = obs["cd"] > self.prev["cd"]      # 이번 결정 동안 발사했는지 (명중률 집계용)

        done, reason = self._done(obs)
        reward = self._reward(self.prev, obs, reason)
        if self.explore_bonus > 0:
            reward += self._explore(obs)
        self.done_reason = reason
        self.truncated = reason == "timeout"
        self.prev = obs
        self._update_memory(obs)
        return self._state(obs), reward, done

    def close(self):
        try:
            self._send({"cmd": "quit"})
        except OSError:
            pass
        for s in (self.rfile, self.conn, self.server):
            try:
                s.close()
            except OSError:
                pass

    # ------------------------------------------------------------ 정의부 (여기만 바꾸면 됨)
    @staticmethod
    def _new_mem():
        return {"ever": False, "since": 0, "x": 0.0, "z": 0.0, "y": 1.0, "yaw": 0.0, "hp": MAX_HP}

    def _update_memory(self, o):
        """안개 처리: 상대가 보일 때만 위치를 기억하고, 안 보이면 경과 시간만 센다"""
        m = self.mem
        if o["seen"]:
            m.update(ever=True, since=0, x=o["ex"], z=o["ez"], y=o.get("ey", 1.0), yaw=o["eyaw"], hp=o["ehp"])
        else:
            m["since"] += 1

    def _explore(self, o):
        """[보상 계산 전용] 아레나를 EXPLORE_CELL 크기 격자로 나눠, 이번 판에 처음 밟는 칸이면 explore_bonus.
        상대가 보이는 동안 밟은 칸은 방문 표시만 하고 보상은 없다 (찾는 동안의 이동만 장려)"""
        n = int(ARENA // EXPLORE_CELL)
        cx = min(max(int((o["px"] + ARENA / 2) // EXPLORE_CELL), 0), n - 1)
        cz = min(max(int((o["pz"] + ARENA / 2) // EXPLORE_CELL), 0), n - 1)
        if (cx, cz) in self.visited:
            return 0.0
        self.visited.add((cx, cz))
        return 0.0 if o["seen"] else self.explore_bonus

    @staticmethod
    def _enemy_body(o):
        """[보상 계산 전용] 내 몸 기준 상대의 '실제' 위치(오른쪽, 앞). 상태(관측)에는 쓰지 않는다"""
        return _to_body(o["yaw"], o["ex"] - o["px"], o["ez"] - o["pz"])

    def _angle_err(self, o):
        """상대가 정면에서 몇 도 벗어났는지 (오른쪽 +)"""
        bx, bz = self._enemy_body(o)
        return math.degrees(math.atan2(bx, bz))

    def _state(self, o):
        """원본 관측 → 정규화된 상태 벡터 (길이 STATE_DIM)"""
        yaw = o["yaw"]
        vbx, vbz = _to_body(yaw, o["vx"], o["vz"])
        # 상대 정보는 '보일 때만' 실시간 값. 안 보이면 마지막으로 본 위치(내 현재 몸 기준으로 재계산)만 안다.
        m = self.mem
        if m["ever"]:
            rbx, rbz = _to_body(yaw, m["x"] - o["px"], m["z"] - o["pz"])
            if o["seen"]:
                rvx, rvz = _to_body(yaw, o["evx"] - o["vx"], o["evz"] - o["vz"])
            else:
                rvx = rvz = 0.0
            dyaw = math.radians(m["yaw"] - yaw)
            sn, cs, ehp = math.sin(dyaw), math.cos(dyaw), m["hp"]
        else:                                   # 아직 한 번도 못 봄
            rbx = rbz = rvx = rvz = sn = cs = 0.0
            ehp = MAX_HP

        s = [
            o["hp"] / MAX_HP,
            min(o["cd"] / FIRE_COOLDOWN, 1.0),
            vbx / MAX_SPEED,
            vbz / MAX_SPEED,
            # 상대 (마지막으로 본 값)
            rbx / ARENA, rbz / ARENA,
            rvx / (2 * MAX_SPEED), rvz / (2 * MAX_SPEED),
            ehp / MAX_HP,
            1.0 if o["seen"] else 0.0,
            sn, cs,
            min(m["since"] / MEMORY_STEPS, 1.0),     # 놓친 지 얼마나 됐는지
            1.0 if m["ever"] else 0.0,               # 지금까지 본 적 있는지
        ]
        # 적 총알 (가까운 순, 없으면 0 + 존재 플래그 0)
        b = o["bullets"]
        for i in range(MAX_BULLETS):
            if i < o["bulletCount"]:
                bx, bz = _to_body(yaw, b[i * 4] - o["px"], b[i * 4 + 1] - o["pz"])
                bvx, bvz = _to_body(yaw, b[i * 4 + 2], b[i * 4 + 3])
                s += [bx / ARENA, bz / ARENA, bvx / BULLET_SPEED, bvz / BULLET_SPEED, 1.0]
            else:
                s += [0.0] * 5
        s += [d / RAY_LENGTH for d in o["rays"]]
        s.append(1.0 if o["bumped"] else 0.0)
        if self.height_obs or self.map_obs:
            py = o.get("py", 1.0)
            s.append((py - 1.0) / TERRAIN_H)                                   # 내 지면 높이 (평지 0, 단 위 1)
            s.append((m["y"] - py) / TERRAIN_H if m["ever"] else 0.0)          # 마지막으로 본 상대의 상대 높이
        if self.map_obs:
            s.append(o["px"] / (ARENA / 2))                                    # 내 절대 위치 (-1~1)
            s.append(o["pz"] / (ARENA / 2))
            s.append(float(self.side))                                         # 진영 (0 = A, 1 = B)
            s += [1.0 if self.map_id == k + 1 else 0.0 for k in range(MAP_SLOTS)]   # 맵 원-핫
        return s

    def _done(self, o):
        """(done, reason) — reason: win / lose / draw / timeout / ''"""
        me_dead, en_dead = o["hp"] <= 0, o["ehp"] <= 0
        if me_dead and en_dead:
            return True, "draw"
        if en_dead:
            return True, "win"
        if me_dead:
            return True, "lose"
        if self.steps >= self.max_steps:
            return True, "timeout"
        return False, ""

    def _reward(self, prev, o, reason):
        r = 1.0 * o["hitsDealt"] - 1.0 * o["hitsTaken"]
        r -= 0.001                                      # 매 스텝 (질질 끌지 않게)
        if o["bumped"]:
            r -= 0.005
        if o["cd"] > prev["cd"]:                        # 쿨다운이 올랐다 = 이번에 발사함
            r -= 0.01                                   # 난사 방지 (명중 보상 +1에 비해 작게)
            # 헛발질 벌점: 쏠 때(= prev 시점의 판단) 상대가 안 보이거나 정면에서 많이 벗어나 있었으면 추가 벌점
            if not prev["seen"] or abs(self._angle_err(prev)) > AIM_TOLERANCE:
                r -= self.wasted_shot_penalty
        shaping = self.aim_shaping if self.aim_shaping is not None else self.bot_level <= 1
        if shaping and o["seen"] and abs(self._angle_err(o)) < 10.0:
            r += 0.003                                  # 초반 학습 보조 (레벨 2부터 자동으로 꺼짐)
        if reason == "win":
            r += 3.0
        elif reason == "lose":
            r -= 3.0
        elif reason == "timeout":
            r -= 0.3
        return r
