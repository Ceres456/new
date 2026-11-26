"""Unity <-> Python TCP lockstep 환경 (Gym 스타일).

Python이 TCP 서버, Unity가 클라이언트. 메시지는 UTF-8 JSON 한 줄 + "\\n".
Unity는 원본 값만 보내고, 상태 정규화(_state) / 보상(_reward) / 종료(_done)는 여기서 한다.
보상을 바꿀 때 Unity를 다시 컴파일할 필요가 없다.
"""
import json
import math
import socket

# 원본 관측값 정규화에 쓰는 상수 (Unity 씬과 맞출 것)
AREA_HALF = 5.0        # 바닥 Plane 10x10 → 반폭 5
MAX_SPEED = 8.0        # 속도 정규화용 대략 최댓값
FALL_Y = -1.0          # 이보다 낮으면 낙하
REACH_DIST = 0.6       # 목표 도달 거리(Unity 트리거의 보조 판정)


class UnityEnv:
    STATE_DIM = 7
    ACTION_DIM = 2

    def __init__(self, host="127.0.0.1", port=5555, max_steps=1000):
        self.max_steps = max_steps
        self.steps = 0
        self.prev_obs = None
        self.done_reason = ""
        self.truncated = False      # 최대 스텝으로 끝났는지 (PPO 부트스트랩용)

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(1)
        print(f"Unity 접속 대기 중... ({host}:{port})  → Unity에서 Play를 누르세요", flush=True)

        self.conn, addr = self.server.accept()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.conn.makefile("r", encoding="utf-8", newline="\n")
        print(f"Unity 연결됨: {addr}", flush=True)

        # Unity가 첫 FixedUpdate에서 보내는 관측 한 줄은 버린다
        self._recv()

    # ------------------------------------------------------------ 통신
    def _send(self, msg: dict):
        self.conn.sendall((json.dumps(msg) + "\n").encode("utf-8"))

    def _recv(self) -> dict:
        line = self.rfile.readline()
        if not line:
            raise ConnectionError("Unity 연결이 끊어졌습니다.")
        return json.loads(line)

    # ------------------------------------------------------------ Gym API
    def reset(self, speed=0.0, obstacles=None):
        """speed: Time.timeScale (0이면 무시), obstacles: True/False/None(유지)"""
        msg = {"cmd": "reset", "speed": float(speed)}
        if obstacles is not None:
            msg["obstacles"] = 1 if obstacles else 0
        self._send(msg)
        obs = self._recv()
        self.steps = 0
        self.prev_obs = obs
        self.done_reason = ""
        self.truncated = False
        return self._state(obs)

    def step(self, action):
        fx = max(-1.0, min(1.0, float(action[0])))
        fz = max(-1.0, min(1.0, float(action[1])))
        self._send({"cmd": "step", "fx": fx, "fz": fz})
        obs = self._recv()
        self.steps += 1

        done, reason = self._done(obs)
        reward = self._reward(self.prev_obs, obs, reason)
        self.done_reason = reason
        self.truncated = reason == "timeout"
        self.prev_obs = obs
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
    def _dist(obs):
        return math.hypot(obs["tx"] - obs["px"], obs["tz"] - obs["pz"])

    def _state(self, obs):
        """원본 관측 → 정규화된 상태 벡터 (길이 STATE_DIM)"""
        return [
            obs["px"] / AREA_HALF,
            obs["pz"] / AREA_HALF,
            obs["vx"] / MAX_SPEED,
            obs["vz"] / MAX_SPEED,
            (obs["tx"] - obs["px"]) / (2 * AREA_HALF),
            (obs["tz"] - obs["pz"]) / (2 * AREA_HALF),
            1.0 if obs["collided"] else 0.0,
        ]

    def _done(self, obs):
        """(done, reason) — reason: reached / fell / timeout / ''"""
        if obs["reached"] or self._dist(obs) < REACH_DIST:
            return True, "reached"
        if obs["py"] < FALL_Y:
            return True, "fell"
        if self.steps >= self.max_steps:
            return True, "timeout"
        return False, ""

    def _reward(self, prev, obs, reason):
        r = (self._dist(prev) - self._dist(obs)) * 1.0   # 목표에 가까워진 만큼
        r -= 0.002                                         # 시간 페널티
        if obs["collided"]:
            r -= 0.05
        if reason == "reached":
            r += 1.0
        elif reason == "fell":
            r -= 1.0
        return r
