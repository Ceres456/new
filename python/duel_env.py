"""모델 대 모델용 환경: ShooterEnv에 '빨강도 Python이 조종' 기능만 덧붙인다.

파랑(학습/평가 주체)의 상태, 보상, 종료 판정은 ShooterEnv 그대로이고, 빨강의 상태는 같은 함수로
빨강 시점의 관측(mirror)을 넣어 만든다. 그래서 파랑으로 학습한 모델을 빨강에도 그대로 쓸 수 있다.
Unity 쪽은 reset의 duel=1이면 규칙 봇을 끄고 step의 mx2, mz2, turn2, fire2로 빨강을 움직인다.
"""
import torch

from shooter_env import ShooterEnv

OPP_ACTION_KEYS = ("mx2", "mz2", "turn2", "fire2")


def mirror(o):
    """원본 관측 → 빨강 시점의 관측 (키 이름은 파랑 관측과 같게)"""
    return {
        "px": o["ex"], "pz": o["ez"], "vx": o["evx"], "vz": o["evz"],
        "yaw": o["eyaw"], "hp": o["ehp"], "cd": o["ecd"], "py": o["ey"],
        "ex": o["px"], "ez": o["pz"], "evx": o["vx"], "evz": o["vz"],
        "eyaw": o["yaw"], "ehp": o["hp"], "ey": o["py"],
        "seen": o["seen2"],
        "bullets": o["bullets2"], "bulletCount": o["bulletCount2"], "rays": o["rays2"],
        "hitsDealt": o["hitsDealt2"], "hitsTaken": o["hitsTaken2"], "bumped": o["bumped2"],
    }


def act(model, state, stochastic=False):
    """stochastic=False: 평균 행동 (평가), True: 분포에서 뽑기 (자가 대전의 상대)"""
    with torch.no_grad():
        s = torch.as_tensor(state, dtype=torch.float32)
        return (model.dist(s).sample() if stochastic else model.actor(s)).numpy()


class OpponentView(ShooterEnv):
    """빨강의 상태를 만드는 부분만 (소켓 없음). 상태 구성과 '마지막으로 본 상대' 기억은 ShooterEnv 것을 따로 하나 더 쓴다"""

    def __init__(self, height_obs=False, map_obs=False):   # super().__init__()은 서버를 여는 코드라 부르지 않는다
        self.height_obs = height_obs
        self.map_obs = map_obs
        self.map_id = 0
        self.side = 0
        self.mem = self._new_mem()

    def observe(self, o):
        r = mirror(o)
        self._update_memory(r)
        return self._state(r)


class DuelEnv(ShooterEnv):
    """reset(opp_obs=(height_obs, map_obs))면 빨강을 모델이 조종, opp_obs=None이면 기존 규칙 봇 (bot_level)"""

    def __init__(self, *args, **kwargs):
        self.opp = None              # OpponentView (None이면 이번 판은 규칙 봇)
        self.opp_state = None        # 빨강 모델에 넣을 상태
        self._opp_action = None
        super().__init__(*args, **kwargs)

    def reset(self, opp_obs=None, **kwargs):
        self.opp = None if opp_obs is None else OpponentView(*opp_obs)
        self.opp_state = None
        # 조준 보조 보상은 약한 봇용이라 모델 상대로는 끈다 (None = 기존처럼 봇 레벨에 따라 자동)
        self.aim_shaping = None if self.opp is None else False
        state = super().reset(**kwargs)
        if self.opp is not None:
            if not self.prev.get("duel"):
                raise RuntimeError("Unity가 모델 대 모델 모드로 바뀌지 않았습니다. Play를 끄고 스크립트가 "
                                   "다시 컴파일됐는지(Console에 오류가 없는지) 확인한 뒤 다시 실행하세요.")
            self.opp.map_id = self.map_id
            self.opp.side = 1 - self.side if self.map_id else 0     # 빨강은 파랑의 반대 진영
            self.opp_state = self.opp.observe(self.prev)
        return state

    def step(self, action, opp_action=None):
        if self.opp is not None:
            if opp_action is None:
                raise ValueError("모델 대 모델 판에서는 opp_action이 필요합니다")
            self._opp_action = [max(-1.0, min(1.0, float(v))) for v in opp_action]
        state, reward, done = super().step(action)
        if self.opp is not None:
            self.opp_state = self.opp.observe(self.prev)
        return state, reward, done

    def _send(self, msg):
        if msg["cmd"] == "reset":
            msg["duel"] = 0 if self.opp is None else 1
        elif msg["cmd"] == "step" and self.opp is not None:
            msg.update(zip(OPP_ACTION_KEYS, self._opp_action))
        super()._send(msg)
