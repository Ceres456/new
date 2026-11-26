# Unity 탑다운 슈터 강화학습 (PPO)

Unity로 만든 1:1 탑다운 슈터에서 PPO 에이전트를 학습시키는 프로젝트입니다.
ML-Agents를 쓰지 않고, Unity와 Python(PyTorch)이 TCP 소켓으로 직접 통신합니다.

## 주요 기능

- **부분 관측**: 정면 120° 시야 안에 있고 가려지지 않은 상대만 보입니다. 놓치면 마지막으로 본 위치만 기억합니다.
- **규칙 봇 4단계**: 정지(0) → 배회(1) → 가끔 사격(2) → 조준·추적·수색(3)
- **학습 방식**: 커리큘럼(승률이 기준을 넘으면 승급), 레벨 섞기, 자가 대전
- **환경 변형**: 평지, 무작위 엄폐물, 높이 지형(단 + 경사로), 고정 맵 2종
- **평가**: 봇 상대 승률(95% 신뢰구간), 모델 대 모델 대전, 학습 곡선 그래프

## 구조

```
Python (TCP 서버, 127.0.0.1:5555)          Unity (클라이언트)
  상태 정규화 · 보상 · 종료 판정 · PPO  <-->  물리 · 시야 · 총알 · 맵
             행동 (JSON 한 줄)  -->
             <--  원본 관측 (JSON 한 줄)
```

보상이나 상태 구성을 바꿀 때는 Python만 수정하면 되고, Unity를 다시 컴파일할 필요가 없습니다.

| 경로 | 내용 |
|---|---|
| `Assets/Scripts/Shooter/` | 유닛, 총알, 에이전트(통신), 규칙 봇, 지형, 고정 맵 |
| `Assets/Editor/` | 씬 자동 생성 메뉴 (`Tools > RL`) |
| `Assets/Scenes/ShooterScene.unity` | 슈터 씬 |
| `python/shooter_env.py` | 환경: 상태, 행동, 보상, 종료 조건 |
| `python/train_shooter.py` | PPO 학습 / 모델 실행 |
| `python/evaluate.py` | 봇 상대 평가 |
| `python/duel.py`, `python/duel_env.py` | 모델 대 모델 대전 |
| `python/plot_logs.py` | 학습 곡선 그래프 |
| `python/models/`, `python/logs/` | 학습된 모델, 학습 기록 CSV |
| `python/backup_before_*/` | 기능을 추가하기 전의 코드 백업 |

`Assets/Scripts/BallAgent.cs`, `python/unity_env.py`, `python/train_ppo.py`는 공을 목표 지점으로 보내는 앞선 예제입니다.
`train_ppo.py`의 `ActorCritic` 신경망은 슈터에서도 사용합니다.

## 준비

개발에 사용한 버전:

- Unity **2022.3.62f3**
- Python **3.10.11**
- PyTorch **2.14.1 (CPU)**

```powershell
cd python
```

```powershell
pip install -r requirements.txt
```

그래프를 그리려면 matplotlib도 필요합니다.

```powershell
pip install matplotlib
```

## 실행 방법

아래 명령은 모두 `python` 폴더에서 실행합니다.
**Python 명령을 먼저 실행하고**, "Unity 접속 대기 중"이 뜨면 Unity에서 `ShooterScene`을 열고 **Play**를 누릅니다.

### 직접 플레이

Python 없이 Unity에서 Play만 누르면 키보드 모드가 됩니다.

- 이동: `WASD` (화면 기준)
- 조준: 마우스
- 발사: 좌클릭

맵과 봇 난이도는 Agent 오브젝트의 인스펙터(`Map Manual`, `Bot Level Manual`)에서 바꿉니다.

### 통신 확인 (무작위 행동)

```powershell
python -u test_shooter_random.py --episodes 3 --bot-level 1 --speed 1
```

### 학습된 모델 보기

평지 + 무작위 엄폐물, 레벨 3 봇 상대:

```powershell
python -u train_shooter.py --play --run-name A_base --level 3 --random-map
```

고정 맵:

```powershell
python -u train_shooter.py --play --run-name M12_mix --maps 1 2 --map-obs --level 3
```

모델마다 입력 크기가 달라서 `--play`에는 학습 때와 같은 관측 옵션을 줘야 합니다.

| 모델 폴더 (`models/`) | 입력 차원 | `--play` 관측 옵션 |
|---|---|---|
| `A_base`, `C_nocurr`, `D_nopenalty`, `E_mixed`, `F_explore` (`_s2` 포함) | 43 | 없음 |
| `M12_noobs`, `S_selfplay` | 45 | `--height-obs` |
| `M12_mix` | 50 | `--map-obs` |

`evaluate.py`와 `duel.py`는 모델 파일에서 입력 크기를 읽어 자동으로 맞춥니다.

### 학습

커리큘럼 학습 (봇 레벨 0 → 3):

```powershell
python -u train_shooter.py --run-name my_run --random-map --total-steps 1000000
```

이어서 학습:

```powershell
python -u train_shooter.py --run-name my_run --random-map --total-steps 1000000 --resume
```

자가 대전:

```powershell
python -u train_shooter.py --run-name my_selfplay --self-play --init-from models/M12_mix/shooter_latest.pt --maps 1 2 --map-obs --total-steps 1000000
```

> **주의:** `--resume` 없이 기존 `--run-name`을 다시 쓰면 모델과 로그를 덮어씁니다(자가 대전은 실행이 막힙니다).
> `--run-name`을 생략하면 `models/shooter_latest.pt`에 저장됩니다. 새 실험에는 새 이름을 쓰세요.

| 옵션 | 설명 |
|---|---|
| `--start-level 3` | 커리큘럼 없이 레벨 3부터 |
| `--mix-levels 0 1 2 3` | 판마다 봇 레벨 무작위 |
| `--wasted-penalty 0` | 조준하지 않고 쏜 발사의 벌점 끄기 |
| `--explore-bonus 0.02` | 탐색 보상 켜기 |
| `--terrain`, `--height-obs` | 높이 지형, 높이 관측 |
| `--maps 1 2`, `--map-obs` | 고정 맵, 맵 정보 관측 |

전체 옵션은 `python train_shooter.py --help`로 확인합니다.

### 평가

봇 상대 (`--out`을 생략하면 `eval_results.csv`를 덮어씁니다):

```powershell
python -u evaluate.py --models A=models/A_base/shooter_latest.pt C=models/C_nocurr/shooter_latest.pt --episodes 50 --random-map --out my_eval.csv
```

모델 대 모델:

```powershell
python -u duel.py --a M12=models/M12_mix/shooter_latest.pt --b NOOBS=models/M12_noobs/shooter_latest.pt --maps 1 2 --episodes 100 --out my_duel.csv
```

학습 곡선:

```powershell
python plot_logs.py A_base C_nocurr --out my_curves.png
```

## 환경 정의

### 행동 (연속값 4개, -1 ~ 1)

| 순서 | 의미 |
|---|---|
| 1 | 좌우 이동 |
| 2 | 앞뒤 이동 |
| 3 | 회전 |
| 4 | 발사 (0보다 크면 발사) |

### 관측 (기본 43차원)

| 항목 | 차원 |
|---|---|
| 내 상태: 체력, 발사 쿨다운, 속도 | 4 |
| 상대: 마지막으로 본 위치·속도·방향·체력, 시야 여부, 놓친 시간 | 10 |
| 보이는 상대 총알 최대 4발 | 20 |
| 8방향 거리 센서 (벽·엄폐물) | 8 |
| 직전에 벽에 부딪혔는지 | 1 |

`--height-obs`는 높이 2개를 더해 45차원, `--map-obs`는 여기에 위치·진영·맵 번호를 더해 50차원이 됩니다.

### 보상

| 상황 | 보상 |
|---|---|
| 명중 / 피격 | +1 / -1 |
| 승리 / 패배 | +3 / -3 |
| 시간 초과 (300 결정, 약 30초) | -0.3 |
| 매 결정 | -0.001 |
| 벽·엄폐물에 부딪힘 | -0.005 |
| 발사 | -0.01 |
| 상대가 안 보이거나 20° 넘게 벗어난 채 발사 (추가) | -0.03 |
| 상대를 10° 안으로 조준 (봇 레벨 0~1) | +0.003 |
| 탐색 보상 (`--explore-bonus`, 기본 꺼짐) | 설정값 |
