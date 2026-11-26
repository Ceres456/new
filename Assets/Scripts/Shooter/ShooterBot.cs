using UnityEngine;

// 상대 봇. level로 난이도 조절 (reset 명령의 botLevel로 Python이 바꿈).
// 봇도 시야(ShooterUnit.fov + 엄폐물)로만 상대를 본다. 안 보이면 마지막으로 본 위치만 안다.
//  0: 가만히 서 있음, 사격 안 함
//  1: 무작위로 돌아다님, 사격 안 함
//  2: 돌아다니다가 상대를 보면 대충 조준해서 가끔 사격 (마지막 위치 쪽을 계속 봄)
//  3: 상대를 보면 정확히 조준 + 좌우 이동 + 거리 유지, 놓치면 마지막 위치로 추적, 못 찾으면 수색
// human = true면 사람이 직접 조작 (WASD 화면 기준 이동, 마우스 방향을 바라봄, 좌클릭 발사)
[RequireComponent(typeof(ShooterUnit))]
public class ShooterBot : MonoBehaviour
{
    [Range(0, 3)] public int level = 1;
    public bool human = false;
    // true면 봇 규칙(과 사람 조작)을 끄고 ShooterAgent가 이 유닛을 조종한다 (모델 대 모델). reset 명령의 duel로 켠다
    [System.NonSerialized] public bool external;
    public ShooterUnit enemy;
    public float arenaHalf = 8f;
    [Tooltip("상대를 놓친 뒤 이 시간(초)이 지나면 추적을 포기하고 수색")]
    public float forgetTime = 4f;

    ShooterUnit unit;
    Vector3 wanderTarget, lastSeen;
    bool hasTarget;
    float wanderTimer, aimErrTimer, aimErr, fireTimer, lostTimer, t;
    bool fireRoll;

    void Awake() => unit = GetComponent<ShooterUnit>();

    public void OnReset()
    {
        wanderTimer = 0f; aimErrTimer = 0f; fireTimer = 0f; lostTimer = 0f; t = 0f;
        hasTarget = false;
    }

    void FixedUpdate()
    {
        if (external) return;     // 모델 대 모델: Tick은 ShooterAgent가 부른다 (여기서도 부르면 서로 덮어씀)
        float dt = Time.fixedDeltaTime;
        t += dt;

        if (human)
        {
            unit.HumanTick();     // WASD 이동 / 마우스 방향 / 좌클릭 발사
            return;
        }
        if (enemy == null || !unit.Alive || level <= 0)
        {
            unit.Tick(0f, 0f, 0f, false);
            return;
        }

        // ---- 시야: 보이면 위치를 갱신, 놓치면 마지막 위치를 일정 시간 기억
        bool visible = unit.CanSee(enemy);
        if (visible)
        {
            lastSeen = enemy.rb.position;
            hasTarget = true;
            lostTimer = 0f;
        }
        else if (hasTarget)
        {
            lostTimer += dt;
            Vector3 d = lastSeen - unit.rb.position;
            d.y = 0f;
            if (lostTimer > forgetTime || d.sqrMagnitude < 2.25f) hasTarget = false;   // 도착했는데 없으면 포기
        }

        wanderTimer -= dt;
        if (wanderTimer <= 0f || (wanderTarget - unit.rb.position).sqrMagnitude < 1f)
        {
            wanderTarget = new Vector3(Random.Range(-arenaHalf, arenaHalf), 1f, Random.Range(-arenaHalf, arenaHalf));
            wanderTimer = 2.5f;
        }

        float strafe = 0f, forward = 0f, turn = 0f;
        bool fire = false;

        if (level == 1)
        {
            turn = TurnToward(wanderTarget, 0f);
            forward = 0.8f;
        }
        else if (level == 2)
        {
            aimErrTimer -= dt;
            if (aimErrTimer <= 0f) { aimErr = Random.Range(-25f, 25f); aimErrTimer = 1f; }
            fireTimer -= dt;
            if (fireTimer <= 0f) { fireRoll = Random.value < 0.5f; fireTimer = 0.4f; }

            float walkTurn = TurnToward(wanderTarget, 0f);
            if (hasTarget)
            {
                // 마지막으로 본 쪽을 오차를 두고 조준하면서 걷는다
                float aimTurn = TurnToward(lastSeen, aimErr);
                bool aligned = Mathf.Abs(AngleTo(lastSeen)) < 40f;
                turn = aligned ? aimTurn : walkTurn * 0.5f + aimTurn * 0.5f;
                fire = visible && fireRoll && Mathf.Abs(AngleTo(lastSeen) - aimErr) < 10f;
            }
            else
            {
                turn = Mathf.Clamp(walkTurn + Mathf.Sin(t * 2f) * 0.4f, -1f, 1f);   // 두리번거리며 걷기
            }
            forward = 0.6f;
        }
        else // level 3
        {
            if (visible)
            {
                float dist = (enemy.rb.position - unit.rb.position).magnitude;
                turn = TurnToward(enemy.rb.position, 0f);
                strafe = Mathf.Sin(t * 1.6f);
                forward = dist > 8f ? 1f : (dist < 4f ? -1f : 0f);
                fire = Mathf.Abs(AngleTo(enemy.rb.position)) < 6f;
            }
            else if (hasTarget)
            {
                turn = TurnToward(lastSeen, 0f);     // 놓쳤다 → 마지막 위치로 달려감
                forward = 1f;
            }
            else
            {
                turn = Mathf.Clamp(TurnToward(wanderTarget, 0f) + Mathf.Sin(t * 2f) * 0.5f, -1f, 1f);  // 수색
                forward = 0.8f;
            }
        }

        unit.Tick(strafe, forward, turn, fire);
    }

    // 목표 방향까지의 부호 있는 각도(오른쪽 +)
    float AngleTo(Vector3 worldPos)
    {
        Vector3 to = worldPos - unit.rb.position;
        to.y = 0f;
        return Vector3.SignedAngle(unit.rb.rotation * Vector3.forward, to, Vector3.up);
    }

    float TurnToward(Vector3 worldPos, float offsetDeg)
    {
        float a = AngleTo(worldPos) - offsetDeg;
        return Mathf.Clamp(a / 30f, -1f, 1f);
    }
}
