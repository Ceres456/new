using System;
using UnityEngine;

// 에이전트와 봇이 공유하는 "몸체": 이동/회전/사격/체력.
// 조작 입력은 Tick()으로만 들어온다 (ShooterAgent, ShooterBot이 FixedUpdate에서 호출).
[RequireComponent(typeof(Rigidbody))]
public class ShooterUnit : MonoBehaviour
{
    [Header("Stats")]
    public int maxHealth = 3;
    public float moveSpeed = 5f;
    public float turnSpeed = 180f;      // deg/s
    public float fireCooldown = 0.5f;
    public float bulletSpeed = 15f;
    public float bulletLife = 2f;
    public Color bulletColor = Color.yellow;
    [Range(30f, 360f)] public float fov = 120f;   // 정면 시야각 (도). 밖은 엄폐물 없이도 안 보임
    [Tooltip("높이 지형/고정 맵에서, 중심 높이가 이 값 이상(= 단 위)이면 눈높이를 올려 엄폐물 너머를 더 잘 본다. 평지에서는 영향 없음")]
    public float highGroundY = 2.0f;
    public float highGroundEyeBonus = 0.8f;

    [Header("Visual")]
    public Transform hpBar;

    [NonSerialized] public Rigidbody rb;
    [NonSerialized] public int health;
    [NonSerialized] public float cooldown;
    // 이벤트 카운터: 쌓아 두고 관측 전송 직후 0으로 초기화 (ShooterAgent가 처리)
    [NonSerialized] public int hitsDealt;
    [NonSerialized] public int hitsTaken;
    [NonSerialized] public bool bumped;
    [NonSerialized] public ShooterUnit opponent;     // 높이 지형일 때 세로 조준 보정에 씀 (ShooterAgent가 지정)

    Material bulletMat;

    public bool Alive => health > 0;

    // 시야 선분과 총알이 나가는 높이. 평지에서는 몸 중심 그대로(기존과 동일).
    // 높은 곳에서는 눈높이가 올라가므로 상대가 낮은 곳에 있을 때 가까운 엄폐물 위로 더 잘 보이고 쏠 수 있다.
    // 반대로 낮은 곳에서 높은 곳으로는 이 이점이 없다 (방향에 따라 달라지는 고지대 이점).
    // 상대를 겨누고 볼 때의 목표점: 지형/고정 맵에서는 몸 중심이 아니라 상체(머리 쪽). 평지에서는 몸 중심 그대로.
    // 엄폐물 높이(2)와 캡슐 윗면(2)이 같아서 중심만 조준하면 높은 곳에서도 엄폐물 뒤의 상대를 거의 못 맞힌다.
    public float aimUpperBody = 0.6f;
    public Vector3 AimPoint
    {
        get
        {
            Vector3 p = rb.position;
            if (ShooterTerrain.Active || ShooterMap.Active) p.y += aimUpperBody;
            return p;
        }
    }

    public Vector3 EyePos
    {
        get
        {
            Vector3 p = rb.position;
            if ((ShooterTerrain.Active || ShooterMap.Active) && p.y >= highGroundY) p.y += highGroundEyeBonus;
            return p;
        }
    }
    public float Yaw => rb.rotation.eulerAngles.y;

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.constraints = RigidbodyConstraints.FreezeRotation;
        var col = GetComponent<Collider>();
        if (col != null)
        {
            // 벽에 비벼도 안 끼도록 마찰 0
            col.material = new PhysicMaterial("NoFriction")
            {
                dynamicFriction = 0f, staticFriction = 0f, frictionCombine = PhysicMaterialCombine.Minimum
            };
        }
        health = maxHealth;
    }

    public void ResetUnit(Vector3 pos, float yaw)
    {
        health = maxHealth;
        cooldown = 0f;
        hitsDealt = 0; hitsTaken = 0; bumped = false;
        rb.velocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        rb.position = pos;
        rb.rotation = Quaternion.Euler(0f, yaw, 0f);
        transform.SetPositionAndRotation(pos, Quaternion.Euler(0f, yaw, 0f));
    }

    // strafe: 오른쪽(+) / forward: 앞(+) / turn: 오른쪽 회전(+) — 모두 몸 기준, -1~1
    public void Tick(float strafe, float forward, float turn, bool fire)
    {
        if (cooldown > 0f) cooldown = Mathf.Max(0f, cooldown - Time.fixedDeltaTime);
        if (!Alive)
        {
            rb.velocity = new Vector3(0f, rb.velocity.y, 0f);
            return;
        }

        Vector3 move = Vector3.ClampMagnitude(new Vector3(strafe, 0f, forward), 1f);
        Vector3 world = rb.rotation * move * moveSpeed;
        rb.velocity = new Vector3(world.x, rb.velocity.y, world.z);

        float yaw = rb.rotation.eulerAngles.y + Mathf.Clamp(turn, -1f, 1f) * turnSpeed * Time.fixedDeltaTime;
        rb.MoveRotation(Quaternion.Euler(0f, yaw, 0f));

        if (fire && cooldown <= 0f) Fire();
    }

    // 사람 입력용: 화면(카메라) 기준 방향키 입력 → Tick이 받는 몸 기준 (strafe, forward)로 변환.
    // 화면 위쪽 = camX 0, camZ +1. 유닛이 어디를 보든 입력 방향으로 이동한다.
    public void CameraInputToLocal(float camX, float camZ, out float strafe, out float forward)
    {
        Vector3 camFwd = Vector3.forward, camRight = Vector3.right;
        var cam = Camera.main;
        if (cam != null)
        {
            camFwd = Vector3.ProjectOnPlane(cam.transform.forward, Vector3.up);
            if (camFwd.sqrMagnitude < 1e-4f) camFwd = Vector3.ProjectOnPlane(cam.transform.up, Vector3.up); // 정수직 카메라
            camFwd.Normalize();
            camRight = Vector3.Cross(Vector3.up, camFwd);
        }
        Vector3 world = camRight * camX + camFwd * camZ;
        Vector3 local = Quaternion.Inverse(rb.rotation) * world;
        strafe = local.x;
        forward = local.z;
    }

    // 사람 조작 한 곳에 모음: WASD 화면 기준 이동 / 마우스 포인터 쪽을 바라봄 / 좌클릭 발사.
    // 회전 속도는 AI와 같은 turnSpeed 제한을 받는다 (공정하게).
    public void HumanTick()
    {
        float camX = (Input.GetKey(KeyCode.D) ? 1f : 0f) - (Input.GetKey(KeyCode.A) ? 1f : 0f);
        float camZ = (Input.GetKey(KeyCode.W) ? 1f : 0f) - (Input.GetKey(KeyCode.S) ? 1f : 0f);
        CameraInputToLocal(camX, camZ, out float strafe, out float forward);

        float turn = 0f;
        var cam = Camera.main;
        if (cam != null)
        {
            // 마우스 위치를 유닛 높이의 평면에 투영해서 그 지점을 바라본다
            Ray ray = cam.ScreenPointToRay(Input.mousePosition);
            var plane = new Plane(Vector3.up, new Vector3(0f, rb.position.y, 0f));
            if (plane.Raycast(ray, out float dist))
            {
                Vector3 to = ray.GetPoint(dist) - rb.position;
                to.y = 0f;
                if (to.sqrMagnitude > 0.04f)
                {
                    float angle = Vector3.SignedAngle(rb.rotation * Vector3.forward, to, Vector3.up);
                    turn = Mathf.Clamp(angle / (turnSpeed * Time.fixedDeltaTime), -1f, 1f);   // 목표에 딱 맞게
                }
            }
        }
        Tick(strafe, forward, turn, Input.GetMouseButton(0));
    }

    void Fire()
    {
        cooldown = fireCooldown;
        Vector3 dir = rb.rotation * Vector3.forward;
        // 높이 지형/고정 맵에서만: 상대가 정면 시야각 안에 있으면 세로 방향은 자동으로 상대 높이에 맞춘다
        // (좌우 조준은 그대로 에이전트 몫). 엄폐물에 가려져 있어도 맞춘다 — 세로 각도는 관측 정보가 아니라
        // 가시성에 묶을 이유가 없고, 묶으면 가린 상대를 향해 쏜 총알이 머리 위로 지나간다.
        // 가려진 상대에게는 총알이 엄폐물에 막히는 것이 물리적으로 맞다.
        // 지형과 맵이 꺼져 있으면 이 블록은 실행되지 않아서 기존과 똑같이 수평으로 난다.
        if ((ShooterTerrain.Active || ShooterMap.Active) && opponent != null && opponent.Alive)
        {
            Vector3 to = opponent.AimPoint - EyePos;
            Vector3 toFlat = new Vector3(to.x, 0f, to.z);
            float flat = toFlat.magnitude;
            if (flat > 0.5f && Vector3.Angle(dir, toFlat) <= fov * 0.5f)
                dir = (dir + Vector3.up * Mathf.Clamp(to.y / flat, -2f, 2f)).normalized;
        }
        var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        go.name = "Bullet";
        go.transform.position = EyePos + dir * 0.9f;
        go.transform.localScale = Vector3.one * 0.3f;

        if (bulletMat == null)
            bulletMat = new Material(go.GetComponent<Renderer>().sharedMaterial) { color = bulletColor };
        go.GetComponent<Renderer>().sharedMaterial = bulletMat;

        go.GetComponent<SphereCollider>().isTrigger = true;
        var brb = go.AddComponent<Rigidbody>();
        brb.useGravity = false;
        go.AddComponent<Bullet>().Init(this, dir * bulletSpeed, bulletLife);
    }

    public void TakeHit()
    {
        if (!Alive) return;
        health--;
        hitsTaken++;
    }

    // 벽/엄폐물에 닿았는지 (바닥 접촉은 제외)
    void OnCollisionEnter(Collision c) => CheckBump(c);
    void OnCollisionStay(Collision c) => CheckBump(c);
    void CheckBump(Collision c)
    {
        if (c.contactCount == 0) return;
        if (c.collider.GetComponentInParent<ShooterUnit>() != null) return;
        if (Mathf.Abs(c.GetContact(0).normal.y) < 0.5f) bumped = true;
    }

    // 정면 시야각 안(fov)이고 벽/엄폐물에 안 가려지면 보인다
    public bool CanSee(ShooterUnit other)
    {
        if (other == null) return false;
        return CanSeePoint(other.AimPoint, other);
    }

    // target이 null이면 (총알 등) 가운데 유닛이 끼어 있어도 가림으로 치지 않는다
    public bool CanSeePoint(Vector3 p, ShooterUnit target = null)
    {
        Vector3 to = p - rb.position;
        to.y = 0f;
        if (to.sqrMagnitude > 1e-4f &&
            Vector3.Angle(rb.rotation * Vector3.forward, to) > fov * 0.5f)
            return false;
        if (!Physics.Linecast(EyePos, p, out RaycastHit hit, ~0, QueryTriggerInteraction.Ignore))
            return true;
        var u = hit.collider.GetComponentInParent<ShooterUnit>();
        return target != null ? u == target : u != null;
    }

    void LateUpdate()
    {
        if (hpBar == null) return;
        float f = Mathf.Clamp01((float)health / maxHealth);
        hpBar.rotation = Quaternion.identity;                       // 유닛이 돌아도 체력바는 고정
        hpBar.position = transform.position + Vector3.up * 1.6f;
        hpBar.localScale = new Vector3(Mathf.Max(f, 0.001f) * 1.2f, 0.12f, 0.15f);
    }
}
