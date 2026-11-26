using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

// Python(TCP 서버)과 lockstep으로 통신하는 슈터 에이전트.
// Unity는 원본 값만 보내고, 상대좌표 변환/정규화/보상/종료 판단은 모두 Python에서 한다.
// 연결이 없으면 키보드 모드: WASD 화면(카메라) 기준 이동, 마우스 방향을 바라봄, 좌클릭 발사.
[RequireComponent(typeof(ShooterUnit))]
public class ShooterAgent : MonoBehaviour
{
    [Header("Socket")]
    public bool useSocket = true;
    public string host = "127.0.0.1";
    public int port = 5555;
    public int decisionPeriod = 5;
    public float timeScale = 10f;

    [Header("Environment")]
    public ShooterUnit enemyUnit;
    public ShooterBot bot;
    public Transform coverRoot;
    public float spawnRange = 8f;
    public float minSpawnDistance = 7f;
    public int botLevelManual = 1;      // 키보드 모드에서의 봇 난이도
    [Tooltip("true면 판마다 엄폐물 위치/방향을 무작위로 바꿈 (reset 명령의 randomMap으로도 바뀜)")]
    public bool randomizeCover = false;
    public float coverRange = 7f;       // 엄폐물 배치 범위 (±값)
    public float coverMinGap = 4f;      // 엄폐물 중심 사이 최소 거리
    [Tooltip("키보드 모드(연결 없음)에서 높이 지형(단+경사로)을 켤지. 소켓 학습 중에는 reset 명령의 terrain이 정한다")]
    public bool terrainManual = false;
    [Tooltip("키보드 모드(연결 없음)에서 켤 고정 맵 번호 (0 = 끔, 1 = 롱 라인, 2 = 미드). 소켓 학습 중에는 reset 명령의 map이 정한다")]
    public int mapManual = 0;
    [Tooltip("키보드 모드에서 내 진영 (0 = A, 1 = B). 맵 1: A 고지대 / B 저지대, 맵 2: A 중앙 고지 선점 / B 엄폐물 우회")]
    public int sideManual = 0;
    [Tooltip("고정 맵 스폰 위치/방향의 무작위 흔들림 (위치 ±m, 방향 ±도). 평가 판들이 똑같아지지 않게 하는 최소한의 값")]
    public float spawnJitter = 0.4f;
    public float spawnYawJitter = 15f;

    const int MaxBullets = 4;
    const int RayCount = 8;
    const float RayLength = 15f;

    // ---------- 메시지 클래스 ----------
    [Serializable]
    public class Observation
    {
        public float px, pz, vx, vz, yaw, hp, cd;        // 나 (yaw: 도, 0=+z, 오른쪽 +)
        public float py, ey;                             // 내/상대 중심 높이 (평지에서는 약 1, 단 위는 약 2.5)
        public float ex, ez, evx, evz, eyaw, ehp;        // 상대
        public bool seen;                                // 상대가 시야에 있는지
        public float[] bullets = new float[MaxBullets * 4]; // 적 총알 (x,z,vx,vz) x4, 없으면 0
        public int bulletCount;
        public float[] rays = new float[RayCount];       // 몸 기준 0°,45°,... 거리
        public int hitsDealt, hitsTaken;                 // 결정 사이에 맞힌/맞은 횟수
        public bool bumped;                              // 결정 사이에 벽/엄폐물에 닿았는지
        // ---- 모델 대 모델(duel)일 때만 채우는 상대(빨강) 시점 값. 위치/속도/방향/체력은 위의 e* 값을 그대로 씀
        public bool duel;                                // 지금 빨강을 Python이 조종 중인지
        public float ecd;                                // 상대의 발사 쿨다운
        public bool seen2;                               // 상대(빨강)가 나(파랑)를 보는지
        public float[] bullets2 = new float[MaxBullets * 4]; // 빨강이 보는 파랑의 총알
        public int bulletCount2;
        public float[] rays2 = new float[RayCount];      // 빨강 몸 기준 거리 센서
        public int hitsDealt2, hitsTaken2;
        public bool bumped2;
    }

    [Serializable]
    public class Command
    {
        public string cmd = "";
        public float mx, mz, turn, fire;   // step: 오른쪽, 앞, 회전, 발사(>0이면 발사)
        public float speed = 0f;           // reset: Time.timeScale (0이면 무시)
        public int obstacles = -1;         // reset: -1 유지, 0 엄폐물 끄기, 1 켜기
        public int botLevel = -1;          // reset: -1 유지, 0~3
        public int randomMap = -1;         // reset: -1 유지, 0 고정 맵, 1 엄폐물 배치를 판마다 무작위로
        public int terrain = -1;           // reset: -1 유지, 0 평지, 1 높이 지형(단+경사로, 엄폐물은 지형을 피해 무작위 배치)
        public int map = -1;               // reset: -1 유지, 0 고정 맵 끔, 1~ 고정 맵 번호 (켜면 엄폐물/무작위 지형은 꺼짐)
        public int side = -1;              // reset: -1 유지, 0 에이전트가 A 진영, 1 B 진영 (고정 맵에서만 의미 있음)
        public int duel = -1;              // reset: -1 유지, 0 빨강 = 규칙 봇, 1 빨강도 Python이 조종 (모델 대 모델)
        public float mx2, mz2, turn2, fire2;   // step (duel일 때): 빨강의 행동
    }

    ShooterUnit me;
    TcpClient client;
    StreamReader reader;
    StreamWriter writer;
    bool connected;
    int physicsStep;
    float[] action = new float[4];
    float[] action2 = new float[4];     // 모델 대 모델일 때 빨강의 행동
    bool duelMode;
    readonly Observation obs = new Observation();
    float deadTimer;

    Vector3[] coverPos;
    Quaternion[] coverRot;
    readonly RaycastHit[] rayHits = new RaycastHit[16];
    ShooterTerrain terrain;
    ShooterMap map;
    int agentSide;

    void Awake()
    {
        me = GetComponent<ShooterUnit>();
        me.opponent = enemyUnit;
        if (enemyUnit != null) enemyUnit.opponent = me;

        // 높이 지형은 씬에 미리 두지 않고 런타임에 만든다 (처음엔 꺼짐 = 평지)
        var tg = new GameObject("HeightTerrain");
        terrain = tg.AddComponent<ShooterTerrain>();
        terrain.Build();
        var mg = new GameObject("FixedMaps");
        map = mg.AddComponent<ShooterMap>();
        map.Build();

        if (coverRoot != null)
        {
            // 고정 맵으로 되돌릴 때 쓸 원래 배치 저장
            int n = coverRoot.childCount;
            coverPos = new Vector3[n];
            coverRot = new Quaternion[n];
            for (int i = 0; i < n; i++)
            {
                coverPos[i] = coverRoot.GetChild(i).position;
                coverRot[i] = coverRoot.GetChild(i).rotation;
            }
        }
    }

    void Start()
    {
        if (useSocket) Connect();
        if (!connected && bot != null && !bot.human) bot.level = botLevelManual;
        if (!connected && terrainManual) terrain.SetActive(true);
        if (!connected && mapManual > 0) { agentSide = sideManual; ApplyMap(mapManual); }
        ResetEpisode();
    }

    void Connect()
    {
        try
        {
            client = new TcpClient { NoDelay = true, ReceiveTimeout = 30000 };
            client.Connect(host, port);
            var stream = client.GetStream();
            var enc = new UTF8Encoding(false);
            reader = new StreamReader(stream, enc);
            writer = new StreamWriter(stream, enc) { NewLine = "\n", AutoFlush = true };
            connected = true;
            Application.runInBackground = true;
            Time.timeScale = timeScale;
            Debug.Log($"[ShooterAgent] Python 서버 연결됨 {host}:{port}");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[ShooterAgent] 연결 실패 → 키보드 모드: {e.Message}");
            Disconnect();
        }
    }

    void Disconnect()
    {
        connected = false;
        try { writer?.Dispose(); } catch { }
        try { reader?.Dispose(); } catch { }
        try { client?.Close(); } catch { }
        writer = null; reader = null; client = null;
        Time.timeScale = 1f;
        SetDuel(false);                  // 연결이 끊기면 빨강은 다시 규칙 봇
        if (bot != null && !bot.human && bot.level == 0) bot.level = botLevelManual;
    }

    void OnDestroy() => Disconnect();

    void FixedUpdate()
    {
        if (!connected)
        {
            ManualControl();
            return;
        }

        if (physicsStep % decisionPeriod == 0)
        {
            try
            {
                SendObservation();
                while (true)
                {
                    Command c = ReadCommand();
                    if (c.cmd == "reset")
                    {
                        if (c.speed > 0f) Time.timeScale = c.speed;
                        if (c.obstacles >= 0 && coverRoot != null) coverRoot.gameObject.SetActive(c.obstacles == 1);
                        if (c.botLevel >= 0 && bot != null) bot.level = Mathf.Clamp(c.botLevel, 0, 3);
                        if (c.randomMap >= 0) randomizeCover = c.randomMap == 1;
                        if (c.terrain >= 0) terrain.SetActive(c.terrain == 1);
                        if (c.side >= 0) agentSide = Mathf.Clamp(c.side, 0, 1);
                        if (c.map >= 0) ApplyMap(c.map);       // 마지막에 적용: 맵이 켜지면 엄폐물/무작위 지형을 끈다
                        if (c.duel >= 0) SetDuel(c.duel == 1);
                        ResetEpisode();
                        SendObservation();
                        continue;
                    }
                    if (c.cmd == "step")
                    {
                        action[0] = Mathf.Clamp(c.mx, -1f, 1f);
                        action[1] = Mathf.Clamp(c.mz, -1f, 1f);
                        action[2] = Mathf.Clamp(c.turn, -1f, 1f);
                        action[3] = c.fire;
                        action2[0] = Mathf.Clamp(c.mx2, -1f, 1f);
                        action2[1] = Mathf.Clamp(c.mz2, -1f, 1f);
                        action2[2] = Mathf.Clamp(c.turn2, -1f, 1f);
                        action2[3] = c.fire2;
                        break;
                    }
                    if (c.cmd == "quit")
                    {
                        Debug.Log("[ShooterAgent] quit 수신 → 연결 종료");
                        Disconnect();
                        return;
                    }
                    Debug.LogWarning($"[ShooterAgent] 알 수 없는 명령: {c.cmd}");
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[ShooterAgent] 통신 오류 → 키보드 모드: {e.Message}");
                Disconnect();
                return;
            }
        }

        me.Tick(action[0], action[1], action[2], action[3] > 0f);
        if (duelMode) enemyUnit.Tick(action2[0], action2[1], action2[2], action2[3] > 0f);
        physicsStep++;
    }

    // 빨강의 조종권 전환. 켜면 ShooterBot은 아무것도 하지 않는다
    void SetDuel(bool on)
    {
        duelMode = on && enemyUnit != null;
        if (bot != null) bot.external = duelMode;
        Array.Clear(action2, 0, action2.Length);
    }

    // ---------- 관측 ----------
    void SendObservation()
    {
        Vector3 p = me.rb.position, v = me.rb.velocity;
        obs.px = p.x; obs.pz = p.z; obs.vx = v.x; obs.vz = v.z;
        obs.yaw = me.Yaw; obs.hp = me.health; obs.cd = me.cooldown;
        obs.py = p.y;

        if (enemyUnit != null)
        {
            Vector3 ep = enemyUnit.rb.position, ev = enemyUnit.rb.velocity;
            obs.ex = ep.x; obs.ez = ep.z; obs.evx = ev.x; obs.evz = ev.z;
            obs.ey = ep.y;
            obs.eyaw = enemyUnit.Yaw; obs.ehp = enemyUnit.health;
            obs.seen = me.CanSee(enemyUnit);
        }

        obs.bulletCount = FillBullets(me, obs.bullets);
        FillRays(me, obs.rays);
        obs.hitsDealt = me.hitsDealt; obs.hitsTaken = me.hitsTaken; obs.bumped = me.bumped;

        // 모델 대 모델: 같은 규칙으로 빨강 시점의 값도 채운다
        obs.duel = duelMode;
        if (duelMode)
        {
            obs.ecd = enemyUnit.cooldown;
            obs.seen2 = enemyUnit.CanSee(me);
            obs.bulletCount2 = FillBullets(enemyUnit, obs.bullets2);
            FillRays(enemyUnit, obs.rays2);
            obs.hitsDealt2 = enemyUnit.hitsDealt; obs.hitsTaken2 = enemyUnit.hitsTaken; obs.bumped2 = enemyUnit.bumped;
        }
        writer.WriteLine(JsonUtility.ToJson(obs));

        // 보낸 직후 이벤트 초기화
        me.hitsDealt = 0; me.hitsTaken = 0; me.bumped = false;
        if (enemyUnit != null) { enemyUnit.hitsDealt = 0; enemyUnit.hitsTaken = 0; enemyUnit.bumped = false; }
    }

    // viewer에게 보이는 상대 총알을 가까운 순으로 MaxBullets개 채우고 개수를 돌려준다
    int FillBullets(ShooterUnit viewer, float[] dst)
    {
        Vector3 p = viewer.rb.position;
        var list = new List<Bullet>();
        foreach (var b in Bullet.All)
            if (b != null && b.owner != viewer && viewer.CanSeePoint(b.Position)) list.Add(b);   // 시야 밖 총알은 모름
        list.Sort((a, b) => (a.Position - p).sqrMagnitude.CompareTo((b.Position - p).sqrMagnitude));
        Array.Clear(dst, 0, dst.Length);
        int count = Mathf.Min(list.Count, MaxBullets);
        for (int i = 0; i < count; i++)
        {
            Vector3 bp = list[i].Position, bv = list[i].Velocity;
            dst[i * 4 + 0] = bp.x; dst[i * 4 + 1] = bp.z;
            dst[i * 4 + 2] = bv.x; dst[i * 4 + 3] = bv.z;
        }
        return count;
    }

    // 거리 센서: 벽/엄폐물만 잰다. 유닛(상대 몸)은 무시해서 시야 밖의 상대를 센서로 눈치채지 못하게 한다.
    void FillRays(ShooterUnit viewer, float[] dst)
    {
        Vector3 p = viewer.rb.position;
        for (int i = 0; i < RayCount; i++)
        {
            Vector3 dir = Quaternion.Euler(0f, viewer.Yaw + i * 360f / RayCount, 0f) * Vector3.forward;
            int n = Physics.RaycastNonAlloc(p, dir, rayHits, RayLength, ~0, QueryTriggerInteraction.Ignore);
            float d = RayLength;
            for (int k = 0; k < n; k++)
            {
                if (rayHits[k].collider.GetComponentInParent<ShooterUnit>() != null) continue;
                if (rayHits[k].distance < d) d = rayHits[k].distance;
            }
            dst[i] = d;
        }
    }

    Command ReadCommand()
    {
        string line = reader.ReadLine();
        if (line == null) throw new IOException("Python 연결이 끊어짐");
        var c = new Command();
        JsonUtility.FromJsonOverwrite(line, c);
        return c;
    }

    // ---------- 리셋 ----------
    void ResetEpisode()
    {
        physicsStep = 0;
        deadTimer = 0f;
        Array.Clear(action, 0, action.Length);
        Bullet.DestroyAll();
        if (ShooterMap.Active)
        {
            // 고정 맵: 진영별 고정 스폰 (에이전트 = agentSide, 상대 = 반대 진영)
            map.GetSpawn(agentSide, spawnJitter, spawnYawJitter, out Vector3 pa, out float ya);
            map.GetSpawn(1 - agentSide, spawnJitter, spawnYawJitter, out Vector3 pb, out float yb);
            me.ResetUnit(pa, ya);
            if (enemyUnit != null) enemyUnit.ResetUnit(pb, yb);
            if (bot != null) bot.OnReset();
            Physics.SyncTransforms();
            return;
        }
        if (ShooterTerrain.Active) terrain.Arrange();   // 높이 지형 위치/방향 (엄폐물보다 먼저)
        ArrangeCover();                 // 엄폐물 배치 (유닛 스폰보다 먼저)

        Vector3 a = RandomFreePoint();
        Vector3 b = a;
        for (int i = 0; i < 50; i++)
        {
            b = RandomFreePoint();
            if (Vector3.Distance(a, b) >= minSpawnDistance) break;
        }
        me.ResetUnit(a, UnityEngine.Random.Range(0f, 360f));
        if (enemyUnit != null) enemyUnit.ResetUnit(b, UnityEngine.Random.Range(0f, 360f));
        if (bot != null) bot.OnReset();
        Physics.SyncTransforms();
    }

    // 고정 맵 켜기/끄기. 켜면 엄폐물(coverRoot)과 무작위 높이 지형은 끈다.
    void ApplyMap(int id)
    {
        map.SetMap(id);
        if (ShooterMap.Active)
        {
            terrain.SetActive(false);
            if (coverRoot != null) coverRoot.gameObject.SetActive(false);
        }
    }

    // randomizeCover면 엄폐물을 무작위 위치/방향(0° 또는 90°)으로, 아니면 원래 배치로 되돌린다
    void ArrangeCover()
    {
        if (coverRoot == null || coverPos == null) return;
        int n = Mathf.Min(coverRoot.childCount, coverPos.Length);
        // 높이 지형이 켜져 있으면 고정 맵의 엄폐물이 지형과 겹치므로, 항상 지형을 피해 무작위로 배치한다
        if (!randomizeCover && !ShooterTerrain.Active)
        {
            for (int i = 0; i < n; i++)
                coverRoot.GetChild(i).SetPositionAndRotation(coverPos[i], coverRot[i]);
        }
        else
        {
            var placed = new List<Vector3>();
            for (int i = 0; i < n; i++)
            {
                Transform c = coverRoot.GetChild(i);
                Vector3 pos = c.position;
                for (int t = 0; t < 50; t++)
                {
                    pos = new Vector3(UnityEngine.Random.Range(-coverRange, coverRange), coverPos[i].y,
                                      UnityEngine.Random.Range(-coverRange, coverRange));
                    bool ok = !terrain.Footprint(pos, 2f);      // 지형 발자국(+여유 2) 밖에만 둔다
                    foreach (var q in placed)
                        if ((q - pos).sqrMagnitude < coverMinGap * coverMinGap) { ok = false; break; }
                    if (ok) break;
                }
                placed.Add(pos);
                c.SetPositionAndRotation(pos, Quaternion.Euler(0f, UnityEngine.Random.value < 0.5f ? 0f : 90f, 0f));
            }
        }
        Physics.SyncTransforms();
    }

    Vector3 RandomFreePoint()
    {
        Vector3 p = Vector3.up;
        for (int i = 0; i < 50; i++)
        {
            float x = UnityEngine.Random.Range(-spawnRange, spawnRange);
            float z = UnityEngine.Random.Range(-spawnRange, spawnRange);
            float g = terrain.GroundHeight(x, z);                 // 지형이 꺼져 있으면 0 → 기존과 같은 y=1
            p = new Vector3(x, 1f + g + (g > 0f ? 0.15f : 0f), z);
            if (!OverlapsCover(p)) break;
        }
        return p;
    }

    bool OverlapsCover(Vector3 p)
    {
        if (coverRoot == null || !coverRoot.gameObject.activeInHierarchy) return false;
        foreach (var col in Physics.OverlapSphere(p, 1.3f))
            if (col.transform.IsChildOf(coverRoot)) return true;
        return false;
    }

    // ---------- 키보드 모드 ----------
    void ManualControl()
    {
        // 빨강이 사람 조작(Human)이면 같은 키를 쓰므로 파랑은 가만히 둔다
        if (bot != null && bot.human) me.Tick(0f, 0f, 0f, false);
        else me.HumanTick();     // WASD 이동 / 마우스 방향 / 좌클릭 발사

        // 한쪽이 쓰러지면 1초 뒤 재시작
        bool someoneDead = !me.Alive || (enemyUnit != null && !enemyUnit.Alive);
        deadTimer = someoneDead ? deadTimer + Time.fixedDeltaTime : 0f;
        if (deadTimer > 1f) ResetEpisode();
    }
}
