using System;
using System.IO;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

// Python(TCP 서버)과 lockstep으로 통신하는 공 에이전트.
// Unity는 "원본 값"만 보내고, 정규화/보상/종료 판단은 모두 Python에서 한다.
[RequireComponent(typeof(Rigidbody))]
public class BallAgent : MonoBehaviour
{
    [Header("Socket")]
    public bool useSocket = true;
    public string host = "127.0.0.1";
    public int port = 5555;
    [Tooltip("몇 물리 스텝마다 관측을 보내고 행동을 받을지")]
    public int decisionPeriod = 5;
    [Tooltip("연결되면 적용할 Time.timeScale (학습 시 10 정도)")]
    public float timeScale = 10f;

    [Header("Environment")]
    public Transform target;
    public Transform obstaclesRoot;
    public float forceScale = 10f;
    [Tooltip("공/목표가 생성될 범위 (±값, 바닥 Plane 10x10이면 4)")]
    public float spawnRange = 4f;
    public float minSpawnDistance = 2f;

    // ---------- 메시지 클래스 (JsonUtility: [Serializable] + public 필드만) ----------
    [Serializable]
    public class Observation
    {
        public float px, py, pz;     // 공 위치 (py는 낙하 판단용)
        public float vx, vz;         // 공 속도
        public float tx, tz;         // 목표 위치
        public bool collided;        // 결정 사이에 장애물과 충돌했는지
        public bool reached;         // 결정 사이에 목표에 닿았는지
    }

    [Serializable]
    public class Command
    {
        public string cmd = "";
        public float fx, fz;         // step: 힘 (-1~1)
        public float speed = 0f;     // reset: Time.timeScale (0이면 무시)
        public int obstacles = -1;   // reset: -1 유지, 0 끄기, 1 켜기
    }

    // ---------- 상태 ----------
    Rigidbody rb;
    TcpClient client;
    StreamReader reader;
    StreamWriter writer;
    bool connected;

    int physicsStep;
    Vector2 action;                  // 다음 결정까지 매 물리 스텝 적용
    bool collidedFlag, reachedFlag;  // 이벤트 플래그: 쌓아 두고 관측 전송 직후 초기화

    void Awake()
    {
        rb = GetComponent<Rigidbody>();
    }

    void Start()
    {
        ResetEpisode();
        if (useSocket) Connect();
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
            Debug.Log($"[BallAgent] Python 서버 연결됨 {host}:{port}");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[BallAgent] 연결 실패 → 키보드 모드: {e.Message}");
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
                // Python 명령이 올 때까지 대기 (시뮬레이션 정지 → 스텝 어긋남 없음)
                while (true)
                {
                    Command c = ReadCommand();
                    if (c.cmd == "reset")
                    {
                        if (c.speed > 0f) Time.timeScale = c.speed;
                        if (c.obstacles >= 0 && obstaclesRoot != null)
                            obstaclesRoot.gameObject.SetActive(c.obstacles == 1);
                        ResetEpisode();
                        SendObservation();
                        continue;            // reset이 연속으로 와도 처리
                    }
                    if (c.cmd == "step")
                    {
                        action = new Vector2(Mathf.Clamp(c.fx, -1f, 1f), Mathf.Clamp(c.fz, -1f, 1f));
                        break;
                    }
                    if (c.cmd == "quit")
                    {
                        Debug.Log("[BallAgent] quit 수신 → 연결 종료");
                        Disconnect();
                        return;
                    }
                    Debug.LogWarning($"[BallAgent] 알 수 없는 명령: {c.cmd}");
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[BallAgent] 통신 오류 → 키보드 모드: {e.Message}");
                Disconnect();
                return;
            }
        }

        ApplyAction(action);
        physicsStep++;
    }

    void SendObservation()
    {
        Vector3 p = rb.position;
        Vector3 v = rb.velocity;
        Vector3 t = target != null ? target.position : Vector3.zero;
        var obs = new Observation
        {
            px = p.x, py = p.y, pz = p.z,
            vx = v.x, vz = v.z,
            tx = t.x, tz = t.z,
            collided = collidedFlag,
            reached = reachedFlag,
        };
        writer.WriteLine(JsonUtility.ToJson(obs));
        collidedFlag = false;   // 보낸 직후 초기화
        reachedFlag = false;
    }

    Command ReadCommand()
    {
        string line = reader.ReadLine();
        if (line == null) throw new IOException("Python 연결이 끊어짐");
        var c = new Command();                  // 필드 기본값 보장
        JsonUtility.FromJsonOverwrite(line, c); // 없는 필드는 기본값 유지
        return c;
    }

    void ApplyAction(Vector2 a)
    {
        rb.AddForce(new Vector3(a.x, 0f, a.y) * forceScale, ForceMode.Force);
    }

    void ResetEpisode()
    {
        physicsStep = 0;
        action = Vector2.zero;
        collidedFlag = false;
        reachedFlag = false;

        Vector3 ballPos = RandomFreePoint(0.5f);
        rb.velocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        rb.position = ballPos;
        transform.position = ballPos;

        if (target != null)
        {
            Vector3 tp = ballPos;
            for (int i = 0; i < 50; i++)
            {
                tp = RandomFreePoint(target.position.y);
                if (Vector2.Distance(new Vector2(tp.x, tp.z), new Vector2(ballPos.x, ballPos.z)) >= minSpawnDistance) break;
            }
            target.position = tp;
        }
        Physics.SyncTransforms();
    }

    // 장애물과 겹치지 않는 임의 위치
    Vector3 RandomFreePoint(float y)
    {
        Vector3 p = Vector3.zero;
        for (int i = 0; i < 50; i++)
        {
            p = new Vector3(UnityEngine.Random.Range(-spawnRange, spawnRange), y,
                            UnityEngine.Random.Range(-spawnRange, spawnRange));
            if (!OverlapsObstacle(p)) break;
        }
        return p;
    }

    bool OverlapsObstacle(Vector3 p)
    {
        if (obstaclesRoot == null || !obstaclesRoot.gameObject.activeInHierarchy) return false;
        foreach (var col in Physics.OverlapSphere(new Vector3(p.x, 0.5f, p.z), 0.8f))
            if (col.transform.IsChildOf(obstaclesRoot)) return true;
        return false;
    }

    // ---------- 이벤트 플래그 ----------
    void OnCollisionEnter(Collision c) => CheckCollision(c);
    void OnCollisionStay(Collision c) => CheckCollision(c);

    void CheckCollision(Collision c)
    {
        if (obstaclesRoot != null && c.transform.IsChildOf(obstaclesRoot)) collidedFlag = true;
    }

    void OnTriggerEnter(Collider other) => CheckTrigger(other);
    void OnTriggerStay(Collider other) => CheckTrigger(other);

    void CheckTrigger(Collider other)
    {
        if (target != null && other.transform == target) reachedFlag = true;
    }

    // ---------- 키보드 모드 (연결 실패/오류 시) ----------
    void ManualControl()
    {
        var a = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
        ApplyAction(Vector2.ClampMagnitude(a, 1f));
        if (rb.position.y < -2f || reachedFlag) ResetEpisode();
    }
}
