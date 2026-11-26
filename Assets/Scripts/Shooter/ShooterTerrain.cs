using UnityEngine;

// 높이가 있는 지형: 평평한 높은 단(단차 = 절벽 턱) 1개 + 올라가는 경사로 1개.
// 씬을 건드리지 않도록 ShooterAgent가 런타임에 만든다. 꺼져 있으면(Active=false) 오브젝트가 모두 비활성이라
// 기존(평지) 환경과 완전히 같다. reset 명령의 terrain으로 켜고 끈다.
//
// 지형 좌표(로컬): 단은 원점 중심 w x d, 경사로는 단의 +z 쪽 면에 붙어서 바닥까지 내려간다.
// 판마다 Arrange()로 위치와 방향(90도 단위)을 무작위로 바꾼다.
// 바닥 윗면 y=0 기준, 유닛 중심은 지면 + 1 (캡슐 높이 2).
public class ShooterTerrain : MonoBehaviour
{
    public static bool Active { get; private set; }

    public float platformWidth = 5f;     // 단 폭 (로컬 x)
    public float platformDepth = 5f;     // 단 깊이 (로컬 z)
    public float platformHeight = 1.5f;  // 단 높이 — python/shooter_env.py 의 TERRAIN_H 와 맞출 것
    public float rampWidth = 3f;
    public float rampRun = 4.5f;         // 경사로의 수평 길이 (경사각 = atan(1.5/4.5) ≈ 18도)
    public float rampThickness = 0.5f;
    public float arenaLimit = 9f;        // 지형 전체가 이 범위(±) 안에 들어오게 배치
    public float centerRange = 6f;
    public Color platformColor = new Color(0.85f, 0.75f, 0.45f);
    public Color rampColor = new Color(0.90f, 0.55f, 0.25f);

    GameObject platform, ramp;

    public void Build()
    {
        platform = GameObject.CreatePrimitive(PrimitiveType.Cube);
        platform.name = "Platform";
        platform.transform.SetParent(transform, false);
        platform.transform.localPosition = new Vector3(0f, platformHeight * 0.5f, 0f);
        platform.transform.localScale = new Vector3(platformWidth, platformHeight, platformDepth);
        Paint(platform, platformColor);

        // 경사로: 윗면이 (z=d/2, y=h) → (z=d/2+run, y=0) 를 잇도록 기울인 얇은 상자
        float theta = Mathf.Atan2(platformHeight, rampRun);
        float slope = Mathf.Sqrt(rampRun * rampRun + platformHeight * platformHeight);
        Vector3 up = new Vector3(0f, Mathf.Cos(theta), Mathf.Sin(theta));
        Vector3 topMid = new Vector3(0f, platformHeight * 0.5f, platformDepth * 0.5f + rampRun * 0.5f);
        ramp = GameObject.CreatePrimitive(PrimitiveType.Cube);
        ramp.name = "Ramp";
        ramp.transform.SetParent(transform, false);
        ramp.transform.localRotation = Quaternion.Euler(theta * Mathf.Rad2Deg, 0f, 0f);
        ramp.transform.localPosition = topMid - up * (rampThickness * 0.5f);
        ramp.transform.localScale = new Vector3(rampWidth, rampThickness, slope);
        Paint(ramp, rampColor);

        SetActive(false);
    }

    static void Paint(GameObject go, Color c)
    {
        var r = go.GetComponent<Renderer>();
        r.sharedMaterial = new Material(r.sharedMaterial) { color = c };
    }

    public void SetActive(bool on)
    {
        Active = on;
        if (platform != null) platform.SetActive(on);
        if (ramp != null) ramp.SetActive(on);
    }

    // 지형 전체가 아레나 안에 들어오게 위치/방향을 무작위로 정한다
    public void Arrange()
    {
        for (int t = 0; t < 100; t++)
        {
            float yaw = Random.Range(0, 4) * 90f;
            Vector3 c = new Vector3(Random.Range(-centerRange, centerRange), 0f, Random.Range(-centerRange, centerRange));
            transform.SetPositionAndRotation(c, Quaternion.Euler(0f, yaw, 0f));
            if (InsideArena()) break;
        }
        Physics.SyncTransforms();
    }

    bool InsideArena()
    {
        float x0 = -platformWidth * 0.5f, x1 = platformWidth * 0.5f;
        float z0 = -platformDepth * 0.5f, z1 = platformDepth * 0.5f + rampRun;
        foreach (var lp in new[] { new Vector3(x0, 0, z0), new Vector3(x1, 0, z0), new Vector3(x0, 0, z1), new Vector3(x1, 0, z1) })
        {
            Vector3 w = transform.TransformPoint(lp);
            if (Mathf.Abs(w.x) > arenaLimit || Mathf.Abs(w.z) > arenaLimit) return false;
        }
        return true;
    }

    // 월드 (x,z) 위치의 지면 높이. 꺼져 있으면 항상 0.
    public float GroundHeight(float x, float z)
    {
        if (!Active) return 0f;
        Vector3 l = transform.InverseTransformPoint(new Vector3(x, 0f, z));
        float hw = platformWidth * 0.5f, hd = platformDepth * 0.5f;
        if (Mathf.Abs(l.x) <= hw && Mathf.Abs(l.z) <= hd) return platformHeight;
        if (Mathf.Abs(l.x) <= rampWidth * 0.5f && l.z > hd && l.z < hd + rampRun)
            return platformHeight * (1f - (l.z - hd) / rampRun);
        return 0f;
    }

    // 엄폐물 배치 때 지형을 피하기 위한 검사 (margin만큼 넓힌 발자국 안인지)
    public bool Footprint(Vector3 world, float margin)
    {
        if (!Active) return false;
        Vector3 l = transform.InverseTransformPoint(world);
        return Mathf.Abs(l.x) <= platformWidth * 0.5f + margin &&
               l.z >= -platformDepth * 0.5f - margin &&
               l.z <= platformDepth * 0.5f + rampRun + margin;
    }
}
