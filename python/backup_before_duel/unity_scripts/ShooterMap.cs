using System.Collections.Generic;
using UnityEngine;

// 고정 맵 모음. 씬을 건드리지 않고 ShooterAgent가 런타임에 만든다 (처음엔 모두 꺼짐 = 기존 환경).
// reset 명령의 map(1~)으로 켜고, map=0이면 모두 끈다. 맵이 켜지면 엄폐물(coverRoot)과 무작위 지형은 꺼진다.
// 진영(side) 0 = A, 1 = B. 두 진영은 스폰 위치/방향이 고정이고(약한 지터만), 판마다 에이전트가 어느 진영인지
// Python이 정한다 (CS처럼 진영을 번갈아 가며 학습/평가).
//
// 좌표: 아레나 안쪽 x,z ∈ [-10, 10], 바닥 윗면 y=0, 유닛 중심 y = 지면 + 1 (캡슐 높이 2).
//
// ───────── 맵 1 "롱 라인" ─────────
//   z↑   (위가 북)
//   A: 북서쪽 고지대(높이 1.5). 동쪽의 긴 통로(x 0~10)가 내려다보이고 엄폐물 위로 시야가 열린다.
//      하지만 발밑 가까이엔 엄폐물이 없고, 내려가는 경사로 하나뿐이라 노출된 채로 싸워야 한다.
//   B: 남동쪽 저지대. 스폰 바로 앞에 엄폐물 벽이 있고, 서쪽으로 돌아 고지대 밑(사각지대)으로 접근할 수 있다.
//      대신 긴 통로를 건너면 A에게 노출된다.
//   중앙에는 2x2 기둥 하나.
public class ShooterMap : MonoBehaviour
{
    public static bool Active { get; private set; }
    public static int CurrentId { get; private set; }

    public float rampThickness = 0.5f;
    public Color coverColor = new Color(0.45f, 0.50f, 0.60f);
    [Tooltip("낮은 엄폐물 높이. 상체 조준점(중심+0.6=1.6)과 총알 반지름(0.15)보다 낮게 해서, 높은 곳 눈높이에서는 넘어 보이게 한다")]
    public float lowCoverH = 1.4f;
    public Color lowCoverColor = new Color(0.65f, 0.72f, 0.82f);
    public Color platformColor = new Color(0.85f, 0.75f, 0.45f);
    public Color rampColor = new Color(0.90f, 0.55f, 0.25f);

    class MapDef
    {
        public GameObject root;
        public Vector3[] spawnPos = new Vector3[2];
        public float[] spawnYaw = new float[2];
    }

    readonly Dictionary<int, MapDef> maps = new Dictionary<int, MapDef>();

    public void Build()
    {
        maps[1] = BuildMap1();
        maps[2] = BuildMap2();
        SetMap(0);
    }

    // id: 0이면 모든 맵 끔. 없는 번호면 끈 것과 같다.
    public void SetMap(int id)
    {
        foreach (var kv in maps) kv.Value.root.SetActive(kv.Key == id);
        Active = id > 0 && maps.ContainsKey(id);
        CurrentId = Active ? id : 0;
    }

    // 진영별 스폰 (고정 위치 + 약한 무작위 지터: 평가 100판이 똑같은 판이 되지 않게)
    public void GetSpawn(int side, float posJitter, float yawJitter, out Vector3 pos, out float yaw)
    {
        MapDef d = maps[CurrentId];
        side = Mathf.Clamp(side, 0, 1);
        pos = d.spawnPos[side];
        pos.x += Random.Range(-posJitter, posJitter);
        pos.z += Random.Range(-posJitter, posJitter);
        yaw = d.spawnYaw[side] + Random.Range(-yawJitter, yawJitter);
    }

    // ---------------- 맵 1 ----------------
    MapDef BuildMap1()
    {
        var d = new MapDef();
        d.root = new GameObject("Map1_LongLine");
        d.root.transform.SetParent(transform, false);

        // 고지대 (A 진영): x -10..-2, z 4..10, 높이 1.5
        AddBox(d, "HighGround", -6f, 7f, 8f, 6f, 1.5f, platformColor);
        // 고지대에서 남쪽으로 내려가는 경사로 (윗면 중앙 (-6, 4), 수평 길이 4.5)
        AddRamp(d, "RampSouth", -6f, 4f, 180f, 3f, 4.5f, 1.5f);

        // 중앙 기둥
        AddBox(d, "Pillar", 0f, 0f, 2f, 2f, 2f, coverColor);
        // 경사로 아래에서 남쪽을 막아 주는 벽 (서쪽 우회로의 엄폐물)
        AddBox(d, "WestWall", -4f, -3.5f, 3f, 1f, 2f, coverColor);
        // B 진영 스폰 앞 낮은 엄폐물(높이 1.5): 지상에서는 시야와 총알을 막지만 고지대의 눈높이로는 넘어 보인다.
        // (예전에는 높이 2라서 A 스폰-B 스폰 직선이 이 벽 한가운데를 지나, 고지대 동쪽 끝에서만 맞았다)
        AddBox(d, "B_Wall1", 4.5f, -5.5f, 4f, 1f, lowCoverH, lowCoverColor);
        AddBox(d, "B_Wall2", 8.5f, -2f, 1f, 3f, lowCoverH, lowCoverColor);
        // 긴 통로(동쪽) 중간 엄폐물: 낮은 것과 높은 것을 섞는다
        AddBox(d, "Lane_Wall", 3.5f, 3f, 1f, 3f, lowCoverH, lowCoverColor);
        AddBox(d, "Lane_Block", 7f, 5f, 2f, 2f, 2f, coverColor);

        // 스폰: A는 고지대 위(지면 1.5 + 1 + 여유 0.1), 서로 마주 보는 방향
        d.spawnPos[0] = new Vector3(-6f, 2.6f, 8f);
        d.spawnYaw[0] = 142f;
        d.spawnPos[1] = new Vector3(6.5f, 1f, -8f);
        d.spawnYaw[1] = 322f;
        return d;
    }

    // ---------------- 맵 2 "미드" ----------------
    // 고지대가 스폰이 아니라 맵 한가운데(x -3..3, z -2..2, 높이 1.5)에 있고, 올라가는 경사로는 서쪽 끝 하나뿐이다.
    //   A: 남서쪽 스폰. 중앙 고지 경사로가 가깝다 → 먼저 올라가 중앙을 선점하면 사방이 내려다보인다.
    //      하지만 스폰 주변에는 엄폐물이 하나뿐이라 올라가기 전까지 노출되어 있다.
    //   B: 북동쪽 스폰. 스폰 앞에 엄폐물이 겹겹이 있고, 북쪽 엄폐물을 끼고 A의 경사로 발치로 돌아 들어가는 우회로가 있다.
    //      중앙 고지의 동쪽 벽은 절벽(경사로 없음)이라 B는 그 벽 밑이 사각지대지만, 고지 위로는 올라갈 수 없다.
    MapDef BuildMap2()
    {
        var d = new MapDef();
        d.root = new GameObject("Map2_Mid");
        d.root.transform.SetParent(transform, false);

        // 중앙 고지 + 서쪽으로 내려가는 경사로 (윗면 중앙 (-3, 0), 서쪽 = yaw 270, 수평 길이 4.5)
        AddBox(d, "CenterHigh", 0f, 0f, 6f, 4f, 1.5f, platformColor);
        AddRamp(d, "RampWest", -3f, 0f, 270f, 3f, 4.5f, 1.5f);

        // A 쪽: 엄폐물 하나
        AddBox(d, "A_Wall", -5f, -4.5f, 1f, 3f, 2f, coverColor);
        // B 쪽: 스폰 앞 엄폐물 여러 개 (벽 둘은 낮아서 중앙 고지에서는 넘어 보임) + 북쪽 우회로 엄폐물
        AddBox(d, "B_Wall1", 6f, 4f, 1f, 4f, lowCoverH, lowCoverColor);
        AddBox(d, "B_Wall2", 3.5f, 7f, 4f, 1f, lowCoverH, lowCoverColor);
        AddBox(d, "B_Block", 8.5f, 1.5f, 2f, 2f, 2f, coverColor);
        AddBox(d, "N_Wall", -4f, 4.5f, 3f, 1f, 2f, coverColor);

        // 스폰: 둘 다 지면 위, 서로 중앙 쪽을 본다
        d.spawnPos[0] = new Vector3(-8f, 1f, -6f);
        d.spawnYaw[0] = 53f;
        d.spawnPos[1] = new Vector3(8f, 1f, 6f);
        d.spawnYaw[1] = 233f;
        return d;
    }

    // ---------------- 부품 ----------------
    void AddBox(MapDef d, string name, float x, float z, float sx, float sz, float h, Color c)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
        go.name = name;
        go.transform.SetParent(d.root.transform, false);
        go.transform.localPosition = new Vector3(x, h * 0.5f, z);
        go.transform.localScale = new Vector3(sx, h, sz);
        Paint(go, c);
    }

    // 윗면 가장자리 중앙 (x, z)에서 yaw 방향(0=+z, 오른쪽 +)으로 run만큼 가며 높이 h → 0 으로 내려가는 경사로
    void AddRamp(MapDef d, string name, float x, float z, float yaw, float width, float run, float h)
    {
        var pivot = new GameObject(name + "_Pivot");
        pivot.transform.SetParent(d.root.transform, false);
        pivot.transform.localPosition = new Vector3(x, 0f, z);
        pivot.transform.localRotation = Quaternion.Euler(0f, yaw, 0f);

        float theta = Mathf.Atan2(h, run);
        float slope = Mathf.Sqrt(run * run + h * h);
        Vector3 up = new Vector3(0f, Mathf.Cos(theta), Mathf.Sin(theta));
        Vector3 topMid = new Vector3(0f, h * 0.5f, run * 0.5f);

        var ramp = GameObject.CreatePrimitive(PrimitiveType.Cube);
        ramp.name = name;
        ramp.transform.SetParent(pivot.transform, false);
        ramp.transform.localRotation = Quaternion.Euler(theta * Mathf.Rad2Deg, 0f, 0f);
        ramp.transform.localPosition = topMid - up * (rampThickness * 0.5f);
        ramp.transform.localScale = new Vector3(width, rampThickness, slope);
        Paint(ramp, rampColor);
    }

    static void Paint(GameObject go, Color c)
    {
        var r = go.GetComponent<Renderer>();
        r.sharedMaterial = new Material(r.sharedMaterial) { color = c };
    }
}
