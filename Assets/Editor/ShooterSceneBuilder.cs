using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// 메뉴: Tools > RL > Build Shooter Scene
// 새 씬(Assets/Scenes/ShooterScene.unity)에 20x20 아레나, 엄폐물, 에이전트(파랑), 봇(빨강)을 만든다.
public static class ShooterSceneBuilder
{
    const string ScenePath = "Assets/Scenes/ShooterScene.unity";
    const string MatDir = "Assets/Materials";

    [MenuItem("Tools/RL/Build Shooter Scene")]
    public static void Build()
    {
        if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        var floorMat = Mat("Floor", new Color(0.35f, 0.37f, 0.4f));
        var wallMat = Mat("Wall", new Color(0.15f, 0.16f, 0.2f));
        var coverMat = Mat("Cover", new Color(0.6f, 0.5f, 0.3f));
        var blueMat = Mat("Agent", new Color(0.2f, 0.45f, 0.95f));
        var redMat = Mat("Bot", new Color(0.9f, 0.25f, 0.2f));
        var barMat = Mat("HpBar", new Color(0.3f, 0.9f, 0.3f));
        var gunMat = Mat("Gun", new Color(0.9f, 0.9f, 0.9f));

        // ---- 아레나 ----
        var arena = new GameObject("Arena");
        Cube("Floor", arena.transform, new Vector3(0, -0.25f, 0), new Vector3(22, 0.5f, 22), floorMat);
        Cube("WallN", arena.transform, new Vector3(0, 1, 10.5f), new Vector3(22, 2, 1), wallMat);
        Cube("WallS", arena.transform, new Vector3(0, 1, -10.5f), new Vector3(22, 2, 1), wallMat);
        Cube("WallE", arena.transform, new Vector3(10.5f, 1, 0), new Vector3(1, 2, 22), wallMat);
        Cube("WallW", arena.transform, new Vector3(-10.5f, 1, 0), new Vector3(1, 2, 22), wallMat);

        // ---- 엄폐물 (높이 2: 사격과 시야를 막음) ----
        var cover = new GameObject("Cover");
        Cube("Cover1", cover.transform, new Vector3(0, 1, 0), new Vector3(3, 2, 1), coverMat);
        Cube("Cover2", cover.transform, new Vector3(-5, 1, 4), new Vector3(1, 2, 3), coverMat);
        Cube("Cover3", cover.transform, new Vector3(5, 1, -4), new Vector3(1, 2, 3), coverMat);
        Cube("Cover4", cover.transform, new Vector3(-5, 1, -5), new Vector3(2, 2, 2), coverMat);
        Cube("Cover5", cover.transform, new Vector3(5, 1, 5), new Vector3(2, 2, 2), coverMat);
        foreach (Transform t in cover.transform) t.gameObject.isStatic = false;   // 런타임에 위치를 바꾸므로 static 해제

        // ---- 유닛 ----
        var agentUnit = MakeUnit("Agent", new Vector3(-6, 1, -6), 45f, blueMat, barMat, gunMat, Color.cyan);
        var botUnit = MakeUnit("Bot", new Vector3(6, 1, 6), 225f, redMat, barMat, gunMat, new Color(1f, 0.6f, 0.1f));

        var bot = botUnit.gameObject.AddComponent<ShooterBot>();
        bot.enemy = agentUnit;
        bot.level = 1;

        var agent = agentUnit.gameObject.AddComponent<ShooterAgent>();
        agent.enemyUnit = botUnit;
        agent.bot = bot;
        agent.coverRoot = cover.transform;

        // ---- 카메라 ----
        var cam = Camera.main;
        if (cam != null)
        {
            cam.transform.position = new Vector3(0f, 21f, -9f);
            cam.transform.rotation = Quaternion.Euler(60f, 0f, 0f);
            cam.fieldOfView = 60f;
        }

        EditorSceneManager.SaveScene(scene, ScenePath);
        Selection.activeGameObject = agentUnit.gameObject;
        Debug.Log("[ShooterSceneBuilder] 씬 생성 완료: " + ScenePath +
                  "\nPlay 시 Python이 없으면 키보드 모드 (WASD 화면 기준 이동, 마우스 방향을 바라봄, 좌클릭 발사).");
    }

    // 이미 만든 씬을 다시 만들지 않고, 엄폐물만 static 해제 (맵 무작위화에 필요). 실행 후 Ctrl+S로 저장.
    [MenuItem("Tools/RL/Fix Cover (make non-static)")]
    public static void FixCover()
    {
        var cover = GameObject.Find("Cover");
        if (cover == null) { Debug.LogWarning("[ShooterSceneBuilder] 'Cover' 오브젝트를 찾지 못했습니다. ShooterScene을 열어 두세요."); return; }
        foreach (Transform t in cover.transform) t.gameObject.isStatic = false;
        EditorSceneManager.MarkSceneDirty(EditorSceneManager.GetActiveScene());
        Debug.Log("[ShooterSceneBuilder] 엄폐물 static 해제 완료. Ctrl+S로 씬을 저장하세요.");
    }

    static ShooterUnit MakeUnit(string name, Vector3 pos, float yaw, Material body, Material bar, Material gun, Color bulletColor)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Capsule);
        go.name = name;
        go.transform.SetPositionAndRotation(pos, Quaternion.Euler(0, yaw, 0));
        go.GetComponent<Renderer>().sharedMaterial = body;

        var rb = go.AddComponent<Rigidbody>();
        rb.useGravity = true;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;

        var unit = go.AddComponent<ShooterUnit>();
        unit.bulletColor = bulletColor;

        // 총구 방향 표시 (콜라이더 제거)
        var barrel = GameObject.CreatePrimitive(PrimitiveType.Cube);
        barrel.name = "Gun";
        Object.DestroyImmediate(barrel.GetComponent<Collider>());
        barrel.transform.SetParent(go.transform, false);
        barrel.transform.localPosition = new Vector3(0, 0.3f, 0.6f);
        barrel.transform.localScale = new Vector3(0.2f, 0.2f, 0.7f);
        barrel.GetComponent<Renderer>().sharedMaterial = gun;

        // 체력바 (월드 좌표로 갱신하므로 부모만 걸어 둠)
        var hp = GameObject.CreatePrimitive(PrimitiveType.Cube);
        hp.name = "HpBar";
        Object.DestroyImmediate(hp.GetComponent<Collider>());
        hp.transform.SetParent(go.transform, false);
        hp.GetComponent<Renderer>().sharedMaterial = bar;
        unit.hpBar = hp.transform;
        return unit;
    }

    static GameObject Cube(string name, Transform parent, Vector3 pos, Vector3 scale, Material m)
    {
        var c = GameObject.CreatePrimitive(PrimitiveType.Cube);
        c.name = name;
        c.transform.SetParent(parent, false);
        c.transform.position = pos;
        c.transform.localScale = scale;
        c.GetComponent<Renderer>().sharedMaterial = m;
        c.isStatic = true;
        return c;
    }

    // 머티리얼을 에셋으로 저장해 씬에서 참조가 끊기지 않게 한다
    static Material Mat(string name, Color color)
    {
        if (!AssetDatabase.IsValidFolder(MatDir)) AssetDatabase.CreateFolder("Assets", "Materials");
        string path = $"{MatDir}/Shooter_{name}.mat";
        var m = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (m == null)
        {
            var tmp = GameObject.CreatePrimitive(PrimitiveType.Cube);
            m = new Material(tmp.GetComponent<Renderer>().sharedMaterial);
            Object.DestroyImmediate(tmp);
            AssetDatabase.CreateAsset(m, path);
        }
        m.color = color;
        EditorUtility.SetDirty(m);
        return m;
    }
}
