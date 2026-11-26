using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// 메뉴: Tools > RL > Build Ball Scene
// 현재 씬에 바닥/공/목표/장애물을 만들고 BallAgent를 연결한다.
public static class BallSceneBuilder
{
    [MenuItem("Tools/RL/Build Ball Scene")]
    public static void Build()
    {
        foreach (var name in new[] { "Ground", "Ball", "Target", "Obstacles" })
        {
            var old = GameObject.Find(name);
            if (old != null) Object.DestroyImmediate(old);
        }

        var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);   // 10 x 10
        ground.name = "Ground";
        ground.transform.position = Vector3.zero;

        var target = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        target.name = "Target";
        target.transform.localScale = new Vector3(1f, 0.05f, 1f);
        target.transform.position = new Vector3(2f, 0.05f, 2f);
        Object.DestroyImmediate(target.GetComponent<Collider>());
        var trig = target.AddComponent<BoxCollider>();
        trig.isTrigger = true;
        trig.size = new Vector3(1f, 20f, 1f);   // 납작한 원판이라 위로 넉넉하게
        SetColor(target, new Color(0.2f, 0.8f, 0.3f));

        var obstacles = new GameObject("Obstacles");
        Vector3[] spots = { new(-2, 0.5f, 0), new(2, 0.5f, -1), new(0, 0.5f, 2.5f), new(-1, 0.5f, -2.5f) };
        foreach (var s in spots)
        {
            var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
            box.name = "Obstacle";
            box.transform.SetParent(obstacles.transform);
            box.transform.position = s;
            SetColor(box, new Color(0.8f, 0.3f, 0.2f));
        }

        var ball = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        ball.name = "Ball";
        ball.transform.position = new Vector3(0f, 0.5f, 0f);
        var rb = ball.AddComponent<Rigidbody>();
        rb.mass = 1f;
        rb.angularDrag = 0.5f;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;
        var agent = ball.AddComponent<BallAgent>();
        agent.target = target.transform;
        agent.obstaclesRoot = obstacles.transform;
        SetColor(ball, new Color(0.2f, 0.4f, 0.9f));

        var cam = Camera.main;
        if (cam != null)
        {
            cam.transform.position = new Vector3(0f, 11f, -7f);
            cam.transform.rotation = Quaternion.Euler(60f, 0f, 0f);
        }

        Selection.activeGameObject = ball;
        EditorSceneManager.MarkSceneDirty(EditorSceneManager.GetActiveScene());
        Debug.Log("[BallSceneBuilder] 씬 구성 완료. Ctrl+S로 저장하세요.");
    }

    static void SetColor(GameObject go, Color c)
    {
        var r = go.GetComponent<Renderer>();
        var mat = new Material(r.sharedMaterial) { color = c };
        r.sharedMaterial = mat;
    }
}
