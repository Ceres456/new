using System.Collections.Generic;
using UnityEngine;

// 직선으로 날아가는 총알. 유닛에 맞으면 데미지, 벽/엄폐물에 맞으면 소멸.
public class Bullet : MonoBehaviour
{
    public static readonly List<Bullet> All = new List<Bullet>();

    [HideInInspector] public ShooterUnit owner;
    Rigidbody rb;

    public Vector3 Position => rb.position;
    public Vector3 Velocity => rb.velocity;

    public void Init(ShooterUnit owner, Vector3 velocity, float life)
    {
        this.owner = owner;
        rb = GetComponent<Rigidbody>();
        rb.velocity = velocity;
        Destroy(gameObject, life);
    }

    void OnEnable() => All.Add(this);
    void OnDisable() => All.Remove(this);

    void OnTriggerEnter(Collider other)
    {
        if (other.isTrigger) return;
        var u = other.GetComponentInParent<ShooterUnit>();
        if (u == owner) return;                 // 내 몸은 통과
        if (u != null && u.Alive)
        {
            u.TakeHit();
            owner.hitsDealt++;
        }
        Destroy(gameObject);
    }

    public static void DestroyAll()
    {
        for (int i = All.Count - 1; i >= 0; i--)
            if (All[i] != null) Destroy(All[i].gameObject);
        All.Clear();
    }
}
