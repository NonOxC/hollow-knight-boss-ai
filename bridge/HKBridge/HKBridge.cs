// HKBridge: lets an external agent (Python) play Hollow Knight boss fights in real game time.
//
//   game -> agent   one JSON line per rendered frame (LateUpdate) while a Godhome boss scene is active:
//                   the knight (incl. HeroController counters the agent's knight model needs), every active
//                   HealthManager (boss) with its animation clip/time and FSM states and its own colliders, every
//                   live damaging collider (exact world shape: box / polygon / circle / aabb), and damage events.
//                   v0.3.0 adds: "fxt" (Time.fixedTime; accumulator phase = t - fxt), knight dash/attack queue state
//                   ("dq","dqing","aq","aqing"), "fall" (cState.falling), "px","py" (Rigidbody2D.position: the
//                   physics position; the transform x,y is interpolated between physics steps), "interp", "kw" = terrain from the knight's own raycasts exactly as
//                   phase10/km.py world_from_sim (floor = y - down-ray + FEET, walls from rays at y-0.7 -/+ HALF_W,
//                   layer mask 256 as HeroController), and per enemy "ctr"/"fps" (raw tk2d clipTime in frames, clip
//                   fps), "lay" (layer) and "hb" (layer-11 hurtboxes in its tree, as the sim's Perception targets).
//                   v0.4.0 adds "o": every damaging OBJECT near the knight, armed or dormant (telegraphs such as a
//                   laser's warning beam whose collider is still disabled), as phase10/obs.py sim_objects sees them:
//                   active (activeInHierarchy) objects with a DamageHero and at least one Collider2D, not in the
//                   knight's tree, within 22.5 u (x) / 16.5 u (y) of the knight (Python re-applies the exact 22/16
//                   window and drops objects whose root or own name is a boss object; "r" is sent for that).
//                     {"id": GameObject instance id, "n": name, "r": root name, "x","y": transform.position,
//                      "sx": lossyScale.x, "psx": product of localScale.x up the parents (= the sim's wscale x),
//                      "clip": tk2d clip (own tk2dSpriteAnimator, else the parent's; CurrentClip, else DefaultClip
//                      as the sim's Animator before its first Play; "" if none), "d": damageDealt of its first
//                      DamageHero, "c": [every Collider2D, enabled or not, in component order:
//                        {"id": collider instance id (same ids as "h"), "en": enabled, "s": shape; boxes also carry
//                         "q": the 4 exact world corners (TransformPoint of the local corners, sim order)}]}
//                   "h" is unchanged.
//   agent -> game   text lines:  "B <seq> <buttons>"  hold exactly these buttons until the next B line
//                                 (letters: L R U D J=jump A=attack S=dash C=cast F=focus Q=quickcast)
//                                 "P <anything>"      ping (echoed back as {"pong":...})
//
// Inputs go in through the game's own input layer: a MonoMod hook on InControl.PlayerAction.UpdateBindings feeds
// the wanted value before the real bindings are read, so HeroController sees exactly what a controller would give.
// Nothing else in the game is changed.
//
// Safety: loopback only (127.0.0.1). The agent's buttons apply only while a client is connected, the last command is
// < 0.25 s old (otherwise all agent buttons are released), and agent control is enabled (F9 toggles; F9 = take over).
// Port: 47228, or the HKBRIDGE_PORT environment variable.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using InControl;
using Modding;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace HKBridge
{
    public class HKBridge : Mod
    {
        internal static HKBridge Instance;
        public HKBridge() : base("HKBridge") { }
        public override string GetVersion() => "0.4.0";

        public override void Initialize()
        {
            Instance = this;
            var go = new GameObject("HKBridge");
            UnityEngine.Object.DontDestroyOnLoad(go);
            go.AddComponent<Bridge>();
            On.InControl.PlayerAction.UpdateBindings += Inject;
            On.DamageHero.OnEnable += (orig, self) => { orig(self); Bridge.NewHazards.Enqueue(self); };
            ModHooks.AfterTakeDamageHook += (hazardType, damage) =>
            {
                Bridge.PendingEvents.Enqueue("{\"ev\":\"hero_damage\",\"hazard\":" + hazardType + ",\"dmg\":" + damage + "}");
                return damage;
            };
            Log("HKBridge ready on 127.0.0.1:" + Bridge.Port + " (F9 toggles agent control)");
        }

        private static void Inject(On.InControl.PlayerAction.orig_UpdateBindings orig, PlayerAction self, ulong updateTick, float deltaTime)
        {
            if (Bridge.Wants(self))
                self.UpdateWithValue(1f, updateTick, deltaTime);
            orig(self, updateTick, deltaTime);
        }
    }

    public class Bridge : MonoBehaviour
    {
        public static readonly int Port = ParsePort();
        public static readonly ConcurrentQueue<string> PendingEvents = new ConcurrentQueue<string>();
        public static readonly ConcurrentQueue<DamageHero> NewHazards = new ConcurrentQueue<DamageHero>();

        // command state (written by the reader thread, read on the main thread)
        private static volatile string buttons = "";
        private static long cmdSeq = -1;
        private static long cmdTicks;                       // Stopwatch ticks of the last command
        private static volatile bool connected;
        private static bool agentEnabled = true;
        private static readonly Stopwatch Clock = Stopwatch.StartNew();
        private const double StaleSeconds = 0.25;

        private static readonly Dictionary<PlayerAction, char> ActionLetter = new Dictionary<PlayerAction, char>();
        private static HeroActions boundActions;

        private TcpListener listener;
        private Thread acceptThread;
        private TcpClient client;
        private readonly BlockingCollection<string> outbox = new BlockingCollection<string>(new ConcurrentQueue<string>());

        private string scene = "";
        private bool inFight;
        private int frame, fixedSteps;
        private HealthManager[] healthManagers = new HealthManager[0];
        private readonly HashSet<DamageHero> hazards = new HashSet<DamageHero>();
        private readonly HashSet<int> seenObj = new HashSet<int>();                 // "o": one record per GameObject
        private readonly List<Collider2D> colBuf = new List<Collider2D>(8);
        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        private static readonly BindingFlags Priv = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        private static readonly FieldInfo FJumpSteps = typeof(HeroController).GetField("jump_steps", Priv);
        private static readonly FieldInfo FJumpedSteps = typeof(HeroController).GetField("jumped_steps", Priv);
        private static readonly FieldInfo FDjSteps = typeof(HeroController).GetField("doubleJump_steps", Priv);
        private static readonly FieldInfo FDjDone = typeof(HeroController).GetField("doubleJumped", Priv);
        private static readonly FieldInfo FAirDashed = typeof(HeroController).GetField("airDashed", Priv);
        private static readonly FieldInfo FDashTimer = typeof(HeroController).GetField("dash_timer", Priv);
        private static readonly FieldInfo FDashCd = typeof(HeroController).GetField("dashCooldownTimer", Priv);
        private static readonly FieldInfo FShadowCd = typeof(HeroController).GetField("shadowDashTimer", Priv);
        private static readonly FieldInfo FAtkTime = typeof(HeroController).GetField("attack_time", Priv);
        private static readonly FieldInfo FAtkCd = typeof(HeroController).GetField("attack_cooldown", Priv);
        private static readonly FieldInfo FJumpQ = typeof(HeroController).GetField("jumpQueueSteps", Priv);
        private static readonly FieldInfo FJumpQing = typeof(HeroController).GetField("jumpQueuing", Priv);
        private static readonly FieldInfo FDjQ = typeof(HeroController).GetField("doubleJumpQueueSteps", Priv);
        private static readonly FieldInfo FDjQing = typeof(HeroController).GetField("doubleJumpQueuing", Priv);
        private static readonly FieldInfo FRecoilSteps = typeof(HeroController).GetField("recoilSteps", Priv);
        private static readonly FieldInfo FRecoilLarge = typeof(HeroController).GetField("recoilLarge", Priv);
        private static readonly FieldInfo FDashQ = typeof(HeroController).GetField("dashQueueSteps", Priv);
        private static readonly FieldInfo FDashQing = typeof(HeroController).GetField("dashQueuing", Priv);
        private static readonly FieldInfo FAtkQ = typeof(HeroController).GetField("attackQueueSteps", Priv);
        private static readonly FieldInfo FAtkQing = typeof(HeroController).GetField("attackQueuing", Priv);
        private static readonly FieldInfo FClipTime = typeof(tk2dSpriteAnimator).GetField("clipTime", Priv);

        // terrain raycasts (v0.3.0): exactly phase10/km.py world_from_sim, with HeroController's own terrain mask
        // (Physics2D.Raycast(..., 256) = layer 8 throughout HeroController)
        private const int TerrainMask = 1 << 8;
        private const float RayDist = 60f;
        private const float Feet = 1.4081f;      // km.FEET: transform y minus floor surface when standing
        private const float HalfW = 0.25f;       // km.HALF_W
        private const int EnemyLayer = 11;       // nail-hittable hurtboxes (hk_pomdp.agent.features.ENEMY_LAYER)
        private const float ObjDX = 22.5f, ObjDY = 16.5f;   // "o" pre-filter (Python applies sim_objects' exact 22 / 16)

        private static int ParsePort()
        {
            var s = Environment.GetEnvironmentVariable("HKBRIDGE_PORT");
            return int.TryParse(s, out var p) ? p : 47228;
        }

        // ------------------------------------------------------------------------------------------ input side
        internal static bool Wants(PlayerAction a)
        {
            if (!connected || !agentEnabled) return false;
            if ((Clock.ElapsedTicks - Interlocked.Read(ref cmdTicks)) > StaleSeconds * Stopwatch.Frequency) return false;
            var ia = InputHandler.Instance != null ? InputHandler.Instance.inputActions : null;
            if (ia == null) return false;
            if (!ReferenceEquals(ia, boundActions))
            {
                ActionLetter.Clear();
                ActionLetter[ia.left] = 'L'; ActionLetter[ia.right] = 'R'; ActionLetter[ia.up] = 'U'; ActionLetter[ia.down] = 'D';
                ActionLetter[ia.jump] = 'J'; ActionLetter[ia.attack] = 'A'; ActionLetter[ia.dash] = 'S';
                ActionLetter[ia.cast] = 'C'; ActionLetter[ia.focus] = 'F'; ActionLetter[ia.quickCast] = 'Q';
                boundActions = ia;
            }
            return ActionLetter.TryGetValue(a, out var c) && buttons.IndexOf(c) >= 0;
        }

        // ------------------------------------------------------------------------------------------ lifecycle
        private void Start()
        {
            listener = new TcpListener(IPAddress.Loopback, Port);
            listener.Start();
            acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "HKBridge accept" };
            acceptThread.Start();
            new Thread(WriteLoop) { IsBackground = true, Name = "HKBridge write" }.Start();
        }

        private void OnEnable() => UnityEngine.SceneManagement.SceneManager.activeSceneChanged += OnScene;
        private void OnDisable() => UnityEngine.SceneManagement.SceneManager.activeSceneChanged -= OnScene;

        private void OnApplicationQuit()
        {
            try { client?.Close(); } catch { }
            try { listener?.Stop(); } catch { }
        }

        private void AcceptLoop()
        {
            while (true)
            {
                TcpClient c;
                try { c = listener.AcceptTcpClient(); }
                catch { return; }
                try { client?.Close(); } catch { }
                c.NoDelay = true;
                client = c;
                while (outbox.TryTake(out _)) { }
                connected = true;
                HKBridge.Instance?.Log("agent connected");
                ReadLoop(c);
                connected = false;
                buttons = "";
                HKBridge.Instance?.Log("agent disconnected");
            }
        }

        private void ReadLoop(TcpClient c)
        {
            try
            {
                var r = new StreamReader(c.GetStream(), new UTF8Encoding(false));
                string line;
                while ((line = r.ReadLine()) != null)
                {
                    if (line.Length == 0) continue;
                    if (line[0] == 'B')
                    {
                        var parts = line.Split(' ');
                        if (parts.Length >= 2 && long.TryParse(parts[1], out var seq))
                        {
                            buttons = parts.Length >= 3 ? parts[2] : "";
                            Interlocked.Exchange(ref cmdSeq, seq);
                            Interlocked.Exchange(ref cmdTicks, Clock.ElapsedTicks);
                        }
                    }
                    else if (line[0] == 'P')
                    {
                        outbox.Add("{\"pong\":\"" + Esc(line.Length > 2 ? line.Substring(2) : "") + "\"}");
                    }
                }
            }
            catch { }
        }

        private void WriteLoop()
        {
            while (true)
            {
                string s = outbox.Take();
                // the agent wants the newest frame: drop a backlog
                while (outbox.Count > 3 && outbox.TryTake(out var newer)) s = newer;
                var c = client;
                if (c == null || !connected) continue;
                try
                {
                    var b = Encoding.UTF8.GetBytes(s + "\n");
                    c.GetStream().Write(b, 0, b.Length);
                }
                catch { connected = false; }
            }
        }

        private void OnScene(Scene from, Scene to)
        {
            scene = to.name;
            frame = 0;
            fixedSteps = 0;
            hazards.Clear();
            healthManagers = new HealthManager[0];
            inFight = scene.StartsWith("GG_") && !(scene.StartsWith("GG_Atrium") || scene.StartsWith("GG_Workshop")
                || scene.StartsWith("GG_Waterways") || scene.StartsWith("GG_Spa") || scene.StartsWith("GG_Engine")
                || scene.StartsWith("GG_Unlock") || scene.StartsWith("GG_Blue_Room") || scene.StartsWith("GG_Door")
                || scene.StartsWith("GG_End") || scene.StartsWith("GG_Boss_Door") || scene.StartsWith("GG_Entrance"));
            if (connected)
                outbox.Add("{\"scene\":\"" + Esc(scene) + "\",\"fight\":" + B(inFight) + ",\"fixedDeltaTime\":" + D(Time.fixedDeltaTime) + "}");
        }

        private void FixedUpdate() { if (inFight) fixedSteps++; }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.F9))
            {
                agentEnabled = !agentEnabled;
                HKBridge.Instance?.Log("agent control " + (agentEnabled ? "ON" : "OFF"));
            }
        }

        // ------------------------------------------------------------------------------------------ state side
        private void LateUpdate()
        {
            while (NewHazards.TryDequeue(out var nh)) if (nh != null && nh.gameObject.scene.IsValid()) hazards.Add(nh);
            if (!inFight || !connected) return;
            var hc = HeroController.instance;
            if (hc == null) return;
            if (frame % 15 == 0)
            {
                healthManagers = SceneObjects<HealthManager>();
                foreach (var dh in SceneObjects<DamageHero>()) hazards.Add(dh);
                hazards.RemoveWhere(d => d == null);
            }
            frame++;
            var pd = PlayerData.instance;
            var sb = new StringBuilder(4096);
            sb.Append("{\"f\":").Append(frame).Append(",\"fx\":").Append(fixedSteps)
              .Append(",\"t\":").Append(D(Time.time)).Append(",\"ut\":").Append(D(Time.unscaledTime))
              .Append(",\"fxt\":").Append(D(Time.fixedTime))
              .Append(",\"dt\":").Append(D(Time.deltaTime)).Append(",\"ts\":").Append(D(Time.timeScale))
              .Append(",\"seq\":").Append(Interlocked.Read(ref cmdSeq)).Append(",\"ctl\":").Append(B(agentEnabled));
            // knight
            var p = hc.transform.position;
            var rb = hc.GetComponent<Rigidbody2D>();
            var cs = hc.cState;
            sb.Append(",\"k\":{\"x\":").Append(D(p.x)).Append(",\"y\":").Append(D(p.y))
              .Append(",\"vx\":").Append(D(rb ? rb.velocity.x : 0f)).Append(",\"vy\":").Append(D(rb ? rb.velocity.y : 0f))
              .Append(",\"gs\":").Append(D(rb ? rb.gravityScale : 0f))
              // physics position: the knight's Rigidbody2D interpolates, so the transform (x,y) is a blend of the last
              // two physics steps; rb.position is the physics state the knight model (km.KS x,y) works in
              .Append(",\"px\":").Append(D(rb ? rb.position.x : p.x)).Append(",\"py\":").Append(D(rb ? rb.position.y : p.y))
              .Append(",\"interp\":").Append(rb ? (int)rb.interpolation : -1)
              .Append(",\"hp\":").Append(pd != null ? pd.health : -1).Append(",\"hpmax\":").Append(pd != null ? pd.CurrentMaxHealth : -1)
              .Append(",\"blue\":").Append(pd != null ? pd.healthBlue : 0).Append(",\"mp\":").Append(pd != null ? pd.MPCharge : 0)
              .Append(",\"st\":\"").Append(hc.hero_state.ToString()).Append('"')
              .Append(",\"acc\":").Append(B(hc.acceptingInput)).Append(",\"cr\":").Append(B(hc.controlReqlinquished))
              .Append(",\"fr\":").Append(B(cs.facingRight)).Append(",\"g\":").Append(B(cs.onGround)).Append(",\"fall\":").Append(B(cs.falling))
              .Append(",\"jmp\":").Append(B(cs.jumping)).Append(",\"dj\":").Append(B(cs.doubleJumping))
              .Append(",\"dash\":").Append(B(cs.dashing)).Append(",\"sdash\":").Append(B(cs.shadowDashing))
              .Append(",\"atk\":").Append(B(cs.attacking)).Append(",\"rec\":").Append(B(cs.recoiling))
              .Append(",\"recl\":").Append(B(cs.recoilingLeft)).Append(",\"recr\":").Append(B(cs.recoilingRight))
              .Append(",\"inv\":").Append(B(cs.invulnerable)).Append(",\"ws\":").Append(B(cs.wallSliding))
              .Append(",\"tw\":").Append(B(cs.touchingWall)).Append(",\"bounce\":").Append(B(cs.bouncing))
              .Append(",\"focus\":").Append(B(cs.focusing)).Append(",\"dead\":").Append(B(cs.dead))
              .Append(",\"js\":").Append(I(FJumpSteps, hc)).Append(",\"jd\":").Append(I(FJumpedSteps, hc))
              .Append(",\"djs\":").Append(I(FDjSteps, hc)).Append(",\"djd\":").Append(Bo(FDjDone, hc))
              .Append(",\"ad\":").Append(Bo(FAirDashed, hc)).Append(",\"dtm\":").Append(Fl(FDashTimer, hc))
              .Append(",\"dcd\":").Append(Fl(FDashCd, hc)).Append(",\"scd\":").Append(Fl(FShadowCd, hc))
              .Append(",\"at\":").Append(Fl(FAtkTime, hc)).Append(",\"acd\":").Append(Fl(FAtkCd, hc))
              .Append(",\"jq\":").Append(I(FJumpQ, hc)).Append(",\"jqing\":").Append(Bo(FJumpQing, hc))
              .Append(",\"djq\":").Append(I(FDjQ, hc)).Append(",\"djqing\":").Append(Bo(FDjQing, hc))
              .Append(",\"rs\":").Append(I(FRecoilSteps, hc))
              .Append(",\"rl\":").Append(Bo(FRecoilLarge, hc))
              .Append(",\"mi\":").Append(D(hc.move_input))
              .Append(",\"dq\":").Append(I(FDashQ, hc)).Append(",\"dqing\":").Append(Bo(FDashQing, hc))
              .Append(",\"aq\":").Append(I(FAtkQ, hc)).Append(",\"aqing\":").Append(Bo(FAtkQing, hc));
            // terrain around the knight from its own raycasts (km.world_from_sim)
            {
                var rd = Physics2D.Raycast(new Vector2(p.x, p.y), Vector2.down, RayDist, TerrainMask);
                var o2 = new Vector2(p.x, p.y - 0.7f);
                var rl = Physics2D.Raycast(o2, Vector2.left, RayDist, TerrainMask);
                var rr = Physics2D.Raycast(o2, Vector2.right, RayDist, TerrainMask);
                float dl = rl.collider != null ? rl.distance : RayDist, dr = rr.collider != null ? rr.distance : RayDist;
                sb.Append(",\"kw\":{\"floor\":").Append(rd.collider != null ? D(p.y - rd.distance + Feet) : "null")
                  .Append(",\"xlo\":").Append(D(p.x - (dl - HalfW))).Append(",\"xhi\":").Append(D(p.x + (dr - HalfW)))
                  .Append(",\"dd\":").Append(rd.collider != null ? D(rd.distance) : "null")
                  .Append(",\"dl\":").Append(rl.collider != null ? D(rl.distance) : "null")
                  .Append(",\"dr\":").Append(rr.collider != null ? D(rr.distance) : "null").Append('}');
            }
            var ia = InputHandler.Instance != null ? InputHandler.Instance.inputActions : null;
            if (ia != null)
            {
                // the buttons exactly as the game registered them this frame (after injection)
                sb.Append(",\"in\":\"")
                  .Append(ia.left.IsPressed ? "L" : "").Append(ia.right.IsPressed ? "R" : "")
                  .Append(ia.up.IsPressed ? "U" : "").Append(ia.down.IsPressed ? "D" : "")
                  .Append(ia.jump.IsPressed ? "J" : "").Append(ia.attack.IsPressed ? "A" : "")
                  .Append(ia.dash.IsPressed ? "S" : "").Append('"');
            }
            var heroBox = hc.transform.Find("HeroBox");
            var hbc = heroBox != null ? heroBox.GetComponent<Collider2D>() : null;
            if (hbc != null && hbc.enabled) { sb.Append(",\"box\":"); Shape(sb, hbc); }
            sb.Append('}');
            // enemies (HealthManager objects)
            sb.Append(",\"e\":[");
            bool first = true;
            foreach (var hm in healthManagers)
            {
                if (hm == null || !hm.enabled || !hm.gameObject.activeInHierarchy) continue;
                if (!first) sb.Append(',');
                first = false;
                var g = hm.gameObject;
                var ep = g.transform.position;
                var erb = g.GetComponent<Rigidbody2D>();
                sb.Append("{\"n\":\"").Append(Esc(g.name)).Append("\",\"id\":").Append(g.GetInstanceID())
                  .Append(",\"x\":").Append(D(ep.x)).Append(",\"y\":").Append(D(ep.y))
                  .Append(",\"sx\":").Append(D(g.transform.lossyScale.x))
                  .Append(",\"vx\":").Append(D(erb ? erb.velocity.x : 0f)).Append(",\"vy\":").Append(D(erb ? erb.velocity.y : 0f))
                  .Append(",\"hp\":").Append(hm.hp).Append(",\"inv\":").Append(B(hm.IsInvincible));
                var anim = g.GetComponent<tk2dSpriteAnimator>();
                if (anim != null && anim.CurrentClip != null)
                {
                    sb.Append(",\"clip\":\"").Append(Esc(anim.CurrentClip.name)).Append("\",\"cf\":").Append(anim.CurrentFrame)
                      .Append(",\"ct\":").Append(D(anim.ClipTimeSeconds))
                      .Append(",\"ctr\":").Append(Fl(FClipTime, anim))     // raw clipTime in frames (the sim's clip_time)
                      .Append(",\"fps\":").Append(D(anim.ClipFps > 0f ? anim.ClipFps : anim.CurrentClip.fps));
                    var r = g.GetComponent<Renderer>();
                    sb.Append(",\"vis\":").Append(B(r == null || r.enabled));
                }
                sb.Append(",\"fsm\":{");
                bool ff = true;
                foreach (var fsm in g.GetComponents<PlayMakerFSM>())
                {
                    if (!ff) sb.Append(',');
                    ff = false;
                    sb.Append('"').Append(Esc(fsm.FsmName)).Append("\":\"").Append(Esc(fsm.ActiveStateName ?? "")).Append('"');
                }
                sb.Append("},\"col\":[");
                bool fc = true;
                foreach (var col in g.GetComponents<Collider2D>())
                {
                    if (col == null || !col.enabled) continue;
                    if (!fc) sb.Append(',');
                    fc = false;
                    Shape(sb, col);
                }
                sb.Append("],\"lay\":").Append(g.layer);
                // nail-hittable hurtboxes as the sim's Perception picks them: enabled colliders on layer 11 (Enemies)
                // in this object's tree whose nearest HealthManager (self, parent or grandparent) is this object
                sb.Append(",\"hb\":[");
                fc = true;
                foreach (var col in g.GetComponentsInChildren<Collider2D>())
                {
                    if (col == null || !col.enabled || col.gameObject.layer != EnemyLayer) continue;
                    if (NearestHm(col.transform) != hm) continue;
                    if (!fc) sb.Append(',');
                    fc = false;
                    Shape(sb, col);
                }
                sb.Append("]}");
            }
            sb.Append(']');
            // live damaging colliders: every enabled collider on an active DamageHero object hurts the knight
            sb.Append(",\"h\":[");
            first = true;
            foreach (var dh in hazards)
            {
                if (dh == null || dh.damageDealt <= 0 || !dh.gameObject.activeInHierarchy) continue;
                foreach (var col in dh.GetComponents<Collider2D>())
                {
                    if (col == null || !col.enabled) continue;
                    if (!first) sb.Append(',');
                    first = false;
                    sb.Append("{\"n\":\"").Append(Esc(dh.gameObject.name)).Append("\",\"id\":").Append(col.GetInstanceID())
                      .Append(",\"d\":").Append(dh.damageDealt).Append(",\"hz\":").Append(dh.hazardType)
                      .Append(",\"s\":");
                    Shape(sb, col);
                    sb.Append('}');
                }
            }
            sb.Append(']');
            // damaging objects, armed or dormant (v0.4.0; phase10/obs.py sim_objects)
            sb.Append(",\"o\":[");
            first = true;
            seenObj.Clear();
            var heroRoot = hc.transform.root;
            foreach (var dh in hazards)
            {
                if (dh == null) continue;
                var g = dh.gameObject;
                if (!g.activeInHierarchy || !seenObj.Add(g.GetInstanceID())) continue;
                var tr = g.transform;
                var root = tr.root;
                if (root == heroRoot) continue;
                var op = tr.position;
                if (Mathf.Abs(op.x - p.x) > ObjDX || Mathf.Abs(op.y - p.y) > ObjDY) continue;
                g.GetComponents(colBuf);
                if (colBuf.Count == 0) continue;
                var an = g.GetComponent<tk2dSpriteAnimator>();
                if (an == null && tr.parent != null) an = tr.parent.GetComponent<tk2dSpriteAnimator>();
                tk2dSpriteAnimationClip oclip = null;
                if (an != null) { oclip = an.CurrentClip; if (oclip == null) oclip = an.DefaultClip; }
                float psx = 1f;
                for (var t = tr; t != null; t = t.parent) psx *= t.localScale.x;
                var dh0 = g.GetComponent<DamageHero>();
                if (!first) sb.Append(',');
                first = false;
                sb.Append("{\"id\":").Append(g.GetInstanceID()).Append(",\"n\":\"").Append(Esc(g.name))
                  .Append("\",\"r\":\"").Append(Esc(root.name))
                  .Append("\",\"x\":").Append(D(op.x)).Append(",\"y\":").Append(D(op.y))
                  .Append(",\"sx\":").Append(D(tr.lossyScale.x)).Append(",\"psx\":").Append(D(psx))
                  .Append(",\"clip\":\"").Append(oclip != null && oclip.name != null ? Esc(oclip.name) : "")
                  .Append("\",\"d\":").Append(dh0 != null ? dh0.damageDealt : 0).Append(",\"c\":[");
                for (int ci = 0; ci < colBuf.Count; ci++)
                {
                    var col = colBuf[ci];
                    if (ci > 0) sb.Append(',');
                    sb.Append("{\"id\":").Append(col.GetInstanceID()).Append(",\"en\":").Append(B(col.enabled)).Append(",\"s\":");
                    Shape(sb, col, true);
                    sb.Append('}');
                }
                sb.Append("]}");
            }
            sb.Append(']');
            if (!PendingEvents.IsEmpty)
            {
                sb.Append(",\"ev\":[");
                bool fe = true;
                while (PendingEvents.TryDequeue(out var ev)) { if (!fe) sb.Append(','); fe = false; sb.Append(ev); }
                sb.Append(']');
            }
            sb.Append('}');
            outbox.Add(sb.ToString());
        }

        // exact world-space collider geometry; corners: boxes also carry "q", their 4 world corners by TransformPoint of
        // the local corners in the sim's order (-,-),(+,-),(+,+),(-,+) (exact under any parent rotation / mirroring)
        private static void Shape(StringBuilder sb, Collider2D col, bool corners = false)
        {
            var tr = col.transform;
            if (col is BoxCollider2D bx)
            {
                Vector2 c = tr.TransformPoint(bx.offset);
                var ls = tr.lossyScale;
                float hx = Mathf.Abs(bx.size.x * ls.x) / 2f, hy = Mathf.Abs(bx.size.y * ls.y) / 2f;
                sb.Append("{\"t\":\"box\",\"c\":[").Append(D(c.x)).Append(',').Append(D(c.y))
                  .Append("],\"h\":[").Append(D(hx)).Append(',').Append(D(hy))
                  .Append("],\"a\":").Append(D(tr.eulerAngles.z));
                if (corners)
                {
                    float sx = bx.size.x / 2f, sy = bx.size.y / 2f, ox = bx.offset.x, oy = bx.offset.y;
                    Vector2 q0 = tr.TransformPoint(new Vector2(ox - sx, oy - sy)), q1 = tr.TransformPoint(new Vector2(ox + sx, oy - sy));
                    Vector2 q2 = tr.TransformPoint(new Vector2(ox + sx, oy + sy)), q3 = tr.TransformPoint(new Vector2(ox - sx, oy + sy));
                    sb.Append(",\"q\":[").Append(D(q0.x)).Append(',').Append(D(q0.y)).Append(',').Append(D(q1.x)).Append(',').Append(D(q1.y))
                      .Append(',').Append(D(q2.x)).Append(',').Append(D(q2.y)).Append(',').Append(D(q3.x)).Append(',').Append(D(q3.y)).Append(']');
                }
                sb.Append('}');
            }
            else if (col is CircleCollider2D cc)
            {
                Vector2 c = tr.TransformPoint(cc.offset);
                var ls = tr.lossyScale;
                float r = cc.radius * Mathf.Max(Mathf.Abs(ls.x), Mathf.Abs(ls.y));
                sb.Append("{\"t\":\"circle\",\"c\":[").Append(D(c.x)).Append(',').Append(D(c.y)).Append("],\"r\":").Append(D(r)).Append('}');
            }
            else if (col is PolygonCollider2D pc && pc.pathCount > 0)
            {
                sb.Append("{\"t\":\"poly\",\"p\":[");
                for (int pi = 0; pi < pc.pathCount; pi++)
                {
                    if (pi > 0) sb.Append(',');
                    sb.Append('[');
                    var pts = pc.GetPath(pi);
                    for (int i = 0; i < pts.Length; i++)
                    {
                        Vector2 w = tr.TransformPoint(pts[i] + pc.offset);
                        if (i > 0) sb.Append(',');
                        sb.Append(D(w.x)).Append(',').Append(D(w.y));
                    }
                    sb.Append(']');
                }
                sb.Append("]}");
            }
            else
            {
                var b = col.bounds;
                sb.Append("{\"t\":\"aabb\",\"b\":[").Append(D(b.min.x)).Append(',').Append(D(b.min.y)).Append(',')
                  .Append(D(b.max.x)).Append(',').Append(D(b.max.y)).Append("]}");
            }
        }

        private static HealthManager NearestHm(Transform t)
        {
            for (int depth = 0; t != null && depth < 3; depth++, t = t.parent)
            {
                var h = t.GetComponent<HealthManager>();
                if (h != null) return h;
            }
            return null;
        }

        private static T[] SceneObjects<T>() where T : Component
        {
            var all = Resources.FindObjectsOfTypeAll<T>();
            var list = new List<T>(all.Length);
            foreach (var c in all)
                if (c != null && c.gameObject.scene.IsValid()) list.Add(c);
            return list.ToArray();
        }

        private static string I(FieldInfo f, object o) => f == null ? "null" : Convert.ToInt32(f.GetValue(o)).ToString(Inv);
        private static string Bo(FieldInfo f, object o) => f == null ? "null" : ((bool)f.GetValue(o) ? "1" : "0");
        private static string Fl(FieldInfo f, object o) => f == null ? "null" : D((float)f.GetValue(o));
        private static string D(float v) => ((double)v).ToString("0.######", Inv);
        private static string B(bool v) => v ? "1" : "0";
        private static string Esc(string s) => s.Replace("\\", "\\\\").Replace("\"", "\\\"");
    }
}
