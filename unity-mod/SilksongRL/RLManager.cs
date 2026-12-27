using BepInEx;
using BepInEx.Configuration;
using HarmonyLib;
using UnityEngine;
using System;
using System.Threading.Tasks;
using System.Collections;
using System.Globalization;
using HutongGames.PlayMaker.Actions;
using UnityEngine.SceneManagement;

namespace SilksongRL
{
    [BepInPlugin("silksongrl", "SilksongRL", "1.2.0")]
    // Soft so the plugin still loads without DebugMod and can report the problem itself.
    [BepInDependency(DebugModSaveStates.DebugModGuid, BepInDependency.DependencyFlags.SoftDependency)]
    public class RLManager : BaseUnityPlugin
    {
        // Config entries
        private ConfigEntry<string> configHost;
        private ConfigEntry<int> configPort;
        private ConfigEntry<string> configTargetBoss;
        private ConfigEntry<float> configStepInterval;
        private ConfigEntry<bool> configEvalMode;
        private ConfigEntry<float> configTrainingSpeed;
        private readonly TrainingClock trainingClock = new TrainingClock();
        private bool clientInitialized;
        private bool connecting;
        private const float RECONNECT_TIMEOUT_SECONDS = 120f;
        private int controlGeneration;
        private float lastEpisodeFixedTime = -1f;
        private ConfigEntry<string> configSavestateFile;
        private ConfigEntry<int> configSavestate;

        // P, or auto-start, arms the run. The agent takes over once the game has been ready for
        // READY_SECONDS: any earlier and the first savestate load happens before the HUD exists,
        // which DebugMod cannot survive.
        private const float READY_SECONDS = 0.5f;
        private const float WAITING_LOG_SECONDS = 10f;
        private bool isArmed;
        private float readySince = -1f, nextWaitingLog;

        // Real seconds to hold after a win before resetting, so the kill plays out at any game speed
        private const float WIN_PAUSE_SECONDS = 5.5f;
        private float winTime = float.NegativeInfinity;

        public static bool isAgentControlEnabled = false;

        /// <summary>
        /// True only when there is a savestate to reset with. LethalDamagePatch checks it: cancelling
        /// killing blows without a way to reset would leave the hero unkillable and the fight stuck.
        /// </summary>
        public static bool saveStateResetsActive = false;
        private bool isInEval;

        // Hero and Boss references (tracked via Harmony patches)
        public static HeroController Hero { get; private set; }
        public static HealthManager Boss { get; private set; }
        
        // Static logger reference for use in Harmony patches and other classes
        public static BepInEx.Logging.ManualLogSource StaticLogger;

        private SocketClient client;
        private float stepInterval;

        private static IBossEncounter currentEncounter;
        
        public static ActionSpaceType CurrentActionSpaceType => 
            currentEncounter?.GetActionSpaceType() ?? ActionSpaceType.Basic;

        public static float BossMaxHP => currentEncounter?.GetMaxHP() ?? 0f;
        
        private TrainingEpisodeManager episodeManager;
        private static RLManager instance;
        private readonly EncounterSaveState encounterSaveState = new EncounterSaveState();
        private static bool IsLoadingSaveState => DebugModSaveStates.IsLoading;

        private float[] previousObservations;
        private bool hasPreviousStep = false;
        private bool pendingDoneTransition = false; // Set when episode ends, cleared after storing final transition
        private HealthManager previousBoss; // The boss that previousObservations describes
        private float terminalBossHp = -1f; // Captured at Hornet's death, before the savestate reload
        private int whoDied = -1; // 0: Hornet, 1: Boss (same use as above ^^^)

        private bool isProcessingStep = false;

        public static Action currentAction = new Action();

        private float lastStepTime = 0f;

        private void Awake()
        {
            instance = this;
            StaticLogger = Logger;
            StaticLogger.LogInfo("SilksongRL Mod loaded.");

            SceneManager.sceneLoaded += OnSceneLoaded;

            configHost = Config.Bind("Connection", "Host", "localhost", 
                "Server hostname to connect to");
            configPort = Config.Bind("Connection", "Port", 8000, 
                "Server port to connect to");
            configTargetBoss = Config.Bind("Training", "TargetBoss", "Lace_1",
                "Target boss encounter (e.g., Lace_1)");
            configStepInterval = Config.Bind("Training", "StepInterval", 0.1f,
                "Time interval between RL steps in seconds");
            configEvalMode = Config.Bind("Training", "EvalMode", false,
                "If true, runs in evaluation mode (no training, just inference)");
            
            configTrainingSpeed = Config.Bind("Training", "Speed", 2f,
                "Target simulation speed while training (1-8). Physics timestep is preserved; actual speed depends on hardware.");
            configSavestateFile = Config.Bind("Training", "SavestateFile", "",
                "Savestate file to reset to: a name inside the \"savestates\" folder next to SilksongRL.dll, or a full path. " +
                "Empty uses your own DebugMod savestate of the boss arena if there is one, else the one shipped for the encounter.");
            configSavestate = Config.Bind("Training", "Savestate", -1,
                "DebugMod savestate to reset to (page * 10 + slot); -1 picks automatically. SavestateFile wins over it.");
            AutoStart.Enabled = Environment.GetEnvironmentVariable("SILKSONGRL_AUTO_START") == "1" ||
                Array.IndexOf(Environment.GetCommandLineArgs(), AutoStart.Argument) >= 0;

            // Unity's own volume, so the game's audio settings stay as they are
            if (Config.Bind("Training", "Mute", true,
                    "If true, the game starts muted. With several games running at once you would hear all of them.").Value)
                AudioListener.volume = 0f;
            if (Config.Bind("Debug", "LogBossStates", false,
                    "If true, log every state change of the boss's PlayMaker FSMs and every animation it " +
                    "plays, for working out a boss's attacks.").Value)
                gameObject.AddComponent<BossStateLogger>();
            if (Config.Bind("Display", "ShowActions", true,
                    "If true, show the agent's actions as lit nodes along the top, right of Hornet's health. " +
                    "The agent never sees them: they are drawn after the screen capture.").Value)
                gameObject.AddComponent<ActionOverlay>();
            if (Config.Bind("Display", "ShowBossHealth", true,
                    "If true, show the boss's health as a bar along the bottom of the screen. " +
                    "The agent never sees it: it is drawn after the screen capture.").Value)
                gameObject.AddComponent<BossHealthBar>().Initialize(TargetBoss);
            stepInterval = Mathf.Max(Time.fixedDeltaTime, configStepInterval.Value);
            isInEval = configEvalMode.Value;
            
            var harmony = new Harmony("silksongrl");
            try { WorkerIsolation.Install(harmony); }
            catch (Exception e)
            {
                StaticLogger.LogError($"[RL] Worker initialization failed: {e}");
                Application.Quit();
                enabled = false;
                return;
            }
            harmony.PatchAll();
            
            SocketConfig socketConfig = new SocketConfig
            {
                Host = configHost.Value,
                Port = int.TryParse(Environment.GetEnvironmentVariable("SILKSONGRL_PORT"), out int port) ? port : configPort.Value,
                Timeout = 10f,
                MaxReconnectAttempts = 5,
                ReconnectDelay = 1f
            };
            client = new SocketClient(socketConfig);
            StartCoroutine(DecisionLoop());
            StaticLogger.LogInfo($"[RL] Connecting to {configHost.Value}:{configPort.Value}");
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            RLManager.StaticLogger?.LogInfo($"[ScreenCapture] Scene loaded: {scene.name}");

            if (scene.name == "Pre_Menu_Loader" || scene.name == "Pre_Menu_Intro") return;

            // Initialize encounter based on config
            currentEncounter = CreateEncounter(TargetBoss);
            if (currentEncounter == null)
            {
                StaticLogger.LogError($"[RL] Unknown boss encounter: {TargetBoss}");
                return;
            }

            // Visuals are captured once at the decision boundary, after rendering,
            // together with the vector state. No previous-frame cache updater.

            episodeManager = new TrainingEpisodeManager(currentEncounter);
            episodeManager.OnRequestReset = encounterSaveState.TryLoad;
            episodeManager.OnResetComplete = ResetRL;
            episodeManager.OnWaitingForFight = trainingClock.FastForward;
            episodeManager.OnResetFailed = reason => StopTraining($"The fight could not be reset: {reason}.");

            DebugModSaveStates.Initialize();
            if (AutoStart.Enabled && SelectSavestate())
                StartCoroutine(AutoStart.ContinueFromSavestate(encounterSaveState, () => Arm("auto-start")));

            StaticLogger.LogInfo($"[RL] Initialized with encounter: {currentEncounter.GetEncounterName()}");
            StaticLogger.LogInfo($"[RL] Observation size: {currentEncounter.GetObservationSize()}");
            StaticLogger.LogInfo($"[RL] Action space: {CurrentActionSpaceType} ({ActionManager.GetActionSpaceShape(CurrentActionSpaceType).Length} actions)");
            StaticLogger.LogInfo($"[RL] Mode: {(isInEval ? "Evaluation" : "Training")}");
            
            _ = InitializeClientAsync();

            SceneManager.sceneLoaded -= OnSceneLoaded;
        }

        // The launcher can pick the boss without touching the shared config
        private string TargetBoss => Environment.GetEnvironmentVariable("SILKSONGRL_BOSS") is string boss && boss != ""
            ? boss : configTargetBoss.Value;

        private static int EnvironmentInt(string name, int fallback)
        {
            return int.TryParse(Environment.GetEnvironmentVariable(name), out int value) ? value : fallback;
        }

        private IBossEncounter CreateEncounter(string bossName)
        {
            switch (bossName)
            {
                case "Lace_1":
                    return new LaceEncounter();
                case "Lace_2":
                    return new LaceSecondEncounter();
                case "Savage_Beastfly":
                    return new SavageBeastflyEncounter();
                case "Karmelita":
                    return new KarmelitaEncounter();
                default:
                    return null;
            }
        }

        private void OnDestroy()
        {
            trainingClock.Stop();
            client?.Disconnect();
            currentEncounter?.GetScreenCapture()?.Dispose();
            StaticLogger.LogInfo("[RL] Client disconnected");
        }

        private async Task InitializeClientAsync()
        {
            connecting = true;
            clientInitialized = false;
            try
            {
                // Connect first (no-op for HTTP, establishes connection for sockets)
                bool connected = await client.ConnectAsync();
                if (!connected)
                {
                    StaticLogger.LogError("[RL] Failed to connect to server!");
                    return;
                }

                string bossName = currentEncounter.GetEncounterName();
                int obsSize = currentEncounter.GetObservationSize();
                int[] actionSpaceShape = ActionManager.GetActionSpaceShape(CurrentActionSpaceType);
                ObservationType obsType = currentEncounter.GetObservationType();
                int vectorObsSize = currentEncounter.GetVectorObservationSize();
                var (visualWidth, visualHeight, visualFrames) = currentEncounter.GetVisualObservationSize();
                
                StaticLogger.LogInfo($"[RL] Initializing client for boss: {bossName}");
                StaticLogger.LogInfo($"[RL]   Observation size: {obsSize}, type: {obsType}, vector size: {vectorObsSize}");
                if (obsType != ObservationType.Vector)
                    StaticLogger.LogInfo($"[RL]   Visual size: {visualWidth}x{visualHeight}, {visualFrames} frame(s)");
                
                var response = await client.InitializeAsync(bossName, obsSize, actionSpaceShape, obsType, vectorObsSize, visualWidth, visualHeight, visualFrames, currentEncounter.RewardConfig, isInEval, stepInterval);
                
                if (response != null && response.initialized)
                {
                    clientInitialized = true;
                    StaticLogger.LogInfo($"[RL] Client initialized successfully. Checkpoint loaded: {response.checkpoint_loaded}");
                }
                else
                {
                    StaticLogger.LogError("[RL] Client initialization failed!");
                }
            }
            catch (Exception e)
            {
                StaticLogger.LogError($"[RL] Error initializing client: {e.Message}");
            }
            finally { connecting = false; }
        }

        // Keeps the fight frozen while the trainer is unreachable. The trainer drops
        // the interrupted fight's earlier steps, so play resumes as a new trajectory.
        private async Task<bool> ReconnectAsync(int generation, string reason)
        {
            StaticLogger.LogWarning($"[RL] Trainer connection lost ({reason}); reconnecting. Press P to stop.");
            hasPreviousStep = false;
            previousObservations = null;
            currentAction = new Action();
            float deadline = Time.realtimeSinceStartup + RECONNECT_TIMEOUT_SECONDS;
            while (generation == controlGeneration && Time.realtimeSinceStartup < deadline)
            {
                client.Disconnect();
                await InitializeClientAsync();
                if (generation != controlGeneration)
                {
                    // P was pressed while connecting: do not hold a worker slot.
                    clientInitialized = false;
                    client.Disconnect();
                    return false;
                }
                if (clientInitialized)
                {
                    lastStepTime = Time.fixedTime;
                    StaticLogger.LogInfo("[RL] Reconnected; training resumed");
                    return true;
                }
                await Task.Delay(2000);
            }
            return false;
        }

        /// <summary>Resets need a savestate, so the agent cannot start without one.</summary>
        private bool SelectSavestate()
        {
            saveStateResetsActive = encounterSaveState.TrySelect(currentEncounter, configSavestateFile.Value,
                EnvironmentInt("SILKSONGRL_SAVESTATE", configSavestate.Value));
            if (saveStateResetsActive)
                StaticLogger.LogInfo($"[RL] Resetting to \"{encounterSaveState.StateName}\" from {encounterSaveState.SourcePath}");
            else
                StaticLogger.LogError("[RL] Cannot start without a savestate to reset to. See the error above.");
            return saveStateResetsActive;
        }

        private void Arm(string why)
        {
            if (episodeManager == null)
            {
                StaticLogger.LogWarning("[RL] Cannot start yet: still loading. Try again from the title screen.");
                return;
            }
            if (!SelectSavestate()) return;
            isArmed = true;
            readySince = -1f;
            nextWaitingLog = Time.unscaledTime + WAITING_LOG_SECONDS;
            StaticLogger.LogInfo($"[RL] Armed ({why}); the agent starts once the game is ready.");
        }

        private void UpdateArming()
        {
            // A step or reconnect from before the last stop may still be unwinding.
            string notReady = connecting || isProcessingStep ? "still connecting to the trainer" : GameReadiness.NotReadyReason();
            if (notReady != null)
            {
                readySince = -1f;
                if (Time.unscaledTime >= nextWaitingLog)
                {
                    nextWaitingLog = Time.unscaledTime + WAITING_LOG_SECONDS;
                    StaticLogger.LogInfo($"[RL] Waiting to start: {notReady}.");
                }
                return;
            }
            if (readySince < 0f) readySince = Time.unscaledTime;
            if (Time.unscaledTime - readySince < READY_SECONDS) return;
            if (clientInitialized && client.IsConnected) StartTraining();
            else _ = ConnectForStartAsync();
        }

        private async Task ConnectForStartAsync()
        {
            StaticLogger.LogInfo("[RL] Connecting to the trainer...");
            client.Disconnect();
            await InitializeClientAsync();
            if (clientInitialized)
            {
                // P was pressed while connecting: do not hold a worker slot.
                if (!isArmed) { clientInitialized = false; client.Disconnect(); }
                return;
            }
            isArmed = false;
            StaticLogger.LogWarning("[RL] Trainer unavailable. Check that it is running, then press P again.");
        }

        private void Update()
        {
            trainingClock.MaintainPause();
            // Toggle control when pressing P
            if (Input.GetKeyDown(KeyCode.P))
            {
                if (isAgentControlEnabled) StopTraining("Stopped with P. Press P again to resume.");
                else if (isArmed)
                {
                    isArmed = false;
                    StaticLogger.LogInfo("[RL] Start cancelled with P.");
                }
                else Arm("P pressed");
            }
            if (isArmed) UpdateArming();
            
            // Toggle the screen capture test tool (and log resolution diagnostics) when pressing L
            if (Input.GetKeyDown(KeyCode.L))
            {
                var captureTest = GetComponent<ScreenCaptureTest>();
                if (captureTest != null) Destroy(captureTest);
                else
                {
                    gameObject.AddComponent<ScreenCaptureTest>().Initialize(currentEncounter?.GetScreenCapture());
                    ResolutionDiagnostics.LogResolutionInfo(StaticLogger);
                    ResolutionDiagnostics.CheckForPotentialIssues(StaticLogger);
                }
            }
        }

        private GUIStyle pingStyle;
        
        private void OnGUI()
        {
            if (client == null) return;
            
            if (pingStyle == null)
            {
                pingStyle = new GUIStyle(GUI.skin.label);
                pingStyle.normal.textColor = Color.white;
            }
            
            float ping = client.lastPingMs;
            string pingText = $"{ping:F0} ms";
            
            float padding = 10f;
            float width = 40f;
            float height = 25f;
            Rect rect = new Rect(Screen.width - width - padding, padding, width, height);
            
            GUI.color = Color.black;
            GUI.Label(new Rect(rect.x + 1, rect.y + 1, rect.width, rect.height), pingText, pingStyle);
            
            GUI.color = Color.white;
            GUI.Label(rect, pingText, pingStyle);
        }

        private void LateUpdate()
        {
            trainingClock.MaintainPause();
            // Vector workers must keep stepping even when their window is
            // occluded/minimized and Unity does not present a rendered frame.
            if (currentEncounter != null && currentEncounter.GetObservationType() == ObservationType.Vector)
                TickRL();
        }

        private void StartTraining()
        {
            float speed = configTrainingSpeed.Value;
            if (float.TryParse(Environment.GetEnvironmentVariable("SILKSONGRL_SPEED"),
                NumberStyles.Float, CultureInfo.InvariantCulture, out float requested)) speed = requested;
            if (float.IsNaN(speed) || float.IsInfinity(speed)) speed = 1f;
            controlGeneration++;
            isArmed = false;
            isAgentControlEnabled = true;
            winTime = float.NegativeInfinity;
            pendingDoneTransition = false;
            whoDied = -1;
            // Every run begins with a whole fight, wherever Hornet is now.
            episodeManager.StartWithReset(Boss);
            trainingClock.Start(isInEval ? 1f : speed);
            lastStepTime = Time.fixedTime;
            StaticLogger.LogInfo($"[RL] Agent enabled; target speed {(isInEval ? 1f : speed):F1}x, decision interval {stepInterval:F3}s");
        }

        private void StopTraining(string reason)
        {
            controlGeneration++;
            isAgentControlEnabled = false;
            clientInitialized = false;
            currentAction = new Action();
            hasPreviousStep = false;
            previousObservations = null;
            trainingClock.Stop();
            client.Disconnect();
            StaticLogger.LogWarning($"[RL] {reason}");
        }

        private IEnumerator DecisionLoop()
        {
            while (true)
            {
                yield return new WaitForEndOfFrame();
                if (currentEncounter != null && currentEncounter.GetObservationType() != ObservationType.Vector)
                    TickRL();
            }
        }

        private void TickRL()
        {

            if (!isAgentControlEnabled)
            {
                currentAction = new Action();
                return;
            }

            if (isProcessingStep || episodeManager == null) return;

            // Ensure currentAction is never null
            if (currentAction == null)
            {
                currentAction = new Action();
            }

            // Update episode state (death detection, etc.)
            var previousState = episodeManager.CurrentState;
            if (Time.fixedTime != lastEpisodeFixedTime)
            {
                episodeManager.UpdateEpisodeState(Hero, Boss, IsLoadingSaveState);
                lastEpisodeFixedTime = Time.fixedTime;
            }
            
            // If we just transitioned to a death state, mark that we need to store a done transition
            if (previousState == TrainingEpisodeManager.EpisodeState.Training && 
                (episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroDead || 
                 episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead ||
                 episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroStuck ||
                 episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.Interrupted))
            {
                pendingDoneTransition = true;
                // HeroDead or HeroStuck = hero died (0), BossDead = boss died (1)
                whoDied = episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead ? 1 :
                    episodeManager.CurrentState == TrainingEpisodeManager.EpisodeState.Interrupted ? 2 : 0;
                StaticLogger.LogInfo($"[RL] Episode ended - will store final transition with done=true");
                if (whoDied == 1) winTime = Time.unscaledTime;
            }

            // Store terminal evidence before F5 can replace the combatants.
            if (pendingDoneTransition)
            {
                if (!isInEval && hasPreviousStep) { _ = StepRLAsync(); return; }
                pendingDoneTransition = false;
                whoDied = -1;
            }

            if (Time.unscaledTime - winTime < WIN_PAUSE_SECONDS)
            {
                currentAction = new Action();
                return;
            }

            // Handle reset sequence if needed
            if (episodeManager.HandleResetSequence(Hero, Boss, IsLoadingSaveState))
            {
                return; // Skip normal step processing during reset
            }
            if (!episodeManager.HasLiveEncounter) return;

            // Step on a **frame independent** fixed time interval 
            if (!hasPreviousStep || Time.fixedTime - lastStepTime + 0.0001f >= stepInterval)
            {
                _ = StepRLAsync();
            }
        }

        private async Task StepRLAsync()
        {
            if (isProcessingStep) return;
            isProcessingStep = true;
            int generation = controlGeneration;
            trainingClock.Pause();
            try
            {
                if (!pendingDoneTransition && (Hero == null || Boss == null)) return;
                // DecisionLoop runs after rendering, so image and vector describe
                // the same boundary. Pausing prevents server latency entering it.
                if (Hero != null && Boss != null && !IsLoadingSaveState)
                    currentEncounter.GetScreenCapture()?.UpdateCache();
                float[] currentObservations;
                if (pendingDoneTransition)
                {
                    // After a savestate reload, Hero and Boss belong to the next fight.
                    currentObservations = Hero != null && Boss != null && Boss == previousBoss && !IsLoadingSaveState
                        ? currentEncounter.ExtractObservationArray(Hero, Boss) : null;
                    if (currentObservations == null) currentObservations = (float[])previousObservations.Clone();
                    if (whoDied == 0)
                    {
                        SetAll(currentObservations, currentEncounter.HeroHealthIndices, 0f);
                        if (terminalBossHp >= 0f)
                            SetAll(currentObservations, currentEncounter.BossHealthIndices,
                                Mathf.Clamp01(terminalBossHp / currentEncounter.GetMaxHP()));
                    }
                    if (whoDied == 1) SetAll(currentObservations, currentEncounter.BossHealthIndices, 0f);
                }
                else currentObservations = currentEncounter.ExtractObservationArray(Hero, Boss);
                if (currentObservations == null) throw new InvalidOperationException("Observation capture failed");

                bool done = pendingDoneTransition;
                TransitionRequest transition = null;
                if (!isInEval && hasPreviousStep)
                {
                    transition = new TransitionRequest {
                        reward = currentEncounter.CalculateReward(previousObservations, currentObservations, whoDied),
                        done = done, reward_components = currentEncounter.LastRewardComponents,
                        outcome = whoDied, outcome_reason = done ? episodeManager.OutcomeReason : "none"
                    };
                }
                Action action = null;
                // Await on Unity's synchronization context: apply actions and
                // resume the clock on the main thread, including error paths.
                // No previous step means the fight has just begun (or resumed after a reconnect).
                var response = await client.StepAsync(currentObservations, !hasPreviousStep, transition,
                    hasPreviousStep ? Mathf.Max(0f, Time.fixedTime - lastStepTime) : 0f);
                if (!done)
                {
                    if (response.action == null || response.action.Length != ActionManager.GetActionSpaceShape(CurrentActionSpaceType).Length)
                        throw new InvalidOperationException("Trainer returned an invalid action");
                    action = ActionManager.ArrayToAction(response.action, CurrentActionSpaceType);
                }
                if (generation != controlGeneration || !isAgentControlEnabled) return;
                if (done)
                {
                    previousObservations = null;
                            hasPreviousStep = pendingDoneTransition = false;
                    whoDied = -1;
                    currentAction = new Action();
                    return;
                }
                if (action == null) throw new InvalidOperationException("Trainer returned no action");
                currentAction = action;
                lastStepTime = Time.fixedTime;
                // Evaluation also uses this flag to preserve decision frequency.
                hasPreviousStep = true;
                previousObservations = currentObservations;
                previousBoss = Boss;
            }
            catch (Exception e)
            {
                bool reconnected = generation == controlGeneration && !client.IsConnected
                    && await ReconnectAsync(generation, e.Message);
                if (!reconnected && generation == controlGeneration) StopTraining($"Training stopped: {e.Message}");
            }
            finally
            {
                isProcessingStep = false;
                if (generation == controlGeneration && isAgentControlEnabled) trainingClock.Resume();
            }
        }

        private static void SetAll(float[] observation, int[] indices, float value)
        {
            foreach (int index in indices) observation[index] = value;
        }

        private void ResetRL()
        {
            // Terminal data has already been acknowledged before reset starts.
            currentAction = new Action();
            previousBoss = null;
            terminalBossHp = -1f;
            hasPreviousStep = false;
            previousObservations = null;
            lastStepTime = Time.fixedTime;
            trainingClock.Resume();
        }

        private static void CaptureTerminalBossHp()
        {
            if (instance != null && instance.terminalBossHp < 0f && Boss != null && !IsLoadingSaveState)
                instance.terminalBossHp = Mathf.Max(0, Boss.hp);
        }

        /// <summary>LethalDamagePatch cancelled a killing blow: the fight is lost.</summary>
        internal static void ObserveLethalDamage()
        {
            if (IsLoadingSaveState) return;
            CaptureTerminalBossHp();
            instance?.episodeManager?.ObserveHeroDeath();
        }

        [HarmonyPatch(typeof(HeroController), "Die")]
        public static class HeroController_Die_Patch
        {
            static void Prefix()
            {
                if (!isAgentControlEnabled) return;
                CaptureTerminalBossHp();
                instance?.episodeManager?.ObserveHeroDeath();
            }
        }

        [HarmonyPatch]
        public static class HealthManager_Die_Patch
        {
            static System.Collections.Generic.IEnumerable<System.Reflection.MethodBase> TargetMethods()
            {
                foreach (var method in AccessTools.GetDeclaredMethods(typeof(HealthManager)))
                    if (method.Name == "Die") yield return method;
            }
            static void Prefix(HealthManager __instance)
            {
                if (isAgentControlEnabled && !IsLoadingSaveState && __instance == Boss && __instance.hp <= 0)
                    instance?.episodeManager?.ObserveBossDeath();
            }
        }

        /// <summary>
        /// Harmony patch to automatically catch Hero spawns.
        /// </summary>
        [HarmonyPatch(typeof(HeroController), "Awake")]
        public static class HeroController_Awake_Patch
        {
            static void Postfix(HeroController __instance)
            {
                Hero = __instance;
                StaticLogger.LogInfo("[RL] Hero found and assigned (Harmony patch)");
            }
        }

        /// <summary>
        /// Harmony patch to automatically catch Boss spawns.
        /// </summary>
        [HarmonyPatch(typeof(HealthManager), "Awake")]
        public static class HealthManager_Awake_Patch
        {
            static void Postfix(HealthManager __instance)
            {
                // Only assign if we have an encounter configured and this matches
                if (currentEncounter != null && currentEncounter.IsEncounterMatch(__instance))
                {
                    Boss = __instance;
                    StaticLogger.LogInfo($"[RL] Boss locked: {__instance.name} (Harmony patch)");
                }
            }
        }
    }
}
