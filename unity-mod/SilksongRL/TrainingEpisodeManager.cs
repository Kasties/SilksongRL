using UnityEngine;

namespace SilksongRL
{
    // A missing object is an interrupted fight, never evidence of a victory.
    public class TrainingEpisodeManager
    {
        public enum EpisodeState 
        { 
            Training, 
            HeroDead, 
            BossDead, 
            HeroStuck, 
            Interrupted 
        }

        public EpisodeState CurrentState { get; private set; } = EpisodeState.Training;
        public string OutcomeReason { get; private set; } = "none";
        public bool HasLiveEncounter => armed;

        private readonly IBossEncounter encounter;
        private bool armed;
        private bool heroDeathObserved;
        private bool bossDeathObserved;
        private const int STUCK_STEP_THRESHOLD = 5000;
        private int consecutiveStuckSteps;
        private bool sawReset;
        private int endingBossId;

        // Real time, since training usually runs at a raised timescale
        private const float LOAD_RETRY_SECONDS = 0.25f;
        private const float RESET_TIMEOUT_SECONDS = 15f;
        // A load that stalls partway can go through when loaded again
        private const int MAX_RESET_RETRIES = 3;
        private bool resetStarted, loadStarted;
        private float nextResetAttempt, attemptStarted;
        private int resetRetries;

        public System.Func<bool> OnRequestReset;
        public System.Action OnResetComplete;
        public System.Action OnWaitingForFight;
        public System.Action<string> OnResetFailed;

        public TrainingEpisodeManager(IBossEncounter encounter) 
        { 
            this.encounter = encounter; 
        }

        public void ObserveHeroDeath()
        {
            if (armed && CurrentState == EpisodeState.Training)
            {
                heroDeathObserved = true;
            }
        }

        public void ObserveBossDeath()
        {
            if (armed && CurrentState == EpisodeState.Training)
            {
                bossDeathObserved = true;
            }
        }

        public void UpdateEpisodeState(HeroController hero, HealthManager boss, bool loading = false)
        {
            if (CurrentState != EpisodeState.Training) return;

            bool live = hero != null && boss != null && hero.playerData.health > 0 && boss.hp > 0 && !hero.cState.dead;
            if (!armed)
            {
                // Do not turn startup/menu/loading or an already-dead savestate into an episode.
                if (live && !loading)
                {
                    armed = true;
                }
                return;
            }

            if (heroDeathObserved || (hero != null && (hero.playerData.health <= 0 || hero.cState.dead)))
            {
                End(EpisodeState.HeroDead, "hero_lethal_damage", boss);
            }
            else if (bossDeathObserved)
            {
                End(EpisodeState.BossDead, "boss_lethal_damage", boss);
            }
            else if (loading)
            {
                End(EpisodeState.Interrupted, "savestate_reload", boss);
            }
            else if (boss != null && boss.hp <= 0)
            {
                End(EpisodeState.BossDead, "boss_zero_hp", boss);
            }
            else if (hero == null || boss == null)
            {
                End(EpisodeState.Interrupted, "combatant_missing", boss);
            }
            else if (encounter != null && encounter.IsHeroStuck(hero))
            {
                if (++consecutiveStuckSteps >= STUCK_STEP_THRESHOLD)
                {
                    End(EpisodeState.HeroStuck, "hero_stuck", boss);
                }
            }
            else
            {
                consecutiveStuckSteps = 0;
            }
        }

        private void End(EpisodeState state, string reason, HealthManager boss)
        {
            CurrentState = state;
            OutcomeReason = reason;
            endingBossId = boss != null ? boss.GetInstanceID() : 0;
            RLManager.StaticLogger?.LogInfo($"[TrainingEpisodeManager] Episode ended: {state} ({reason})");
        }

        /// <summary>Begin a run by loading the fight, wherever Hornet is now.</summary>
        public void StartWithReset(HealthManager boss)
        {
            ClearEpisode();
            End(EpisodeState.Interrupted, "run_started", boss);
        }

        public bool HandleResetSequence(HeroController hero, HealthManager boss, bool loading = false)
        {
            if (CurrentState == EpisodeState.Training) return false;

            float now = Time.unscaledTime;
            if (!resetStarted)
            {
                resetStarted = true;
                nextResetAttempt = attemptStarted = now;
            }

            if (loading || boss == null || hero == null)
            {
                sawReset = true;
            }

            if (loading && !loadStarted)
            {
                // Someone else's load (the player's, say). Ride it out rather than stack another on it.
                loadStarted = true;
                attemptStarted = now;
            }

            if (now - attemptStarted >= RESET_TIMEOUT_SECONDS)
            {
                string problem = !loadStarted ? "DebugMod refused to load the savestate" :
                    loading ? "the savestate load did not finish" :
                    boss == null ? "the boss did not appear; does the savestate drop Hornet into the encounter?" :
                    "the fight did not start";
                if (resetRetries >= MAX_RESET_RETRIES)
                {
                    OnResetFailed?.Invoke(problem);
                    return true;
                }
                resetRetries++;
                RLManager.StaticLogger?.LogWarning($"[TrainingEpisodeManager] Reset stalled: {problem}. Retrying ({resetRetries}/{MAX_RESET_RETRIES})");
                loadStarted = false;
                nextResetAttempt = attemptStarted = now;
            }

            if (loading) return true;

            // Clear cState.dead if hero health has been restored by savestate reload
            if (hero != null && hero.playerData.health > 0 && hero.cState.dead && sawReset)
            {
                hero.cState.dead = false;
            }

            bool ready = hero != null && boss != null && hero.playerData.health > 0 && !hero.cState.dead && boss.hp > 0;

            // Complete reset if ready and either instance ID changed or we saw a reload
            if (ready && (sawReset ? loadStarted : boss.GetInstanceID() != endingBossId))
            {
                if (!encounter.StartFight(boss))
                {
                    OnWaitingForFight?.Invoke();
                    return true;
                }
                ResetEpisode();
                return false;
            }

            if (!loadStarted && now >= nextResetAttempt)
            {
                nextResetAttempt = now + LOAD_RETRY_SECONDS;
                if (OnRequestReset != null && OnRequestReset.Invoke())
                {
                    loadStarted = sawReset = true;
                    attemptStarted = now;
                    RLManager.StaticLogger?.LogInfo("[TrainingEpisodeManager] Savestate load started");
                }
            }

            return true;
        }

        public void ResetEpisode()
        {
            ClearEpisode();
            OnResetComplete?.Invoke();
        }

        private void ClearEpisode()
        {
            CurrentState = EpisodeState.Training;
            OutcomeReason = "none";
            armed = heroDeathObserved = bossDeathObserved = false;
            resetStarted = loadStarted = sawReset = false;
            resetRetries = 0;
            consecutiveStuckSteps = 0;
        }
    }
}