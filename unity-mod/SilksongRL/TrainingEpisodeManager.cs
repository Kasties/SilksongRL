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
        private bool resetStarted;
        private bool sawReset;
        private int endingBossId;
        private float nextResetAttempt;

        public System.Func<bool> OnRequestReset;
        public System.Action OnResetComplete;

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

        public bool HandleResetSequence(HeroController hero, HealthManager boss, bool loading = false)
        {
            if (CurrentState == EpisodeState.Training) return false;

            if (!resetStarted) 
            { 
                resetStarted = true; 
                nextResetAttempt = Time.unscaledTime; 
            }

            if (loading || boss == null || hero == null) 
            {
                sawReset = true;
            }

            if (loading) return true;

            // Clear cState.dead if hero health has been restored by savestate reload
            if (hero != null && hero.playerData.health > 0 && hero.cState.dead && sawReset)
            {
                hero.cState.dead = false;
            }

            bool ready = hero != null && boss != null && hero.playerData.health > 0 && !hero.cState.dead && boss.hp > 0;
            
            // Complete reset if ready and either instance ID changed or we saw a reload
            if (ready && (sawReset || (boss.GetInstanceID() != endingBossId)))
            {
                ResetEpisode();
                return false;
            }

            if (Time.unscaledTime >= nextResetAttempt)
            {
                nextResetAttempt = Time.unscaledTime + 0.25f;
                if (OnRequestReset != null)
                {
                    if (OnRequestReset.Invoke())
                    {
                        sawReset = true;
                        RLManager.StaticLogger?.LogInfo("[TrainingEpisodeManager] Quickslot reload started");
                    }
                }
                else
                {
                    RLManager.StaticLogger?.LogWarning("[TrainingEpisodeManager] OnRequestReset is not hooked!");
                }
            }

            return true;
        }

        public void ResetEpisode()
        {
            CurrentState = EpisodeState.Training;
            OutcomeReason = "none";
            armed = heroDeathObserved = bossDeathObserved = false;
            resetStarted = sawReset = false;
            consecutiveStuckSteps = 0;
            OnResetComplete?.Invoke();
        }
    }
}