using UnityEngine;

namespace SilksongRL
{
    [System.Serializable]
    public class RewardParameters
    {
        public float death = -100f, victory = 1500f;
        public float boss_damage = 20f, hero_damage = -15f;
        public float approach = 0.02f, low_position = -0.05f, far_distance = -0.05f;
        public float survival = 0.001f, distance_threshold = 15f, height_threshold;
        public bool penalize_low_position;
        public float hero_max_hp, boss_max_hp, min_x, max_x, min_y, max_y;
    }

    [System.Serializable]
    public class RewardComponents
    {
        public float terminal, boss_damage, hero_damage, approach, low_position, far_distance, survival;
        [Newtonsoft.Json.JsonIgnore]
        public float Total => terminal + boss_damage + hero_damage + approach + low_position + far_distance + survival;

        public static RewardComponents Calculate(float[] previous, float[] current, int whoDied,
            int vectorSize, RewardParameters p)
        {
            var r = new RewardComponents();
            if (whoDied == 2) return r; // Interrupted/reset, not a combat result.
            if (previous == null || current == null || previous.Length < vectorSize || current.Length < vectorSize)
                return r;
            if (whoDied == 0) { r.terminal = p.death; return r; }
            if (whoDied == 1) { r.terminal = p.victory; return r; }
            float heroLoss = previous[4] * p.hero_max_hp - current[4] * p.hero_max_hp;
            r.boss_damage = (previous[9] * p.boss_max_hp - current[9] * p.boss_max_hp) * p.boss_damage;
            r.hero_damage = heroLoss * p.hero_damage;
            var scale = new Vector2(p.max_x - p.min_x, p.max_y - p.min_y);
            float before = Vector2.Scale(new Vector2(previous[0] - previous[5], previous[1] - previous[6]), scale).magnitude;
            float after = Vector2.Scale(new Vector2(current[0] - current[5], current[1] - current[6]), scale).magnitude;
            if (heroLoss == 0) r.approach = (before - after) * p.approach;
            if (p.penalize_low_position && current[1] * scale.y + p.min_y < p.height_threshold)
                r.low_position = p.low_position;
            if (after > p.distance_threshold) r.far_distance = p.far_distance;
            r.survival = p.survival;
            return r;
        }
    }

    /// <summary>
    /// Observation types for different encounters.
    /// Tells Python how to process the observation array.
    /// </summary>
    public enum ObservationType
    {
        // Vector only: flat array of state values
        Vector,

        // Hybrid: [vector_obs | visual_obs] - split and process separately. Anything after the
        // visual part is only there for the reward.
        Hybrid,

        // Visual: sent like Hybrid, but the vector is only there for the reward. The policy sees
        // just the screen.
        Visual
    }

    /// <summary>
    /// Interface for boss encounter configurations.
    /// Each boss encounter implements this to define its specific behavior,
    /// observation space, action space, and reset mechanics.
    /// </summary>
    public interface IBossEncounter
    {
        /// <summary>
        /// Gets the human-readable name of this encounter.
        /// </summary>
        string GetEncounterName();

        /// <summary>
        /// The scene the fight takes place in, used to find your own DebugMod savestate of it.
        /// Null if unknown: the shipped savestate is used unless the Savestate setting names one.
        /// </summary>
        string ArenaScene { get; }

        /// <summary>
        /// Where Hornet's and the boss's health (0-1) sit in the observation. A fight's last
        /// observation gets the health it really ended on written there.
        /// </summary>
        int[] HeroHealthIndices { get; }
        int[] BossHealthIndices { get; }

        /// <summary>
        /// Gets the action space type for this encounter.
        /// Some bosses might require more actions to be beatable.
        /// </summary>
        ActionSpaceType GetActionSpaceType();

        /// <summary>
        /// Gets the observation type for this encounter.
        /// Vector = flat state values only.
        /// Hybrid = [vector_obs | visual_obs] for CNN processing.
        /// </summary>
        ObservationType GetObservationType();

        /// <summary>
        /// Gets the size of the vector portion of observations.
        /// For Vector type, this equals GetObservationSize().
        /// For Hybrid type, this is just the vector part (before visual data).
        /// </summary>
        int GetVectorObservationSize();

        /// <summary>
        /// Gets the visual observation dimensions, and how many of the latest frames the policy sees.
        /// Only the latest is sent: the server stacks them per game.
        /// Returns (0, 0, 0) for vector-only observations.
        /// </summary>
        (int width, int height, int frames) GetVisualObservationSize();

        /// <summary>
        /// Checks if the given HealthManager matches this encounter.
        /// </summary>
        bool IsEncounterMatch(HealthManager hm);

        /// <summary>
        /// Extracts observations from the current game state.
        /// This allows each encounter to define its own observation space
        /// (e.g., base observations, projectiles, summons, environmental hazards).
        /// </summary>
        float[] ExtractObservationArray(HeroController hero, HealthManager boss);

        /// <summary>
        /// Returns the size of the observation array for this encounter.
        /// Must match the length of the array returned by ExtractObservationArray().
        /// </summary>
        int GetObservationSize();

        /// <summary>
        /// Calculates the reward for the current transition.
        /// Each encounter can define its own reward function.
        /// </summary>
        float CalculateReward(float[] previousObservations, float[] currentObservations, int whoDied);
        RewardParameters RewardConfig { get; }
        RewardComponents LastRewardComponents { get; }

        /// <summary>
        /// Checks if the hero is stuck.
        /// Conditions are arena/boss specific.
        /// Might not be required for all encounters.
        /// </summary>
        bool IsHeroStuck(HeroController hero);

        /// <summary>
        /// Gets the screen capture instance for hybrid observations.
        /// Returns null for vector-only encounters.
        /// </summary>
        ScreenCapture GetScreenCapture();

        /// <summary>
        /// Gets the maximum HP of the boss.
        /// </summary>
        float GetMaxHP();

        /// <summary>
        /// Name of the savestate JSON this encounter resets to, found in the "savestates" folder
        /// next to SilksongRL.dll. Override with SavestateFile in BepInEx/config/silksongrl.cfg.
        ///
        /// These are SilksongRL's own savestates, kept separate from DebugMod's savestate slots.
        /// </summary>
        string GetSavestateFile();

        /// <summary>
        /// Called every frame of a reset once the savestate has loaded and the boss exists, until it
        /// returns true and the episode starts. Where the savestate drops the hero into the fight this
        /// is just true; a fight that has to be started is started here, and waited for.
        /// </summary>
        bool StartFight(HealthManager boss);
    }
}

