using HutongGames.PlayMaker;
using UnityEngine;

namespace SilksongRL
{
    /// <summary>
    /// Boss encounter configuration for Lace 2 with hybrid observations.
    /// Combines vector state (positions, velocities, HP, attack) with greyscale screen capture.
    /// 
    /// Observation layout: [vector_obs (N floats) | visual_obs (W*H floats)]
    /// Python side should split and route visual through CNN, vector through MLP.
    /// </summary>
    public class LaceSecondEncounter : IBossEncounter
    {
        private const float MIN_POS_X = 33f;
        private const float MAX_POS_X = 77f;
        private const float MIN_POS_Y = 96f;
        private const float MAX_POS_Y = 110f;
        private const float MAX_HERO_VELOCITY = 30f;
        private const float MAX_BOSS_VELOCITY = 70f;
        private const float MAX_HERO_HP = 10f;
        private const float MAX_BOSS_HP = 800f;
        private const string BOSS_NAME = "Lace Boss2 New";

        private int stuckPreviousHealth = 10;

        private const int VISUAL_WIDTH = 100;
        private const int VISUAL_HEIGHT = 100;
        private const int CROP_TOP = 200;
        private const int CROP_BOTTOM = 200;
        private const int CROP_LEFT = 0;
        private const int CROP_RIGHT = 0;

        public ScreenCapture ScreenCapture { get; } = new ScreenCapture(
            VISUAL_WIDTH,
            VISUAL_HEIGHT,
            CROP_TOP,
            CROP_BOTTOM,
            CROP_LEFT,
            CROP_RIGHT
        );

        private readonly int vectorObsSize = 17;

        public string GetEncounterName()
        {
            return BOSS_NAME;
        }

        public string ArenaScene => null;

        public ActionSpaceType GetActionSpaceType()
        {
            return ActionSpaceType.Extended;
        }

        public ObservationType GetObservationType()
        {
            return ObservationType.Hybrid;
        }

        public int GetVectorObservationSize()
        {
            return vectorObsSize;
        }

        public (int width, int height) GetVisualObservationSize()
        {
            return (VISUAL_WIDTH, VISUAL_HEIGHT);
        }

        public bool IsEncounterMatch(HealthManager hm)
        {
            return hm != null && hm.name == BOSS_NAME;
        }

        public float[] ExtractObservationArray(HeroController hero, HealthManager boss)
        {
            if (hero == null || boss == null)
                return null;

            float[] visualObs = ScreenCapture.GetCachedObservation();
            if (visualObs == null)
            {
                return null;
            }

            float[] vectorObs = ExtractVectorObservations(hero, boss);
            if (vectorObs == null)
                return null;

            float[] combined = new float[vectorObsSize + visualObs.Length];
            System.Array.Copy(vectorObs, 0, combined, 0, vectorObsSize);
            System.Array.Copy(visualObs, 0, combined, vectorObsSize, visualObs.Length);

            return combined;
        }

        private float[] ExtractVectorObservations(HeroController hero, HealthManager boss)
        {
            Vector2 heroPos = hero.transform.position;
            Rigidbody2D heroRb = hero.GetComponent<Rigidbody2D>();
            Vector2 heroVel = heroRb ? heroRb.velocity : Vector2.zero;
            int heroHealth = hero.playerData.health;

            Vector2 bossPos = boss.transform.position;
            Rigidbody2D bossRb = boss.GetComponent<Rigidbody2D>();
            Vector2 bossVel = bossRb ? bossRb.velocity : Vector2.zero;
            int bossHealth = boss.hp;

            float heroFacing = hero.cState.facingRight ? 1f : 0f;
            float heroDashing = hero.cState.dashing ? 1f : 0f;
            float heroSprinting = hero.cState.isSprinting ? 1f : 0f;
            float heroAttacking = hero.cState.attacking ? 1f : 0f;
            float heroJumping = hero.cState.jumping ? 1f : 0f;
            float heroRecoiling = hero.cState.recoiling ? 1f : 0f;
            float heroInvulnerable = hero.cState.Invulnerable ? 1f : 0f;

            float heroX = Mathf.Clamp01((heroPos.x - MIN_POS_X) / (MAX_POS_X - MIN_POS_X));
            float heroY = Mathf.Clamp01((heroPos.y - MIN_POS_Y) / (MAX_POS_Y - MIN_POS_Y));
            float bossX = Mathf.Clamp01((bossPos.x - MIN_POS_X) / (MAX_POS_X - MIN_POS_X));
            float bossY = Mathf.Clamp01((bossPos.y - MIN_POS_Y) / (MAX_POS_Y - MIN_POS_Y));

            float heroVelX = Mathf.Clamp01((heroVel.x + MAX_HERO_VELOCITY) / (2f * MAX_HERO_VELOCITY));
            float heroVelY = Mathf.Clamp01((heroVel.y + MAX_HERO_VELOCITY) / (2f * MAX_HERO_VELOCITY));
            float bossVelX = Mathf.Clamp01((bossVel.x + MAX_BOSS_VELOCITY) / (2f * MAX_BOSS_VELOCITY));
            float bossVelY = Mathf.Clamp01((bossVel.y + MAX_BOSS_VELOCITY) / (2f * MAX_BOSS_VELOCITY));

            float heroHP = Mathf.Clamp01(heroHealth / MAX_HERO_HP);
            float bossHP = Mathf.Clamp01(bossHealth / MAX_BOSS_HP);

            float[] vectorObs = new float[vectorObsSize];
            vectorObs[0] = heroX;
            vectorObs[1] = heroY;
            vectorObs[2] = heroVelX;
            vectorObs[3] = heroVelY;
            vectorObs[4] = heroHP;
            vectorObs[5] = bossX;
            vectorObs[6] = bossY;
            vectorObs[7] = bossVelX;
            vectorObs[8] = bossVelY;
            vectorObs[9] = bossHP;
            vectorObs[10] = heroFacing;
            vectorObs[11] = heroDashing;
            vectorObs[12] = heroSprinting;
            vectorObs[13] = heroAttacking;
            vectorObs[14] = heroJumping;
            vectorObs[15] = heroRecoiling;
            vectorObs[16] = heroInvulnerable;

            return vectorObs;
        }

        public int GetObservationSize()
        {
            return vectorObsSize + (VISUAL_WIDTH * VISUAL_HEIGHT);
        }

        /// <summary>
        /// Returns observation shape info for the Python side.
        /// </summary>
        public (int vectorSize, int visualWidth, int visualHeight) GetObservationShape()
        {
            return (vectorObsSize, VISUAL_WIDTH, VISUAL_HEIGHT);
        }

        public RewardParameters RewardConfig { get; } = new RewardParameters
        {
            hero_max_hp = MAX_HERO_HP, boss_max_hp = MAX_BOSS_HP,
            min_x = MIN_POS_X, max_x = MAX_POS_X, min_y = MIN_POS_Y, max_y = MAX_POS_Y,
            penalize_low_position = true, height_threshold = 100f
        };
        public RewardComponents LastRewardComponents { get; private set; } = new RewardComponents();

        public float CalculateReward(float[] previousObs, float[] currentObs, int whoDied)
        {
            LastRewardComponents = RewardComponents.Calculate(previousObs, currentObs, whoDied, vectorObsSize, RewardConfig);
            return LastRewardComponents.Total;
        }

        // If hornet has not taken damage for a certain number of steps
        // assume she is stuck
        public bool IsHeroStuck(HeroController hero)
        {
            int currentHealth = hero.playerData.health;
            
            if (currentHealth == stuckPreviousHealth)
            {
                return true;
            }

            stuckPreviousHealth = currentHealth;
            return false;
        }

        public ScreenCapture GetScreenCapture()
        {
            return ScreenCapture;
        }

        public float GetMaxHP()
        {
            return MAX_BOSS_HP;
        }
    }
}

