using UnityEngine;

namespace SilksongRL
{
    // Keep the physics interval unchanged and cap each rendered frame's game
    // time to one physics tick. This prevents high timeScale from skipping many
    // combat/animation updates between observations. Actual speed is CPU-bound.
    public sealed class TrainingClock
    {
        private const float MAX_SPEED = 8f;
        public bool Active { get; private set; }
        public bool Waiting { get; private set; }
        private float originalScale, originalMaximumDelta, speed;
        private int originalVSync, originalFrameRate;
        private bool originalBackground;

        public void Start(float trainingSpeed)
        {
            if (Active) return;
            originalScale = Time.timeScale;
            originalMaximumDelta = Time.maximumDeltaTime;
            originalVSync = QualitySettings.vSyncCount;
            originalFrameRate = Application.targetFrameRate;
            originalBackground = Application.runInBackground;
            speed = Mathf.Clamp(trainingSpeed, 1f, MAX_SPEED);
            Active = true;
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
            Time.maximumDeltaTime = Time.fixedDeltaTime;
            Resume();
        }

        public void Pause()
        {
            if (!Active) return;
            Waiting = true;
            Time.timeScale = 0f;
        }

        public void Resume()
        {
            if (!Active) return;
            Waiting = false;
            Time.timeScale = speed;
        }

        // The boss's entrance has nothing to act on or learn from.
        public void FastForward()
        {
            if (Active && !Waiting) Time.timeScale = MAX_SPEED;
        }

        public void MaintainPause()
        {
            if (Active && Waiting) Time.timeScale = 0f;
        }

        public void Stop()
        {
            if (!Active) return;
            Active = Waiting = false;
            Time.timeScale = originalScale;
            Time.maximumDeltaTime = originalMaximumDelta;
            QualitySettings.vSyncCount = originalVSync;
            Application.targetFrameRate = originalFrameRate;
            Application.runInBackground = originalBackground;
        }
    }
}
