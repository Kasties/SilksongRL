using System;
using SilksongRL;

namespace UnityEngine
{
    public static class Time
    {
        public static float timeScale = 1f, maximumDeltaTime = 0.333f, fixedDeltaTime = 0.02f;
    }
    public static class QualitySettings { public static int vSyncCount = 1; }
    public static class Application { public static int targetFrameRate = 60; public static bool runInBackground; }
    public static class Mathf { public static float Clamp(float v, float min, float max) { return Math.Max(min, Math.Min(max, v)); } }
}

class TrainingClockTests
{
    static void Check(bool value, string message) { if (!value) throw new Exception(message); }
    static void Main()
    {
        var clock = new TrainingClock();
        clock.Start(4f);
        Check(UnityEngine.Time.timeScale == 4f, "Target speed not applied");
        Check(UnityEngine.Time.fixedDeltaTime == 0.02f, "Physics timestep changed");
        Check(UnityEngine.Time.maximumDeltaTime == 0.02f, "Long simulation frames not capped");
        Check(UnityEngine.Application.runInBackground, "Background workers would stall");
        clock.Pause();
        Check(UnityEngine.Time.timeScale == 0f && clock.Waiting, "Inference did not pause scaled time");
        UnityEngine.Time.timeScale = 1f;
        clock.MaintainPause();
        Check(UnityEngine.Time.timeScale == 0f, "Another timescale writer bypassed the pause");
        clock.Resume();
        Check(UnityEngine.Time.timeScale == 4f && !clock.Waiting, "Response did not resume simulation");
        clock.FastForward();
        Check(UnityEngine.Time.timeScale == 8f, "Entrance not fast-forwarded");
        clock.Resume();
        Check(UnityEngine.Time.timeScale == 4f, "Training speed not restored after the entrance");
        clock.Pause();
        clock.FastForward();
        Check(UnityEngine.Time.timeScale == 0f, "Fast-forward broke the inference pause");
        clock.Resume();
        clock.Start(8f); // starting twice must not replace the original settings
        clock.Pause();
        clock.Stop(); // also used for cancellation, disconnect and destruction
        clock.Resume(); // late network continuation must not restart a stopped game
        Check(UnityEngine.Time.timeScale == 1f, "Original speed not restored on failure");
        Check(UnityEngine.Time.maximumDeltaTime == 0.333f, "Original frame cap not restored");
        Check(UnityEngine.QualitySettings.vSyncCount == 1, "VSync not restored");
        Check(UnityEngine.Application.targetFrameRate == 60, "Frame rate not restored");
        Check(!UnityEngine.Application.runInBackground, "Background setting not restored");
        Console.WriteLine("Training clock: pause, resume, bounded timestep and failure restoration passed.");
    }
}
