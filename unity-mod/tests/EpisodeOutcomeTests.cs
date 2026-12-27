// Compile alongside the real TrainingEpisodeManager.cs; no game instance needed.
using System;
using SilksongRL;
using UnityEngine;

namespace UnityEngine
{
    public enum KeyCode { F5 }
    public static class Time { public static float unscaledTime; }
}
public class PlayerData { public int health = 10; }
public class HeroControllerStates { public bool dead; }
public class HeroController
{
    public PlayerData playerData = new PlayerData();
    public HeroControllerStates cState = new HeroControllerStates();
}
public class HealthManager
{
    public int hp = 250, id = 1;
    public int GetInstanceID() { return id; }
}
namespace SilksongRL
{
    public interface IBossEncounter { bool IsHeroStuck(HeroController hero); bool StartFight(HealthManager boss); }
    public class TestLogger { public void LogInfo(string message) {} public void LogWarning(string message) {} }
    public static class RLManager { public static TestLogger StaticLogger = new TestLogger(); }
}
class EpisodeOutcomeTests : IBossEncounter
{
    public bool IsHeroStuck(HeroController hero) { return false; }
    static bool fightStarted = true;
    public bool StartFight(HealthManager boss) { return fightStarted; }
    static void Check(bool value, string scenario)
    {
        if (!value) throw new Exception(scenario);
        Console.WriteLine("PASS: " + scenario);
    }
    static TrainingEpisodeManager Armed(HeroController hero, HealthManager boss)
    {
        var manager = new TrainingEpisodeManager(new EpisodeOutcomeTests());
        manager.UpdateEpisodeState(hero, boss);
        return manager;
    }
    static void Main()
    {
        var hero = new HeroController();
        var boss = new HealthManager();
        var manager = new TrainingEpisodeManager(new EpisodeOutcomeTests());
        manager.UpdateEpisodeState(hero, null);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Training, "missing boss at startup is not a win");
        manager.UpdateEpisodeState(hero, new HealthManager { hp = 0 });
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Training, "already-dead savestate is not a win");
        Check(!manager.HasLiveEncounter, "already-dead savestate cannot start training");

        manager = Armed(hero, boss);
        manager.UpdateEpisodeState(hero, null);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Interrupted, "boss disappearance interrupts the fight");

        manager = Armed(hero, boss);
        manager.ObserveHeroDeath();
        manager.UpdateEpisodeState(hero, null, loading: true);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroDead, "lethal damage followed by immediate savestate reload is a loss");

        manager = Armed(hero, boss);
        hero.playerData.health = 0;
        manager.UpdateEpisodeState(hero, null);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroDead, "hero death takes priority over missing boss");
        hero.playerData.health = 10;

        manager = Armed(hero, boss);
        hero.playerData.health = 5;
        manager.UpdateEpisodeState(hero, boss);
        hero.playerData.health = 10;
        manager.UpdateEpisodeState(hero, boss);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Training, "healing at full boss HP is not a death");

        manager = Armed(hero, boss);
        boss.hp = 0;
        manager.UpdateEpisodeState(hero, boss);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead, "live boss reaching zero HP is a win");
        int resets = 0;
        manager.OnRequestReset = () => { resets++; return true; };
        Time.unscaledTime = 0;
        manager.HandleResetSequence(hero, boss);
        Time.unscaledTime = 0.1f;
        manager.HandleResetSequence(hero, boss);
        Check(resets == 1, "reload is not requested again within the retry delay");
        Time.unscaledTime = 1;
        manager.HandleResetSequence(hero, boss, loading: true);
        Check(resets == 1, "reload is not requested while a savestate is loading");
        Check(manager.HandleResetSequence(hero, boss), "dead boss is not considered respawned");
        var nextBoss = new HealthManager { id = 2 };
        Check(!manager.HandleResetSequence(hero, nextBoss), "new live boss completes reset");
        manager.UpdateEpisodeState(hero, nextBoss);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Training, "reset clears terminal evidence");

        boss.hp = 250;
        manager = Armed(hero, boss);
        manager.ObserveBossDeath();
        manager.UpdateEpisodeState(hero, null);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.BossDead, "confirmed boss death survives object destruction");
        manager = Armed(hero, boss);
        manager.ObserveBossDeath();
        manager.ObserveHeroDeath();
        manager.UpdateEpisodeState(hero, boss);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.HeroDead, "simultaneous death is not a win");
        manager = Armed(hero, boss);
        manager.UpdateEpisodeState(hero, boss, loading: true);
        Check(manager.CurrentState == TrainingEpisodeManager.EpisodeState.Interrupted, "manual reload is not a combat result");

        // A run starts by loading the fight, even from beside a live boss
        Time.unscaledTime = 0;
        manager = new TrainingEpisodeManager(new EpisodeOutcomeTests());
        int loads = 0, waits = 0, completed = 0;
        string failure = null;
        bool accept = false;
        manager.OnRequestReset = () => { loads++; return accept; };
        manager.OnWaitingForFight = () => waits++;
        manager.OnResetComplete = () => completed++;
        manager.OnResetFailed = reason => failure = reason;
        manager.StartWithReset(boss);
        Check(manager.HandleResetSequence(hero, boss) && loads == 1, "a run starts by loading the savestate");
        Time.unscaledTime = 0.1f;
        manager.HandleResetSequence(hero, null);
        Time.unscaledTime = 0.3f;
        accept = true;
        Check(manager.HandleResetSequence(hero, boss) && loads == 2 && completed == 0, "a refused load is retried, not mistaken for a finished one");
        manager.HandleResetSequence(hero, null, loading: true);
        fightStarted = false;
        Time.unscaledTime = 5;
        Check(manager.HandleResetSequence(hero, nextBoss) && waits == 1 && loads == 2, "the reset waits for the boss's entrance without loading again");
        fightStarted = true;
        Check(!manager.HandleResetSequence(hero, nextBoss) && completed == 1, "the fight starts once the entrance is over");

        manager.StartWithReset(boss);
        loads = 0;
        manager.HandleResetSequence(hero, boss);
        for (int i = 0; i < 3; i++)
        {
            Time.unscaledTime += 16;
            manager.HandleResetSequence(hero, null);
        }
        Check(loads == 4 && failure == null, "a stalled load is retried three times");
        Time.unscaledTime += 16;
        manager.HandleResetSequence(hero, null);
        Check(failure != null && loads == 4, "a reset that keeps stalling stops the run");
    }
}
