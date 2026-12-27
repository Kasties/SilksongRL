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
    public interface IBossEncounter { bool IsHeroStuck(HeroController hero); }
    public class TestLogger { public void LogInfo(string message) {} public void LogWarning(string message) {} }
    public static class RLManager { public static TestLogger StaticLogger = new TestLogger(); }
}
class EpisodeOutcomeTests : IBossEncounter
{
    public bool IsHeroStuck(HeroController hero) { return false; }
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
    }
}
