using GlobalEnums;
using UnityEngine;

namespace SilksongRL
{
    // Takes an auto-started worker from the main menu into the boss fight:
    // continue a save slot, then load the encounter's savestate as the quickslot.
    // Each step runs once, and does nothing if the player got there first.
    public sealed class AutoLoader
    {
        private const float SETTLE_SECONDS = 1f;
        private const float RETRY_SECONDS = 1f;

        private readonly DebugModReload debugMod;
        private readonly string arenaScene;
        private readonly int saveSlot, savestate;
        private bool saveRequested, stateSelected, finished;
        private float readySince = -1f, nextReload;

        /// <param name="saveSlot">1-4, or 0 for the slot that was played last.</param>
        /// <param name="savestate">Page * 10 + slot, or -1 for the newest slot in the arena scene.</param>
        public AutoLoader(DebugModReload debugMod, string arenaScene, int saveSlot, int savestate)
        {
            this.debugMod = debugMod;
            this.arenaScene = arenaScene;
            this.saveSlot = saveSlot;
            this.savestate = savestate;
        }

        public void Tick(HeroController hero, HealthManager boss)
        {
            if (finished) return;
            var game = GameManager.UnsafeInstance;
            if (game == null) return;
            if (boss != null || (!stateSelected && debugMod.HasQuickState())) { finished = true; return; }

            if (hero == null)
            {
                if (!saveRequested && Settled(game.GameState == GameState.MAIN_MENU && game.IsMenuScene() &&
                    UIManager.instance.menuState == MainMenuState.MAIN_MENU)) ContinueSave();
                return;
            }

            if (!Settled(game.GameState == GameState.PLAYING && !game.IsInSceneTransition &&
                !hero.cState.transitioning && !debugMod.IsLoading)) return;
            if (!stateSelected)
            {
                if (!debugMod.SelectQuickState(savestate, arenaScene, out string description))
                {
                    Fail($"{description}. Load the fight by hand, or set Savestate in silksongrl.cfg");
                    return;
                }
                stateSelected = true;
                RLManager.StaticLogger?.LogInfo($"[AutoLoader] Loading savestate {description}");
            }
            if (Time.unscaledTime < nextReload) return;
            nextReload = Time.unscaledTime + RETRY_SECONDS;
            // DebugMod may refuse for a moment; the next tick tries again.
            if (debugMod.RequestReload()) finished = true;
        }

        private bool Settled(bool ready)
        {
            if (!ready) { readySince = -1f; return false; }
            if (readySince < 0f) readySince = Time.unscaledTime;
            return Time.unscaledTime - readySince >= SETTLE_SECONDS;
        }

        private void ContinueSave()
        {
            saveRequested = true;
            readySince = -1f;
            int slot = saveSlot > 0 ? saveSlot : Platform.Current.LocalSharedData.GetInt("lastProfileIndex", 0);
            if (slot < 1 || slot > 4)
            {
                Fail("No last-played save slot. Open one by hand, or set SaveSlot in silksongrl.cfg");
                return;
            }
            Platform.Current.IsSaveSlotInUse(slot, inUse =>
            {
                // Continuing an empty slot would leave the menu unusable.
                if (!inUse) { Fail($"Save slot {slot} is empty. Set SaveSlot in silksongrl.cfg"); return; }
                RLManager.StaticLogger?.LogInfo($"[AutoLoader] Continuing save slot {slot}");
                UIManager.instance.UIContinueGame(slot);
            });
        }

        private void Fail(string reason)
        {
            finished = true;
            RLManager.StaticLogger?.LogWarning($"[AutoLoader] {reason}");
        }
    }
}
