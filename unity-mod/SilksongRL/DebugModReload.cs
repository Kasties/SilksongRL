using System;
using System.Reflection;

namespace SilksongRL
{
    // Use the same public quickslot loader as the physical F5 binding.
    public sealed class DebugModReload
    {
        private MethodInfo load, getQuickState, setQuickState, getFileState;
        private FieldInfo stateData, stateScene, stateName;
        private PropertyInfo loading, pageCount;
        private const int STATES_PER_PAGE = 10;
        private FieldInfo onDeath;
        private bool? originalOnDeath;

        private bool Resolve()
        {
            if (load != null) return true;
            Type bindings = null, states = null, state = null, debug = null;
            foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            {
                bindings = bindings ?? assembly.GetType("DebugMod.BindableFunctions");
                states = states ?? assembly.GetType("DebugMod.SaveStates.SaveStateManager");
                state = state ?? assembly.GetType("DebugMod.SaveStates.SaveState");
                debug = debug ?? assembly.GetType("DebugMod.DebugMod");
            }
            if (bindings == null || states == null || state == null || debug == null) return false;
            getQuickState = states.GetMethod("GetQuickState");
            setQuickState = states.GetMethod("SetQuickState");
            getFileState = states.GetMethod("GetFileState");
            pageCount = states.GetProperty("NumPages");
            stateData = state.GetField("data");
            stateScene = stateData?.FieldType.GetField("saveScene");
            stateName = stateData?.FieldType.GetField("saveStateIdentifier");
            loading = state.GetProperty("loadingSavestate");
            onDeath = debug.GetField("stateOnDeath");
            load = bindings.GetMethod("LoadState", Type.EmptyTypes);
            return load != null && getQuickState != null && loading != null && onDeath != null;
        }

        public bool IsLoading => Resolve() && loading.GetValue(null) != null;

        public bool HasQuickState()
        {
            if (!Resolve()) return false;
            var state = getQuickState.Invoke(null, null);
            return state != null && (bool)state.GetType().GetMethod("IsSet").Invoke(state, null);
        }

        // Copies a saved slot into the quickslot, as DebugMod's "Read" button does.
        // Index is page * 10 + slot; -1 picks the last slot saved in the given scene.
        public bool SelectQuickState(int index, string scene, out string description)
        {
            description = "DebugMod savestates are unavailable";
            if (!Resolve() || setQuickState == null || getFileState == null || pageCount == null ||
                stateScene == null || stateName == null) return false;
            int count = (int)pageCount.GetValue(null) * STATES_PER_PAGE;
            if (index < 0)
            {
                description = "No arena scene is known for this encounter";
                if (string.IsNullOrEmpty(scene)) return false;
                index = count - 1;
                while (index >= 0 && !(FileState(index) is object match &&
                    (string)stateScene.GetValue(stateData.GetValue(match)) == scene)) index--;
                description = $"No savestate found in {scene}";
                if (index < 0) return false;
            }
            var state = index < count ? FileState(index) : null;
            description = $"Savestate {index} is empty";
            if (state == null) return false;
            var data = stateData.GetValue(state);
            description = $"{index} '{stateName.GetValue(data)}' ({stateScene.GetValue(data)})";
            setQuickState.Invoke(null, new[] { state });
            return HasQuickState();
        }

        private object FileState(int index)
        {
            var state = getFileState.Invoke(null, new object[] { index / STATES_PER_PAGE, index % STATES_PER_PAGE });
            return state != null && (bool)state.GetType().GetMethod("IsSet").Invoke(state, null) ? state : null;
        }

        public bool EnableInstantDeathReload()
        {
            // DebugMod prevents lethal damage even when an unset quickslot cannot load.
            if (!HasQuickState()) return false;
            if (!originalOnDeath.HasValue) originalOnDeath = (bool)onDeath.GetValue(null);
            onDeath.SetValue(null, true);
            return true;
        }

        public void RestoreDeathReload()
        {
            if (!originalOnDeath.HasValue) return;
            onDeath.SetValue(null, originalOnDeath.Value);
            originalOnDeath = null;
        }

        public bool RequestReload()
        {
            if (IsLoading) return true;
            if (!HasQuickState()) return false;
            load.Invoke(null, null);
            // False means DebugMod refused for now (e.g. during a scene transition).
            return IsLoading;
        }
    }
}
