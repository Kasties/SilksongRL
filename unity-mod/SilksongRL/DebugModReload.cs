using System;
using System.Reflection;

namespace SilksongRL
{
    // Use the same public quickslot loader as the physical F5 binding.
    public sealed class DebugModReload
    {
        private MethodInfo load, getQuickState;
        private PropertyInfo loading;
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
