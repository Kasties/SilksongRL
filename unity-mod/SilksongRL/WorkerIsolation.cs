using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using UnityEngine;

namespace SilksongRL
{
    public static class WorkerIsolation
    {
        private static string dataDirectory;
        private static readonly Dictionary<FieldInfo, string> debugPaths = new Dictionary<FieldInfo, string>();

        public static void Install(Harmony harmony)
        {
            var configured = Environment.GetEnvironmentVariable("SILKSONGRL_DATA_DIR");
            if (string.IsNullOrWhiteSpace(configured)) return;
            if (!Path.IsPathRooted(configured)) throw new InvalidOperationException("Worker data directory must be absolute");
            dataDirectory = Path.GetFullPath(configured);
            Directory.CreateDirectory(dataDirectory);

            var platformType = AccessTools.TypeByName("Platform");
            var desktopAwake = AccessTools.Method(AccessTools.TypeByName("DesktopPlatform"), "Awake");
            var userData = AccessTools.PropertyGetter(platformType, "UserDataDirectory");
            if (desktopAwake == null || userData == null)
                throw new InvalidOperationException("Unsupported game save API");
            harmony.Patch(desktopAwake, transpiler: new HarmonyMethod(typeof(WorkerIsolation), nameof(RedirectSaveRoot)));
            harmony.Patch(userData, prefix: new HarmonyMethod(typeof(WorkerIsolation), nameof(UserDataPrefix)));

            var debugType = AccessTools.TypeByName("DebugMod.DebugMod");
            var managerType = AccessTools.TypeByName("DebugMod.SaveStates.SaveStateManager");
            string debugDirectory = Path.Combine(dataDirectory, "DebugModData");
            RegisterPath(debugType, "ModBaseDirectory", debugDirectory);
            RegisterPath(managerType, "saveStatesBaseDirectory", Path.Combine(debugDirectory, "Savestates 1.0"));
            RegisterPath(managerType, "packsBaseDirectory", Path.Combine(debugDirectory, "Savestate Packs"));
            RegisterPath(managerType, "backupsDirectory", Path.Combine(debugDirectory, "Savestate Backups"));
            AccessTools.Method(managerType, "LoadSavestateFiles")?.Invoke(null, null);
            Application.runInBackground = true;
            RLManager.StaticLogger?.LogInfo($"[RL] Worker save directory: {dataDirectory}");
        }

        private static void RegisterPath(Type type, string name, string path)
        {
            var field = type == null ? null : AccessTools.Field(type, name);
            if (field == null) throw new InvalidOperationException($"Unsupported DebugMod path: {name}");
            Directory.CreateDirectory(path);
            field.SetValue(null, path);
        }

        public static string SaveRoot() { return dataDirectory; }

        public static bool UserDataPrefix(ref string __result)
        {
            __result = dataDirectory;
            return false;
        }

        public static IEnumerable<CodeInstruction> RedirectSaveRoot(IEnumerable<CodeInstruction> instructions)
        {
            var original = AccessTools.PropertyGetter(typeof(Application), "persistentDataPath");
            var replacement = AccessTools.Method(typeof(WorkerIsolation), nameof(SaveRoot));
            foreach (var instruction in instructions)
            {
                if (instruction.Calls(original))
                {
                    instruction.opcode = OpCodes.Call;
                    instruction.operand = replacement;
                }
                yield return instruction;
            }
        }
    }
}
