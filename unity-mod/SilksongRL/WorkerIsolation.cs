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
        private static readonly MethodInfo getDebugPath = AccessTools.Method(typeof(WorkerIsolation), nameof(DebugPath));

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
            // Patching can trigger saves of the shared installation's settings; ignore them
            // until this worker's own are loaded (LoadSettings sets the flag again).
            AccessTools.Field(debugType, "settingsLoaded")?.SetValue(null, false);
            RedirectDebugPaths(harmony, debugType.Assembly);
            // DebugMod already read the shared installation's files when it started.
            AccessTools.Method(debugType, "LoadSettings")?.Invoke(null, null);
            AccessTools.Method(managerType, "LoadSavestateFiles")?.Invoke(null, null);
            Application.runInBackground = true;
            RLManager.StaticLogger?.LogInfo($"[RL] Worker save directory: {dataDirectory}");
        }

        private static void RegisterPath(Type type, string name, string path)
        {
            var field = type == null ? null : AccessTools.Field(type, name);
            if (field == null) throw new InvalidOperationException($"Unsupported DebugMod path: {name}");
            Directory.CreateDirectory(path);
            debugPaths[field] = path;
        }

        // These fields are readonly, so Mono compiles their value into the methods that
        // read them. Overwriting one frees the old string and leaves those methods with a
        // dangling pointer. Replace the reads instead, and never write to the fields.
        private static void RedirectDebugPaths(Harmony harmony, Assembly assembly)
        {
            var transpiler = new HarmonyMethod(typeof(WorkerIsolation), nameof(RedirectPathReads));
            var redirected = new HashSet<FieldInfo>();
            foreach (var type in AccessTools.GetTypesFromAssembly(assembly))
            {
                foreach (var method in AccessTools.GetDeclaredMethods(type))
                {
                    if (method.IsAbstract || method.ContainsGenericParameters || method.GetMethodBody() == null) continue;
                    bool reads = false;
                    foreach (var instruction in PatchProcessor.ReadMethodBody(method))
                    {
                        if (instruction.Key != OpCodes.Ldsfld || !(instruction.Value is FieldInfo field) ||
                            !debugPaths.ContainsKey(field)) continue;
                        redirected.Add(field);
                        reads = true;
                    }
                    if (reads) harmony.Patch(method, transpiler: transpiler);
                }
            }
            if (redirected.Count != debugPaths.Count)
                throw new InvalidOperationException("Could not redirect every DebugMod folder");
        }

        public static string DebugPath(string key)
        {
            foreach (var entry in debugPaths)
                if (entry.Key.Name == key) return entry.Value;
            throw new InvalidOperationException($"Unknown DebugMod path: {key}");
        }

        public static IEnumerable<CodeInstruction> RedirectPathReads(IEnumerable<CodeInstruction> instructions)
        {
            foreach (var instruction in instructions)
            {
                if (instruction.opcode == OpCodes.Ldsfld && instruction.operand is FieldInfo field && debugPaths.ContainsKey(field))
                {
                    // Edit in place to keep labels and exception blocks on the instruction.
                    instruction.opcode = OpCodes.Ldstr;
                    instruction.operand = field.Name;
                    yield return instruction;
                    yield return new CodeInstruction(OpCodes.Call, getDebugPath);
                }
                else yield return instruction;
            }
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
