using System;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using SilksongRL;

class TelemetrySerializationTests
{
    static void Main(string[] args)
    {
        AppDomain.CurrentDomain.AssemblyResolve += (sender, request) =>
        {
            var name = new AssemblyName(request.Name).Name;
            var path = name == "SilksongRL" ? args[0] : Path.Combine(args[1], name + ".dll");
            return File.Exists(path) ? Assembly.LoadFrom(path) : null;
        };
        Verify();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Verify()
    {
        var init = new InitRequest { boss_name = "Lace Boss1", reward_parameters = new RewardParameters() };
        var initJson = JObject.Parse(JsonConvert.SerializeObject(init));
        if ((int)initJson["outcome_version"] != 2 || (float)initJson["reward_parameters"]["victory"] != new RewardParameters().victory)
            throw new Exception("Missing outcome version or nested reward parameters");
        var transition = new TransitionRequest
        {
            done = true, outcome = 0, outcome_reason = "hero_lethal_damage", reward = -100,
            reward_components = new RewardComponents { terminal = -100 }
        };
        var json = JObject.Parse(JsonConvert.SerializeObject(transition));
        if ((float)json["reward_components"]["terminal"] != -100 || json["reward_components"]["Total"] != null)
            throw new Exception("Reward components were omitted or Total was counted twice");
        if ((int)json["outcome"] != 0 || (string)json["outcome_reason"] != "hero_lethal_damage")
            throw new Exception("Outcome was not serialized");
        // Decode the printed STEP with ParallelRLSocketServer.parse_step to check the Python side
        byte[] step = SocketClient.EncodeStep(7, true, 0.5f, transition, new[] { 0.25f, 1f });
        int length = BitConverter.ToInt32(step, 9);
        if (BitConverter.ToInt32(step, 0) != 7 || step[4] != 1 || BitConverter.ToSingle(step, 5) != 0.5f ||
            step.Length != 13 + length + 8 || BitConverter.ToSingle(step, 13 + length) != 0.25f)
            throw new Exception("Step was not encoded as the trainer reads it");
        Console.WriteLine("STEP " + Convert.ToBase64String(step));
        Console.WriteLine("PASS: actual mod DTOs serialize reward parameters, components, version and outcome reason");
    }
}
