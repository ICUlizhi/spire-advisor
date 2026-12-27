using System;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Runs;

namespace SpireAdvisor.Game;

/// <summary>
/// Read-only postfix on RunManager.OnEnded so run outcomes (win/loss) appear explicitly in advisor.log.
/// Never mutates run state.
/// </summary>
public static class RunOutcomeLog
{
    public static void Install(Harmony h)
    {
        MethodInfo? ended = AccessTools.Method(typeof(RunManager), "OnEnded");
        if (ended == null)
        {
            Log.Warn("RunOutcomeLog skipped: RunManager.OnEnded not found");
            return;
        }
        h.Patch(ended, postfix: new HarmonyMethod(typeof(RunOutcomeLog), nameof(AfterOnEnded)));
    }

    private static void AfterOnEnded(bool isVictory)
    {
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            string ch = "";
            string mode = run != null ? run.GameMode.ToString() : "?";
            int asc = run != null ? run.AscensionLevel : -1;
            if (run != null && run.Players.Count > 0)
            {
                ch = run.Players[0].Character.Id.Entry;
            }
            Log.Info($"RUN_OUTCOME victory={isVictory} char={ch} mode={mode} asc={asc} floor={run?.ActFloor} totalFloor={run?.TotalFloor}");
        }
        catch (Exception e)
        {
            Log.Warn("RunOutcomeLog failed: " + e.Message);
        }
    }
}
