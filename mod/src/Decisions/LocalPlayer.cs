using System.Collections.Generic;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;

namespace SpireAdvisor.Decisions;

/// <summary>
/// Resolves the local player and seat index for both single-player and multiplayer (2-4 player co-op) runs.
/// Falls back cleanly to Players[0] in solo runs with zero behavior change.
/// </summary>
public static class LocalPlayer
{
    public static bool IsMultiplayer(RunState? run) => run != null && run.Players.Count > 1;

    /// <summary>
    /// Returns the local player and their 0-based seat index in <see cref="RunState.Players"/>,
    /// or null (seat = -1) if the run is empty or local player identity is not yet synchronized.
    /// </summary>
    public static Player? Resolve(RunState? run, out int seat)
    {
        seat = -1;
        if (run == null)
        {
            return null;
        }
        IReadOnlyList<Player> players = run.Players;
        int n = players.Count;
        if (n == 0)
        {
            return null;
        }
        if (n == 1)
        {
            seat = 0;
            return players[0];
        }

        Player? me = null;
        try
        {
            me = LocalContext.GetMe(run);
        }
        catch
        {
            me = null;
        }
        if (me == null)
        {
            try
            {
                RunManager? rm = RunManager.Instance;
                if (rm != null)
                {
                    if (rm.NetService != null)
                    {
                        me = run.GetPlayer(rm.NetService.NetId);
                    }
                    me ??= rm.EventSynchronizer?.LocalPlayer;
                    me ??= rm.RestSiteSynchronizer?.LocalPlayer;
                    me ??= rm.RewardsSetSynchronizer?.LocalPlayer;
                    me ??= rm.TreasureRoomRelicSynchronizer?.LocalPlayer;
                }
            }
            catch
            {
                me = null;
            }
        }
        if (me == null)
        {
            return null;
        }
        for (int i = 0; i < n; i++)
        {
            if (ReferenceEquals(players[i], me))
            {
                seat = i;
                return me;
            }
        }
        ulong id = me.NetId;
        for (int i = 0; i < n; i++)
        {
            if (players[i].NetId == id)
            {
                seat = i;
                return players[i];
            }
        }
        return null;
    }

    /// <summary>Resolves the acting player of a Decision, falling back to the local player.</summary>
    public static Player? ForDecision(Decision? d, out int seat)
    {
        RunState? run = d?.Episode?.Run;
        if (run != null && d != null && d.ActingSeat >= 0 && d.ActingSeat < run.Players.Count)
        {
            seat = d.ActingSeat;
            return run.Players[seat];
        }
        return Resolve(run, out seat);
    }

    /// <summary>True when <paramref name="player"/> is the local player (or in single-player when NetId is unset).</summary>
    public static bool IsMe(Player? player)
    {
        if (player == null)
        {
            return false;
        }
        try
        {
            if (LocalContext.NetId.HasValue)
            {
                return LocalContext.IsMe(player);
            }
        }
        catch { }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || run.Players.Count <= 1)
        {
            return true;
        }
        Player? me = Resolve(run, out _);
        return me != null && (ReferenceEquals(me, player) || me.NetId == player.NetId);
    }

    public static bool IsMe(Creature? creature) => creature != null && creature.IsPlayer && IsMe(creature.Player);
}
