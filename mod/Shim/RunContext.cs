using System;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireHost.Driver;

// The members of the host's RunContext / EpisodeCounters that the encoder (HostSrc, unmodified) reads, implemented for
// the real client (both single-seat and 2-4P multiplayer co-op runs).

/// <summary>Public win history (obs O3, GLOBAL 44-48): the host counts CombatManager.CombatWon; see SpireAdvisor.Game.WinHistory.</summary>
public sealed class EpisodeCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;
}

public sealed class RunContext
{
    public RunContext(RunState run, EpisodeCounters counters)
    {
        Run = run;
        Counters = counters;
    }

    public RunState Run { get; }

    public RunManager RunManager => RunManager.Instance;

    public EpisodeCounters Counters { get; }

    /// <summary>Public draw-pile position knowledge maintained by read-only Harmony hooks (DrawKnowledgeTracker).</summary>
    public DrawPileKnowledge DrawKnowledge { get; } = new DrawPileKnowledge();

    public bool IntentPerformed(Creature enemy) => SpireAdvisor.Game.IntentTracker.IntentPerformed(enemy);

    /// <summary>Single seat: the local potion popup's view (RunContext.IsPotionQueued without a multi-seat run).</summary>
    public bool IsPotionQueued(PotionModel potion) => potion.IsQueued;

    /// <summary>
    /// Teammate screen kind for multi-seat GLOBAL 52-55. The advisor projects multi-seat frames to solo ego
    /// perspective on the server (zeroing SEAT_SCREEN0..3 / SEAT_STATUS0..3), so returning constant defaults avoids
    /// both NotSupportedException crashes and spurious frame-hash churn when teammates toggle screens or votes.
    /// </summary>
    public DecisionKind SeatScreen(int seat) => DecisionKind.None;

    /// <summary>Teammate public status bits for multi-seat GLOBAL 56-59 (zeroed during solo-weight projection).</summary>
    public int SeatStatusBits(int seat) => 0;
}
