using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace SpireAdvisor.Decisions;

public enum ScanState
{
    /// <summary>No run, game over, main menu.</summary>
    NoRun,

    /// <summary>A run with more than one player: not supported.</summary>
    Multiplayer,

    /// <summary>The game is busy (animation, enemy turn, room change, an action executing): no decision point.</summary>
    Busy,

    /// <summary>A decision point the host would advance without asking the policy (one action, or a gold reward).</summary>
    Auto,

    /// <summary>A decision point the policy is asked at.</summary>
    Ask,
}

public sealed class ScanResult
{
    public ScanState State;
    public string Note = "";
    public Decision Decision = null!;

    /// <summary>Auto: the index of the action the host applies.</summary>
    public int AutoIndex = -1;

    public CardSelectBuilder? Selection;

    /// <summary>Auto: a click the real UI needs and the host does not have (it is not counted as a host auto step).</summary>
    public bool UiOnly;

    /// <summary>Map peek: player pressed M to view the map while an uncompleted room/reward UI sits underneath.</summary>
    public bool MapPeek;
}

/// <summary>
/// Finds the decision point the real client is at and builds the host's Decision for it (single seat), in the host's
/// priority order (DRIVER-API.md 5.2): an open selection prompt first, then the map, the reward screen, the combat,
/// the room. The central rules of RunDriver.Ask are applied (frame extensions, abandon filter, canonical sort, auto
/// gold, auto single). Main thread only.
/// </summary>
public sealed class Scanner
{
    private readonly Decision _d = new Decision();
    private readonly MapContext _map = new MapContext();
    private readonly CombatContext _combat = new CombatContext();
    private readonly RewardContext _reward = new RewardContext();
    private readonly CardRewardContext _cardReward = new CardRewardContext();
    private readonly List<CardRewardAlternative> _exposed = new List<CardRewardAlternative>(4);
    private readonly ShopContext _shop = new ShopContext();
    private readonly RestContext _rest = new RestContext();
    private readonly TreasureContext _treasure = new TreasureContext();
    private readonly EventContext _event = new EventContext();
    private readonly CrystalContext _crystal = new CrystalContext();
    private readonly BundleContext _bundle = new BundleContext();
    private readonly ConfirmContext _confirm = new ConfirmContext();
    private readonly ScanResult _result = new ScanResult();
    private readonly SpireAdvisor.Advisor.FrameSource _frames;

    private CardSelectBuilder? _selection;
    private SelectionPrompt? _missingSelectionScreen;
    private RunState? _run;

    public RunContext? Context { get; private set; }

    public readonly EpisodeCounters Counters = new EpisodeCounters();

    /// <summary>Changes whenever a new run is attached (the frame header's episode id).</summary>
    public int Episode { get; private set; }

    public Scanner(SpireAdvisor.Advisor.FrameSource frames)
    {
        _frames = frames;
        _result.Decision = _d;
    }

    private static readonly Dictionary<Type, bool> s_modifiesGoldCache = new Dictionary<Type, bool>();

    private static bool RelicModifiesGoldGained(RelicModel relic)
    {
        Type t = relic.GetType();
        if (s_modifiesGoldCache.TryGetValue(t, out bool cached))
        {
            return cached;
        }
        System.Reflection.MethodInfo? m1 = t.GetMethod(nameof(AbstractModel.ModifyGoldGained));
        System.Reflection.MethodInfo? m2 = t.GetMethod(nameof(AbstractModel.AfterGoldGained));
        bool modifies = (m1 != null && m1.DeclaringType != typeof(AbstractModel) && m1.DeclaringType != typeof(RelicModel))
            || (m2 != null && m2.DeclaringType != typeof(AbstractModel) && m2.DeclaringType != typeof(RelicModel));
        s_modifiesGoldCache[t] = modifies;
        return modifies;
    }

    private bool DeferAutoGoldFor(Decision d)
    {
        if (d.Kind != DecisionKind.Reward)
        {
            return false;
        }
        // Issue #5: if acting player owns Ectoplasm (blocks all gold gain), no need to defer AutoGold.
        RunState? run = d.Episode?.Run;
        if (run != null && d.ActingSeat >= 0 && d.ActingSeat < run.Players.Count)
        {
            IReadOnlyList<RelicModel> rels = run.Players[d.ActingSeat].Relics;
            for (int r = 0; r < rels.Count; r++)
            {
                if (string.Equals(rels[r].Id.Entry, "ECTOPLASM", StringComparison.OrdinalIgnoreCase))
                {
                    return false;
                }
            }
        }
        List<LegalAction> actions = d.Actions;
        for (int i = 0; i < actions.Count; i++)
        {
            GameRef src = actions[i].Source;
            if (src.Kind == RefKind.Reward && src.Reward is RelicReward rr && rr.Relic != null && RelicModifiesGoldGained(rr.Relic))
            {
                return true;
            }
        }
        return false;
    }

    public RunContext? EnsureRunContext(bool fromHook = false)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return null;
        }
        if (!ReferenceEquals(run, _run))
        {
            _run = run;
            Context = new RunContext(run, Counters);
            Episode++;
            _selection = null;
            SelectionCapture.PruneForRun(run);
            AsyncActivityTracker.Clear();
            if (!fromHook)
            {
                DrawKnowledgeTracker.ResetTransientState();
            }
        }
        return Context;
    }

    public ScanResult Scan()
    {
        ScanResult r = _result;
        r.AutoIndex = -1;
        r.Selection = null;
        r.UiOnly = false;
        r.MapPeek = false;
        r.Note = "";
        RunManager rm = RunManager.Instance;
        RunState? run = rm.DebugOnlyGetState();
        if (run == null || NRun.Instance == null)
        {
            if (run == null)
            {
                _run = null;
                Context = null;
                _selection = null;
                SelectionCapture.PruneForRun(null);
                AsyncActivityTracker.Clear();
                DrawKnowledgeTracker.ResetTransientState();
            }
            else
            {
                EnsureRunContext();
            }
            r.State = ScanState.NoRun;
            return r;
        }
        EnsureRunContext();
        if (rm.HasRunEnded || NOverlayStack.Instance?.Peek() is NGameOverScreen)
        {
            r.State = ScanState.NoRun;
            r.Note = "game over";
            return r;
        }
        if (run.IsGameOver)
        {
            // Guard against transient HP==0 frames during Fairy in a Bottle / Lizard Tail revivals.
            r.State = ScanState.Busy;
            r.Note = "reviving";
            return r;
        }
        Player? me = LocalPlayer.Resolve(run, out int mySeat);
        if (me == null || mySeat < 0)
        {
            r.State = ScanState.Busy;
            r.Note = "connecting";
            return r;
        }
        bool isMp = run.Players.Count > 1;
        r.State = ScanState.Busy;
        if (rm.IsChangingRooms || (NMapScreen.Instance?.IsTraveling ?? false))
        {
            r.Note = "room change";
            return r;
        }
        // ActChangeSynchronizer.IsWaitingForOtherPlayers() only checks whether any OTHER seat is not ready yet
        // (without checking the local seat), so it returns true throughout an entire multiplayer run!
        // Check _readyPlayers[mySeat] directly: only wait after the LOCAL player has already pressed Boss Proceed.
        if (isMp && rm.ActChangeSynchronizer?._readyPlayers is { } actReady && mySeat < actReady.Count && actReady[mySeat])
        {
            r.Note = "waiting next act";
            return r;
        }
        bool built;
        var openModal = NModalContainer.Instance?.OpenModal;
        if (openModal != null)
        {
            if (openModal is NAbandonRunConfirmPopup abandon
                && GodotObject.IsInstanceValid(abandon)
                && abandon._mainMenuNode == null
                && abandon._verticalPopup != null
                && GodotObject.IsInstanceValid(abandon._verticalPopup)
                && NCapstoneContainer.Instance?.InUse != true
                && !rm.IsPaused)
            {
                WinHistory.Fill(run, Counters);
                EventModel? activeEvent = run.CurrentRoom is EventRoom ? rm.EventSynchronizer?.GetEventForPlayer(me) : null;
                _confirm.Key = ConfirmKeys.AbandonRun;
                _confirm.SourceModel = activeEvent;
                _d.Reset(DecisionKind.Confirm, null, actingSeat: mySeat, context: _confirm);
                _d.Add(Verb.ChooseOption, mySeat, GameRef.OfConfirm(false));
                _d.Add(Verb.ChooseOption, mySeat, GameRef.OfConfirm(true), flags: ActionFlags.Abandon);
                built = true;
            }
            else
            {
                r.Note = "popup";
                return r;
            }
        }
        else
        {
            if (NCapstoneContainer.Instance?.InUse == true || rm.IsPaused)
            {
                r.Note = "paused";
                return r;
            }
            WinHistory.Fill(run, Counters);
            built = BuildDecision(rm, run, me, mySeat, isMp, r);
        }
        if (!built)
        {
            return r;
        }
        Decision d = _d;
        d.Episode = Context!;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, me, d, mySeat);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0)
        {
            r.Note = "no legal action";
            return r;
        }
        if (!DeferAutoGoldFor(d))
        {
            for (int i = 0; i < d.Actions.Count; i++)
            {
                if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
                {
                    r.State = ScanState.Auto;
                    r.AutoIndex = i;
                    return r;
                }
            }
        }
        if (d.Actions.Count == 1)
        {
            r.State = ScanState.Auto;
            r.AutoIndex = 0;
            r.UiOnly |= d.Kind == DecisionKind.CardSelect && _selection != null && _selection.UiConfirmOnly;
            r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
            return r;
        }
        r.State = ScanState.Ask;
        r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
        return r;
    }

    private static bool Quiet(RunManager rm, Player me, bool isMp)
    {
        if (rm.ActionExecutor.IsPaused || rm.ActionExecutor.IsRunning || rm.ActionExecutor.CurrentlyRunningAction != null)
        {
            return false;
        }
        if (rm.ActionQueueSet.IsEmpty)
        {
            return true;
        }
        return isMp && CombatDecision.IsOnlyRemotePaused(rm.ActionQueueSet, me);
    }

    private bool BuildDecision(RunManager rm, RunState run, Player me, int mySeat, bool isMp, ScanResult r)
    {
        IOverlayScreen? top = NOverlayStack.Instance?.Peek();

        // P1: a selection prompt the game is waiting for (CARD_SELECT), or a nested selection screen.
        SelectionPrompt? prompt = SelectionCapture.TopFor(me);
        if (prompt != null)
        {
            IReadOnlyCollection<CardModel>? selected = OpenSelection(prompt, top);
            if (selected == null)
            {
                bool visibleRoomUi = top is NRewardsScreen
                    || NMapScreen.Instance is { IsOpen: true, IsTravelEnabled: true }
                    || (run.CurrentRoom is RestSiteRoom && NRun.Instance?.RestSiteRoom != null);
                if (!visibleRoomUi)
                {
                    r.Note = "selection screen opening";
                    return false;
                }
                if (!ReferenceEquals(_missingSelectionScreen, prompt))
                {
                    _missingSelectionScreen = prompt;
                    Log.Warn($"selection prompt {prompt} has no matching screen (top={top?.GetType().Name ?? "room"}); using visible room UI");
                }
                prompt = null;
            }
        }
        if (prompt != null)
        {
            _missingSelectionScreen = null;
            IReadOnlyCollection<CardModel> selected = OpenSelection(prompt, top)!;
            if (prompt.Kind == CardSelectKind.ChooseACard && top is NChooseACardSelectionScreen choose)
            {
                ulong nowTicks = Time.GetTicksMsec();
                if (choose._screenComplete || choose._openedTicks == 0 || nowTicks < choose._openedTicks || nowTicks - choose._openedTicks <= 350)
                {
                    r.Note = "card select";
                    return false;
                }
            }
            if (_selection == null || !ReferenceEquals(_selection.Prompt, prompt))
            {
                _selection = new CardSelectBuilder(prompt, Context!, _frames.ClassProvider, mySeat);
            }
            _selection.Build(_d, selected, mySeat);
            return true;
        }
        _selection = null;
        switch (top)
        {
            case NCardRewardSelectionScreen crs:
                return CardRewardDecision(crs, top, mySeat, r);
            case NChooseABundleSelectionScreen bs:
                if (bs._completionSource == null || bs._completionSource.Task.IsCompleted || !Quiet(rm, me, isMp))
                {
                    r.Note = "bundle";
                    return false;
                }
                RoomDecisions.Bundle(me, bs._bundles, bs._canSkip, _bundle, _d, mySeat);
                return true;
            case NCrystalSphereScreen cs when cs._entity.DivinationCount > 0:
                if (!Quiet(rm, me, isMp))
                {
                    r.Note = "crystal sphere";
                    return false;
                }
                RoomDecisions.Crystal(cs._entity, _crystal, _d, mySeat);
                return true;
        }

        // the map (it opens on top of a finished terminal reward screen, or when player presses M to peek)
        NMapScreen? map = NMapScreen.Instance;
        if (map != null && map.IsOpen && map.IsTravelEnabled)
        {
            if (!Quiet(rm, me, isMp))
            {
                r.Note = "busy";
                return false;
            }
            r.MapPeek = top is NRewardsScreen mapRw && !rm.RewardsSetSynchronizer.IsRewardsSetCompleted(mapRw._rewardsSet);
            if (isMp && rm.MapSelectionSynchronizer is { } mapSync)
            {
                MapVote? myVote = null;
                try
                {
                    if (mapSync._votes is { } mapVotes && mySeat < mapVotes.Count)
                    {
                        myVote = mapSync.GetVote(me);
                    }
                }
                catch { }
                if (myVote.HasValue && myVote.Value.mapGenerationCount == mapSync.MapGenerationCount)
                {
                    r.Note = "waiting map votes";
                    return false;
                }
            }
            return RoomDecisions.Map(run, _map, _d, mySeat, rm.MapSelectionSynchronizer);
        }

        if (top is NRewardsScreen rw)
        {
            RewardsSet set = rw._rewardsSet;
            if (set == null || !ReferenceEquals(set.Player, me))
            {
                r.Note = "rewards";
                return false;
            }
            bool completed = rm.RewardsSetSynchronizer?.IsRewardsSetCompleted(set) == true;
            if ((completed && !rw._isTerminal) || !Quiet(rm, me, isMp) || AsyncActivityTracker.HasPendingRewardInSet(set))
            {
                r.Note = "rewards";
                return false;
            }
            _reward.Set = set;
            _reward.Terminal = rw._isTerminal;
            RoomDecisions.Reward(run, set, _reward, _d, mySeat);
            return true;
        }

        // Unknown overlay screen (or finished Crystal Sphere still animating before Proceed enables):
        // do NOT fall through to P2/P3 behind the overlay.
        if (top is NCrystalSphereScreen csDone)
        {
            if (csDone._proceedButton == null || !GodotObject.IsInstanceValid(csDone._proceedButton) || !csDone._proceedButton.IsEnabled)
            {
                r.Note = "crystal sphere";
                return false;
            }
        }
        else if (top != null)
        {
            r.Note = "overlay";
            return false;
        }

        // P2: combat
        CombatManager cm = CombatManager.Instance;
        if (cm.IsInProgress)
        {
            NotReady why = CombatDecision.Enumerate(cm, rm, me, mySeat, _combat, _d.Reset(DecisionKind.Combat, null, actingSeat: mySeat, context: _combat));
            if (why != NotReady.Ready)
            {
                r.Note = why.ToString();
                return false;
            }
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && hand.IsInCardSelection)
            {
                r.Note = "hand selection";
                return false;
            }
            return true;
        }

        // P3: the room
        if (!Quiet(rm, me, isMp))
        {
            r.Note = "busy";
            return false;
        }
        NRun nrun = NRun.Instance!;
        NEventRoom? ev = nrun.EventRoom;
        if (ev != null && run.CurrentRoom is EventRoom)
        {
            EventSynchronizer? evSync = rm.EventSynchronizer;
            EventModel? model = null;
            try
            {
                model = evSync?.GetEventForPlayer(me);
            }
            catch { }
            if (model == null)
            {
                r.Note = "event loading";
                return false;
            }
            bool sharedEvent = isMp && evSync?._canonicalEvent != null && evSync._canonicalEvent.IsShared;
            if ((!isMp || sharedEvent) && evSync?._pendingOptionTasks != null && evSync._pendingOptionTasks.Exists(t => !t.IsCompleted))
            {
                r.Note = "event option running";
                return false;
            }
            if (sharedEvent && !model.IsFinished
                && evSync!._playerVotes is { } evVotes && mySeat < evVotes.Count && evVotes[mySeat].HasValue)
            {
                r.Note = "waiting event votes";
                return false;
            }
            if (model is FakeMerchant fm && !fm.StartedFight)
            {
                if (fm.Inventory == null || fm.Inventory._purchaseInFlight)
                {
                    r.Note = "fake merchant";
                    return false;
                }
                RoomDecisions.FakeMerchantShop(fm, _shop, _d, mySeat);
                return true;
            }
            if (ev.CustomEventNode == null && ev.Layout != null)
            {
                if (!ev.Layout.OptionButtons.Any())
                {
                    r.Note = "event loading";
                    return false;
                }
                if (isMp && !sharedEvent)
                {
                    bool ancientDialogue = ev.Layout is NAncientEventLayout anc
                        && anc._dialogueHitbox is NClickableControl hit
                        && GodotObject.IsInstanceValid(hit) && hit.Visible && hit.IsEnabled;
                    bool anyButtonEnabled = ev.Layout.OptionButtons.Any(b =>
                        GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.IsVisibleInTree() && b.IsEnabled);
                    if (!ancientDialogue && !anyButtonEnabled)
                    {
                        r.Note = "event option running";
                        return false;
                    }
                }
            }
            return RoomDecisions.Event(model, me, _event, _d, mySeat, run, rm.EventSynchronizer);
        }
        NRestSiteRoom? rest = nrun.RestSiteRoom;
        if (rest != null && run.CurrentRoom is RestSiteRoom)
        {
            if (rest._roomExiting)
            {
                r.Note = "rest";
                return false;
            }
            List<NRestSiteButton> restButtons = Assist.FindAll<NRestSiteButton>(rest);
            if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b._executingOption))
            {
                r.Note = "rest";
                return false;
            }
            bool proceedEnabled = rest.ProceedButton != null && GodotObject.IsInstanceValid(rest.ProceedButton) && rest.ProceedButton.IsEnabled;
            if (!RoomDecisions.Rest(run, me, _rest, _d, mySeat, proceedEnabled))
            {
                r.Note = "rest";
                return false;
            }
            bool anyEnabled = false;
            for (int i = 0; i < _d.Actions.Count; i++)
            {
                LegalAction act = _d.Actions[i];
                if (act.Verb == Verb.Proceed)
                {
                    if (proceedEnabled)
                    {
                        anyEnabled = true;
                        break;
                    }
                }
                else if (act.Verb == Verb.ChooseOption)
                {
                    if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.IsEnabled && ReferenceEquals(b.Option, act.Source.RestOption)))
                    {
                        anyEnabled = true;
                        break;
                    }
                }
            }
            if (!anyEnabled)
            {
                r.Note = "rest";
                return false;
            }
            return true;
        }
        NMerchantRoom? merchant = nrun.MerchantRoom;
        if (merchant != null && run.CurrentRoom is MerchantRoom)
        {
            MerchantInventory? inv = null;
            try
            {
                if (rm.MerchantSynchronizer is { } merchSync && merchSync._inventories is { } invs && mySeat < invs.Count)
                {
                    inv = merchSync.GetInventoryFor(me);
                }
            }
            catch { }
            if (inv == null)
            {
                r.Note = "shop loading";
                return false;
            }
            string? wait = RoomDecisions.Shop(me, run, inv, _shop, _d, mySeat);
            if (wait != null)
            {
                r.Note = wait;
                return false;
            }
            return true;
        }
        NTreasureRoom? treasure = nrun.TreasureRoom;
        if (treasure != null && run.CurrentRoom is TreasureRoom troom)
        {
            return TreasureDecision(rm, run, me, mySeat, isMp, treasure, troom, r);
        }
        r.Note = "no decision";
        return false;
    }

    private bool CardRewardDecision(NCardRewardSelectionScreen screen, IOverlayScreen top, int mySeat, ScanResult r)
    {
        if (screen._completionSource == null || screen._completionSource.Task.IsCompleted)
        {
            r.Note = "card reward";
            return false;
        }
        CardReward? reward = null;
        if (NOverlayStack.Instance!._overlays is { } overlays)
        {
            foreach (IOverlayScreen o in overlays)
            {
                if (o is NRewardsScreen rs)
                {
                    foreach (Reward x in rs._rewardsSet.Rewards)
                    {
                        if (x is CardReward cr && ReferenceEquals(cr._currentlyShownScreen, screen))
                        {
                            reward = cr;
                        }
                    }
                }
            }
        }
        if (reward == null)
        {
            r.Note = "card reward without its reward";
            return false;
        }
        RoomDecisions.CardReward(reward, screen._options, screen._extraOptions, _cardReward, _exposed, _d, mySeat);
        return true;
    }

    private bool TreasureDecision(RunManager rm, RunState run, Player me, int mySeat, bool isMp, NTreasureRoom node, TreasureRoom room, ScanResult r)
    {
        TreasureRoomRelicSynchronizer? relicSync = rm.TreasureRoomRelicSynchronizer;
        IReadOnlyList<RelicModel>? relics = relicSync?.CurrentRelics;
        if (node._isRelicCollectionOpen)
        {
            if (relics == null || relics.Count == 0)
            {
                r.Note = "relic picking";
                return false;
            }
            if (isMp && relicSync != null)
            {
                bool localVoted = relicSync._predictedVote?.voteReceived == true
                    || (relicSync._votes is { } relicVotes && mySeat < relicVotes.Count && relicVotes[mySeat]?.voteReceived == true);
                if (localVoted)
                {
                    r.Note = "waiting treasure votes";
                    return false;
                }
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, relics, false, _treasure, _d, mySeat, run, relicSync);
            return true;
        }
        if (node._proceedButtonState == NTreasureRoom.ProceedButtonState.Proceed)
        {
            if (AsyncActivityTracker.HasPendingRelicObtain())
            {
                r.Note = "relic obtain";
                return false;
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, Array.Empty<RelicModel>(), true, _treasure, _d, mySeat, run, relicSync);
            return true;
        }
        if (node._chestButton.IsEnabled)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Chest, Array.Empty<RelicModel>(), false, _treasure, _d, mySeat, run, relicSync);
            return true;
        }
        r.Note = "chest opening";
        return false;
    }

    /// <summary>
    /// The current selection of the screen that shows this prompt, or null while that screen is not open yet
    /// (hand prompts: NPlayerHand in selection mode; the others: their overlay on top of the stack).
    /// </summary>
    private static IReadOnlyCollection<CardModel>? OpenSelection(SelectionPrompt p, IOverlayScreen? top)
    {
        switch (p.Kind)
        {
            case CardSelectKind.Hand:
            case CardSelectKind.HandDiscard:
            case CardSelectKind.HandUpgrade:
            {
                NPlayerHand? hand = NPlayerHand.Instance;
                return hand != null && hand.IsInCardSelection ? hand._selectedCards : null;
            }
            case CardSelectKind.ChooseACard:
                return top is NChooseACardSelectionScreen ? Array.Empty<CardModel>() : null;
            default:
                return top switch
                {
                    NSimpleCardSelectScreen s => s._selectedCards,
                    NCombatPileCardSelectScreen s => s._selectedCards,
                    NDeckUpgradeSelectScreen s => s._selectedCards,
                    NDeckTransformSelectScreen s => s._selectedCards,
                    NDeckEnchantSelectScreen s => s._selectedCards,
                    NDeckCardSelectScreen s => s._selectedCards,
                    _ => null,
                };
        }
    }
}
