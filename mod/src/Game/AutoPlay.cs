using System;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Connection;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Game.Lobby;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Ftue;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Multiplayer;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Nodes.Screens.Dread;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.Timeline;
using MegaCrit.Sts2.Core.Nodes.Screens.Timeline.UnlockScreens;
using MegaCrit.Sts2.Core.Platform.Steam;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;
using SpireAdvisor.Net;
using SpireHost.Driver;

namespace SpireAdvisor.Game;

/// <summary>
/// Tracks the multiplayer host's selected character and computes the bot's target character:
/// - First observation (H0): bot matches H0 ("房主选什么你也选什么").
/// - First switch (H0 -> H1): bot stays on H0 ("房主换一个后你先不换").
/// - Any further switch (Hk -> Hk+1): bot moves to Hk ("再换一个的话你换到上一个").
/// </summary>
public sealed class MpHostCharacterFollower
{
    public string? LastHostCharacter { get; private set; }
    public string? DesiredBotCharacter { get; private set; }
    public double LastHostChangeMs { get; private set; } = -1;

    public void Reset()
    {
        LastHostCharacter = null;
        DesiredBotCharacter = null;
        LastHostChangeMs = -1;
    }

    public bool ObserveHost(string? rawHostCharacter, double nowMs)
    {
        if (string.IsNullOrWhiteSpace(rawHostCharacter))
        {
            return false;
        }
        string hostChar = rawHostCharacter.Trim().ToUpperInvariant();
        if (LastHostCharacter == null)
        {
            LastHostCharacter = hostChar;
            DesiredBotCharacter = hostChar;
            LastHostChangeMs = nowMs;
            return true;
        }
        if (!string.Equals(hostChar, LastHostCharacter, StringComparison.OrdinalIgnoreCase))
        {
            DesiredBotCharacter = LastHostCharacter;
            LastHostCharacter = hostChar;
            LastHostChangeMs = nowMs;
            return true;
        }
        return false;
    }
}

/// <summary>
/// Watchable, human-paced auto-play driver (toggled live via F10, disabled by default).
/// Executes the advisor's Top-1 recommendation strictly through the game's normal UI entry points
/// with configurable pacing delays and optional auto-restart (disabled by default).
/// Combat-only mode leaves every non-combat decision and all menu/run lifecycle actions to the player.
/// Never modifies saves, profiles, or RNG seeds.
/// </summary>
public sealed partial class AutoPlay : IDisposable
{
    public bool Enabled { get; set; }
    public string DecisionMode { get; private set; } = "FULL";
    public string CombatEngine { get; private set; } = "ai";
    public string MacroEngine { get; private set; } = "nosl";
    public bool CombatOnly => Config.NormalizeAutoplayDecisionMode(DecisionMode) == "COMBAT";
    public bool SolverSessionMode => Config.NormalizeAutoplayCombatEngine(CombatEngine) == "solver";
    public bool AutoRestart { get; set; }
    public bool MacroGuardEnabled { get; set; }
    public float MacroGuardHpRatio { get; set; } = 0f;
    public float MacroGuardPwinThreshold { get; set; } = 0.15f;
    public float MacroGuardHpEliteRatio { get; set; } = 0.55f;
    public float MacroGuardHpElitePwinMax { get; set; } = 0.82f;
    public bool SunkenTreasuryGreedGuard { get; set; } = true;
    public float KindleHealGuardHpRatio { get; set; } = 0.65f;
    private Decision? _lastPolicyGuardLogDecision;
    private int _lastPolicyGuardLogOrigRow = -1;
    private int _lastPolicyGuardLogNewRow = -1;
    public string RestartGameMode { get; set; } = "AUTO";
    public bool MpSparring { get; set; }
    public bool MpHost { get; set; }
    public string Character { get; set; } = "AUTO";
    public int Ascension { get; set; } = -1;

    private bool MpBotMode => MpSparring || MpHost;

    /// <summary>Live status badge shown on HUD while in menu / multiplayer lobby.</summary>
    public string LobbyStatusText { get; private set; } = "";

    /// <summary>Live status badge shown on HUD during a hosted run (e.g. empty-run reset countdown).</summary>
    public string RunStatusText { get; private set; } = "";

    private const int MpEmptyRunAbandonMs = 60_000;

    public int CombatCardMs { get; set; } = 650;
    public int CombatEndTurnMs { get; set; } = 800;
    public int MapMs { get; set; } = 1500;
    public int MacroMs { get; set; } = 1500;
    public int CardSelectMs { get; set; } = 900;
    public int ShopOpenMs { get; set; } = 800;
    public int AutoProceedMs { get; set; } = 500;
    public int GameOverMs { get; set; } = 4000;
    public int MenuStartMs { get; set; } = 2500;
    public int HoverClearMs { get; set; } = 1000;
    public int DoubleClickGuardMs { get; set; } = 3500;

    private ulong _pendingSig;
    private double _executeAtMs;
    private string _plannedLabel = "";

    private ulong _lastExecSig;
    private double _lastExecMs;
    private long _lastExecScanGen = -1;
    private long _failedBeforeExec;
    private bool _awaitingExecOutcome;
    private bool _lastAttemptCountedFailure;
    private int _consecutiveFailures;
    private ulong _failTrackSig;
    private double _lastFtueDismissMs = -10000;
    private double _lastAncientAdvanceMs = -10000;
    private double _lastTickMs;

    private double _gameOverSeenMs = -1;
    private double _menuSeenMs = -1;
    private double _simpleCardsViewSeenMs = -1;
    private int _menuFailCount;
    private double _menuBackoffUntilMs;
    private bool _restarting;
    private RunState? _handledGameOverRun;
    private NMerchantInventory? _openedShopInventory;
    private string _lastRunCharacter = "";
    private int _lastRunAscension = -1;
    private GameMode _lastRunGameMode = GameMode.None;
    private bool _lastRunRotatingDread;

    // 24/7 Multiplayer Sparring (Auto-Invite + Host-Follow) & Auto-Host Lobby state
    private readonly SteamInviteWatcher _inviteWatcher = new SteamInviteWatcher();
    private readonly MpHostCharacterFollower _hostFollower = new MpHostCharacterFollower();
    private StartRunLobby? _trackedHostLobby;
    private ulong _lastHandledInviteLobbyId;
    private double _lastHandledInviteMs = -60_000;
    private double _joinScreenIdleSinceMs = -1;
    private double _mpAloneSinceMs = -1;
    private bool _mpAbandoningEmptyRun;
    private double _mpLobbySeenMs = -1;
    private double _mpLobbyDisconnectedSinceMs = -1;
    private double _mpLobbyReadyAtMs;
    private StartRunLobby? _configuredLobby;
    private double _errorModalSeenMs = -1;
    private double _lastMpModalDismissMs = -10000;
    private double _lastTimelineActionMs = -10000;
    private double _mpActionCooldownUntilMs;

    // Hover-tooltip hygiene during auto-play (never hijacks OS mouse cursor)
    private bool _hasMousePos;
    private Vector2 _lastMousePos;
    private double _lastHumanMouseMoveMs = -10000;
    private Control? _lastClearedHoverControl;

    /// <summary>Invoked when AutoPlay auto-pauses itself (e.g. circuit breaker after repeated failures).</summary>
    public Action<string>? OnAutoPaused;

    public bool IsRestarting => _restarting;

    public AutoPlay(Config cfg)
    {
        Enabled = cfg.AutoplayEnabled;
        ApplyConfig(cfg);
    }

    public void Dispose()
    {
        StopCombatSolver();
        _inviteWatcher.Dispose();
    }

    /// <summary>Applies live configuration changes (e.g. from the in-game settings panel) immediately.</summary>
    public void ApplyConfig(Config cfg)
    {
        bool prevAutoRestart = AutoRestart;
        bool prevMpSparring = MpSparring;
        bool prevMpHost = MpHost;
        string prevDecisionMode = DecisionMode;
        string prevCombatEngine = CombatEngine;
        string prevMacroEngine = MacroEngine;
        DecisionMode = Config.NormalizeAutoplayDecisionMode(cfg.AutoplayDecisionMode);
        CombatEngine = Config.NormalizeAutoplayCombatEngine(cfg.AutoplayCombatEngine);
        MacroEngine = Config.NormalizeAutoplayMacroEngine(cfg.AutoplayMacroEngine);
        int prevSn = SolverNormalSeconds, prevSe = SolverEliteSeconds, prevSb = SolverBossSeconds, prevSd = SolverDop, prevPcc = SolverPotionCostCapHp, prevPhc = SolverPreElitePotionHoldCostHp;
        float prevPhr = SolverPreElitePotionHoldMinHpRatio;
        SolverNormalSeconds = Math.Clamp(cfg.AutoplaySolverNormalSeconds, 5, 600);
        SolverEliteSeconds = Math.Clamp(cfg.AutoplaySolverEliteSeconds, 5, 600);
        SolverBossSeconds = Math.Clamp(cfg.AutoplaySolverBossSeconds, 5, 600);
        SolverDop = Math.Clamp(cfg.AutoplaySolverDop, 0, 16);
        SolverPotionCostCapHp = cfg.AutoplaySolverPotionCostCapHp <= 0 ? 0 : Math.Clamp(cfg.AutoplaySolverPotionCostCapHp, 1, 100);
        SolverPreElitePotionHoldCostHp = cfg.AutoplayPreElitePotionHoldCostHp <= 0 ? 0 : Math.Clamp(cfg.AutoplayPreElitePotionHoldCostHp, 1, 100);
        SolverPreElitePotionHoldMinHpRatio = float.IsFinite(cfg.AutoplayPreElitePotionHoldMinHpRatio) ? Math.Clamp(cfg.AutoplayPreElitePotionHoldMinHpRatio, 0f, 1f) : 0.65f;
        SolverPolicyFallback = cfg.AutoplaySolverPolicyFallback;
        SolverAiTurnMode = Config.NormalizeSolverAiTurnMode(cfg.AutoplaySolverAiTurnMode);
        MacroGuardEnabled = cfg.AutoplayMacroGuardEnabled;
        MacroGuardHpRatio = Math.Clamp(cfg.AutoplayMacroGuardHpRatio, 0f, 1f);
        MacroGuardPwinThreshold = Math.Clamp(cfg.AutoplayMacroGuardPwinThreshold, 0f, 1f);
        MacroGuardHpEliteRatio = Math.Clamp(cfg.AutoplayMacroGuardHpEliteRatio, 0f, 1f);
        MacroGuardHpElitePwinMax = Math.Clamp(cfg.AutoplayMacroGuardHpElitePwinMax, 0f, 1f);
        SunkenTreasuryGreedGuard = cfg.AutoplaySunkenTreasuryGreedGuard;
        KindleHealGuardHpRatio = Math.Clamp(cfg.AutoplayKindleHealGuardHpRatio, 0f, 1f);
        DailyPolicyEnabled = cfg.AutoplayDailyPolicyEnabled;
        DailyBadgeWeight = float.IsFinite(cfg.AutoplayDailyBadgeWeight) ? Math.Clamp(cfg.AutoplayDailyBadgeWeight, 0f, 5f) : 1.0f;
        DailyAscension = Math.Clamp(cfg.AutoplayDailyAscension, -1, 10);
        if (prevSn != SolverNormalSeconds || prevSe != SolverEliteSeconds || prevSb != SolverBossSeconds || prevSd != SolverDop || prevPcc != SolverPotionCostCapHp || prevPhc != SolverPreElitePotionHoldCostHp || prevPhr != SolverPreElitePotionHoldMinHpRatio)
        {
            MarkSlDelegationDirty();
        }
        AutoRestart = cfg.AutoplayAutoRestart;
        MpSparring = cfg.AutoplayMpSparring;
        MpHost = cfg.AutoplayMpHost;
        if ((!prevAutoRestart && AutoRestart) || (!prevMpHost && MpHost) || (!prevMpSparring && MpSparring))
        {
            _handledGameOverRun = null;
            _menuFailCount = 0;
            _menuBackoffUntilMs = 0;
            _configuredLobby = null;
        }
        if ((prevMpHost || prevMpSparring) && !MpBotMode)
        {
            _mpAloneSinceMs = -1;
            _mpAbandoningEmptyRun = false;
            _trackedHostLobby = null;
            _hostFollower.Reset();
            _inviteWatcher.Clear();
            LobbyStatusText = "";
            RunStatusText = "";
        }
        RestartGameMode = Config.NormalizeAutoplayGameMode(cfg.AutoplayGameMode);
        Character = string.IsNullOrWhiteSpace(cfg.AutoplayCharacter) ? "AUTO" : cfg.AutoplayCharacter.Trim().ToUpperInvariant();
        Ascension = Math.Clamp(cfg.AutoplayAscension, -1, 10);
        CombatCardMs = Math.Clamp(cfg.AutoplayDelayCombatCardMs, 50, 15000);
        CombatEndTurnMs = Math.Clamp(cfg.AutoplayDelayCombatEndTurnMs, 50, 15000);
        MapMs = Math.Clamp(cfg.AutoplayDelayMapMs, 50, 30000);
        MacroMs = Math.Clamp(cfg.AutoplayDelayMacroMs, 50, 30000);
        CardSelectMs = Math.Clamp(cfg.AutoplayDelayCardSelectMs, 50, 15000);
        ShopOpenMs = Math.Clamp(cfg.AutoplayDelayShopOpenMs, 600, 15000);
        AutoProceedMs = Math.Clamp(cfg.AutoplayDelayAutoProceedMs, 50, 15000);
        GameOverMs = Math.Clamp(cfg.AutoplayDelayGameOverMs, 500, 30000);
        MenuStartMs = Math.Clamp(cfg.AutoplayDelayMenuStartMs, 500, 30000);
        HoverClearMs = Math.Clamp(cfg.AutoplayHoverClearMs, 0, 10000);
        DoubleClickGuardMs = Math.Clamp(cfg.AutoplayDoubleClickGuardMs, 500, 15000);
        if (prevDecisionMode != DecisionMode || prevCombatEngine != CombatEngine || prevMacroEngine != MacroEngine)
        {
            ResetPending();
        }
    }

    private static bool IsCombatActive()
    {
        return NRun.Instance != null && CombatManager.Instance.IsInProgress;
    }

    public static bool AllowsDecision(string mode, DecisionKind kind, bool combatInProgress)
    {
        string normalized = Config.NormalizeAutoplayDecisionMode(mode);
        if (normalized == "COMBAT")
        {
            return kind == DecisionKind.Combat || (kind == DecisionKind.CardSelect && combatInProgress);
        }
        return true;
    }

    public void ResetPending()
    {
        ResetSlSearch();
        _pendingSig = 0;
        _plannedLabel = "";
        _gameOverSeenMs = -1;
        _menuSeenMs = -1;
        _simpleCardsViewSeenMs = -1;
        _menuFailCount = 0;
        _menuBackoffUntilMs = 0;
        _handledGameOverRun = null;
        _lastExecSig = 0;
        _lastExecScanGen = -1;
        _awaitingExecOutcome = false;
        _lastAttemptCountedFailure = false;
        _consecutiveFailures = 0;
        _failTrackSig = 0;
        _mpAloneSinceMs = -1;
        _mpAbandoningEmptyRun = false;
        _mpLobbySeenMs = -1;
        _mpLobbyDisconnectedSinceMs = -1;
        _mpLobbyReadyAtMs = 0;
        _configuredLobby = null;
        _trackedHostLobby = null;
        _hostFollower.Reset();
        _joinScreenIdleSinceMs = -1;
        _errorModalSeenMs = -1;
        _mpActionCooldownUntilMs = 0;
        LobbyStatusText = "";
        RunStatusText = "";
    }

    private void TripCircuitBreaker(string reasonZh, string reasonEn)
    {
        Enabled = false;
        ResetPending();
        string msg = Labels.Chinese ? reasonZh : reasonEn;
        Log.Warn("autoplay paused: " + msg);
        OnAutoPaused?.Invoke(msg);
    }

    public void Tick(AdvisorLoop loop, double nowMs, bool paused = false)
    {
        _lastTickMs = nowMs;

        // Always remember the player's actual mode, character, ascension & rotating Dread flag even before F10 Auto-Play
        // is turned on, so Auto-Restart ("AUTO" / -1) seamlessly continues the same mode, character & ascension after game over.
        RunState? observedRun = RunManager.Instance.DebugOnlyGetState();
        if (observedRun != null && observedRun.Players.Count > 0)
        {
            string? entry = LocalPlayer.Resolve(observedRun, out _)?.Character?.Id.Entry;
            if (!string.IsNullOrWhiteSpace(entry))
            {
                _lastRunCharacter = entry.ToUpperInvariant();
            }
            _lastRunAscension = Math.Clamp(observedRun.AscensionLevel, 0, 10);
            if (observedRun.GameMode != GameMode.None)
            {
                _lastRunGameMode = observedRun.GameMode;
            }
            _lastRunRotatingDread = observedRun.Players[0].ExtraFields?.IsPlayingRotatingCharacter ?? false;
        }

        // Lazily register Steamworks Callback<LobbyInvite_t> as soon as Steam is initialized.
        _inviteWatcher.EnsureRegistered();

        if (!Enabled)
        {
            ResetPending();
            _inviteWatcher.Clear();
            _hasMousePos = false;
            _lastClearedHoverControl = null;
            return;
        }
        if (paused)
        {
            _pendingSig = 0;
            _menuSeenMs = -1;
            _simpleCardsViewSeenMs = -1;
            return;
        }
        if (HoverClearMs > 0 && (!CombatOnly || IsCombatActive()))
        {
            UpdateHoverHygiene(nowMs);
        }
        if (_restarting)
        {
            return;
        }

        // Auto-dismiss first-time tutorial modals (NFtue) ONLY while AutoPlay is enabled, via normal button ForceClick.
        if ((!CombatOnly || IsCombatActive()) && NModalContainer.Instance?.OpenModal is NFtue && nowMs - _lastFtueDismissMs >= 600)
        {
            if (Assist.TryDismissFtueModal())
            {
                _lastFtueDismissMs = nowMs;
                _pendingSig = 0;
                loop.RequestImmediateScan();
                return;
            }
        }

        // In MP Bot mode (Sparring or Auto-Host), dismiss first-time multiplayer warning popups (click Ignore/NoButton to proceed).
        if (!CombatOnly && MpBotMode && NModalContainer.Instance?.OpenModal is NMultiplayerWarningPopup && nowMs - _lastMpModalDismissMs >= 600)
        {
            if (TryDismissMpWarningPopup())
            {
                _lastMpModalDismissMs = nowMs;
                _pendingSig = 0;
                return;
            }
        }

        RunState? run = RunManager.Instance.DebugOnlyGetState();

        // Guard against transient HP==0 frames during Fairy in a Bottle / Lizard Tail revivals:
        // RunState.IsGameOver only checks Players.All(p => p.Creature.IsDead), whereas RunManager.HasRunEnded
        // is set only after the run genuinely ends.
        bool isRealGameOver = run != null && (RunManager.Instance.HasRunEnded || (run.IsGameOver && NOverlayStack.Instance?.Peek() is NGameOverScreen));

        // Instant Steam invite auto-accept when Sparring or Auto-Host bot mode is active!
        if (!CombatOnly && MpBotMode && TryHandlePendingSteamInvite(run, isRealGameOver, nowMs))
        {
            return;
        }

        // In 24/7 MP Bot mode, recover from transient Steam/network error modals once disconnected or on menu.
        if (!CombatOnly && MpBotMode && NModalContainer.Instance?.OpenModal is NErrorPopup errPopup
            && (run == null || !RunManager.Instance.IsInProgress || !(RunManager.Instance.NetService?.IsConnected ?? true)))
        {
            if (_errorModalSeenMs < 0)
            {
                _errorModalSeenMs = nowMs;
                Log.Warn("autoplay(mp): detected NErrorPopup; will auto-dismiss and recover");
            }
            LobbyStatusText = Labels.Chinese ? "联机陪练：检测到网络/大厅提示，自动恢复中…" : "MP Bot: dismissing network error popup…";
            if (nowMs - _errorModalSeenMs >= 2000 && nowMs - _lastMpModalDismissMs >= 1000)
            {
                if (TryDismissErrorPopup(errPopup))
                {
                    _lastMpModalDismissMs = nowMs;
                    _errorModalSeenMs = -1;
                    _menuBackoffUntilMs = Math.Max(_menuBackoffUntilMs, nowMs + 3000.0);
                    return;
                }
            }
            return;
        }
        _errorModalSeenMs = -1;

        if (run != null && !isRealGameOver)
        {
            _handledGameOverRun = null;
            _menuFailCount = 0;
            _menuBackoffUntilMs = 0;
            LobbyStatusText = "";
            _configuredLobby = null;
            _trackedHostLobby = null;
            _hostFollower.Reset();
            _mpLobbySeenMs = -1;
            _joinScreenIdleSinceMs = -1;
        }

        if (run != null && isRealGameOver)
        {
            if (_slSolverDriving || _slDelegationActive)
            {
                StopCombatSolver();
            }
            _pendingSig = 0;
            _menuSeenMs = -1;
            _openedShopInventory = null;
            _mpAloneSinceMs = -1;
            _mpAbandoningEmptyRun = false;
            RunStatusText = "";
            bool wasMp = run.Players.Count > 1 || (RunManager.Instance.NetService?.Type.IsMultiplayer() ?? false);
            bool shouldHandleGameOver = !CombatOnly && (MpBotMode || AutoRestart);
            if (!shouldHandleGameOver || ReferenceEquals(_handledGameOverRun, run))
            {
                return;
            }
            if (_gameOverSeenMs < 0)
            {
                _gameOverSeenMs = nowMs;
                Log.Info(MpHost
                    ? "autoplay(mp-host): game over detected, will return to menu and host a fresh room"
                    : MpSparring
                        ? "autoplay(mp-sparring): game over detected, will return to menu and wait for next Steam invite"
                        : "autoplay: game over detected, will restart after summary");
            }
            LobbyStatusText = MpHost
                ? (Labels.Chinese ? "联机陪练：对局结算中，即将重开新房间…" : "MP Host: wrapping up run, re-hosting soon…")
                : MpSparring
                    ? (Labels.Chinese ? "联机陪练：对局结算中，即将返回主菜单待命…" : "MP Sparring: wrapping up run, returning to menu…")
                    : "";
            int initialWait = Math.Clamp(Math.Min(GameOverMs, 2200), 600, 3000);
            if (nowMs - _gameOverSeenMs >= initialWait)
            {
                _restarting = true;
                _handledGameOverRun = run;
                _gameOverSeenMs = -1;
                _ = HandleGameOverAndRestartAsync(wasMp);
            }
            return;
        }
        _gameOverSeenMs = -1;

        if (run != null && SolverSessionMode && TryDriveCombatSolver(loop, run))
        {
            return;
        }

        if (run == null)
        {
            if (_slSolverDriving || _slDelegationActive)
            {
                StopCombatSolver();
            }
            _openedShopInventory = null;
            _pendingSig = 0;
            _mpAloneSinceMs = -1;
            _mpAbandoningEmptyRun = false;
            RunStatusText = "";
            if (CombatOnly)
            {
                LobbyStatusText = Labels.Chinese ? "仅战斗自动 · 请手动开局或继续对局" : "Combat-only Auto · start or continue a run manually";
                return;
            }

            NMainMenu? mm = NGame.Instance?.MainMenu;
            if (mm != null && GodotObject.IsInstanceValid(mm) && mm.IsVisibleInTree())
            {
                NSubmenu? topSub = mm.SubmenuStack?.Peek();

                if (topSub is NTimelineScreen timeline && (MpBotMode || AutoRestart))
                {
                    TickTimeline(timeline, nowMs);
                    return;
                }

                // 1) Already inside a Multiplayer Character Select Lobby (Host or Client): auto-select & Ready up!
                if (topSub is NCharacterSelectScreen charScreen && GodotObject.IsInstanceValid(charScreen)
                    && charScreen.Lobby is { } mpLobby
                    && mpLobby.NetService != null
                    && mpLobby.NetService.Type.IsMultiplayer())
                {
                    _menuSeenMs = -1;
                    _menuFailCount = 0;
                    _joinScreenIdleSinceMs = -1;
                    TickMultiplayerCharSelectLobby(charScreen, mpLobby, nowMs);
                    return;
                }

                // 2) Already inside a Multiplayer Load Game Lobby (Host or Client): auto-Ready up!
                if (topSub is NMultiplayerLoadGameScreen loadScreen && GodotObject.IsInstanceValid(loadScreen)
                    && loadScreen._runLobby is { } loadLobby
                    && loadLobby.NetService != null)
                {
                    _menuSeenMs = -1;
                    _menuFailCount = 0;
                    _joinScreenIdleSinceMs = -1;
                    TickMultiplayerLoadLobby(loadScreen, loadLobby, nowMs);
                    return;
                }

                _mpLobbySeenMs = -1;
                _mpLobbyDisconnectedSinceMs = -1;
                _configuredLobby = null;
                _trackedHostLobby = null;
                _hostFollower.Reset();

                // If a previous invite join failed and left NJoinFriendScreen open & idle, back out cleanly.
                if (!CombatOnly && MpBotMode && topSub is NJoinFriendScreen joinScreen && GodotObject.IsInstanceValid(joinScreen)
                    && !joinScreen._isJoining && NModalContainer.Instance?.OpenModal == null)
                {
                    if (_joinScreenIdleSinceMs < 0)
                    {
                        _joinScreenIdleSinceMs = nowMs;
                    }
                    LobbyStatusText = Labels.Chinese ? "联机陪练：离开空闲加入界面…" : "MP Bot: leaving idle join screen…";
                    if (nowMs - _joinScreenIdleSinceMs >= 4000 && IsButtonClickable(joinScreen._backButton))
                    {
                        _joinScreenIdleSinceMs = nowMs;
                        joinScreen._backButton!.ForceClick();
                    }
                    return;
                }
                _joinScreenIdleSinceMs = -1;

                bool noModal = NModalContainer.Instance?.OpenModal == null;
                bool mainMenuClean = !(mm.SubmenuStack?.SubmenusOpen ?? false) && noModal;

                // 3) 24/7 Multiplayer Auto-Host mode: automatically open/host a fresh Standard Steam room.
                bool onHostableMenu = noModal && (
                    topSub == null
                    || (topSub is NMultiplayerSubmenu mpSub && GodotObject.IsInstanceValid(mpSub) && !(mpSub._loadingOverlay?.Visible ?? false))
                    || (topSub is NMultiplayerHostSubmenu hostSub && GodotObject.IsInstanceValid(hostSub) && !(hostSub._loadingOverlay?.Visible ?? false)));

                if (MpHost && onHostableMenu)
                {
                    if (nowMs < _menuBackoffUntilMs)
                    {
                        int waitSec = Math.Max(1, (int)Math.Ceiling((_menuBackoffUntilMs - nowMs) / 1000.0));
                        LobbyStatusText = Labels.Chinese
                            ? $"联机陪练：等待重连/建房重试 ({waitSec}s)…"
                            : $"MP Host: retrying lobby creation in {waitSec}s…";
                        _menuSeenMs = -1;
                        return;
                    }
                    LobbyStatusText = Labels.Chinese
                        ? "联机陪练：正在自动创建联机房间…"
                        : "MP Host: opening multiplayer room…";
                    if (_menuSeenMs < 0)
                    {
                        _menuSeenMs = nowMs;
                    }
                    int hostStartDelay = topSub == null ? MenuStartMs : Math.Min(MenuStartMs, 1200);
                    if (nowMs - _menuSeenMs >= hostStartDelay)
                    {
                        _restarting = true;
                        _menuSeenMs = -1;
                        _ = StartMultiplayerHostFromMainMenuAsync();
                    }
                    return;
                }

                // 4) Multiplayer Sparring (Auto-Invite) standby on Main Menu (when MpHost is OFF).
                if (MpSparring && !MpHost)
                {
                    LobbyStatusText = _inviteWatcher.IsRegistered
                        ? (Labels.Chinese
                            ? "联机陪练待命中 · 收到 Steam 邀请将立即加入"
                            : "MP Sparring armed · auto-joining Steam invites")
                        : (Labels.Chinese
                            ? "联机陪练待命中 · 等待 Steam 邀请通道就绪…"
                            : "MP Sparring armed · waiting for Steam invite listener…");
                    _menuSeenMs = -1;
                    return;
                }

                LobbyStatusText = "";

                // 5) Solo Auto-Restart mode (unchanged when MpBotMode is OFF).
                if (AutoRestart && !MpBotMode && mainMenuClean && nowMs >= _menuBackoffUntilMs)
                {
                    if (_menuSeenMs < 0)
                    {
                        _menuSeenMs = nowMs;
                    }
                    if (nowMs - _menuSeenMs >= MenuStartMs)
                    {
                        _restarting = true;
                        _menuSeenMs = -1;
                        _ = StartFromMainMenuAsync();
                    }
                }
                else
                {
                    _menuSeenMs = -1;
                }
            }
            else
            {
                _menuSeenMs = -1;
                _mpLobbySeenMs = -1;
                _mpLobbyDisconnectedSinceMs = -1;
                _joinScreenIdleSinceMs = -1;
                _configuredLobby = null;
                _trackedHostLobby = null;
                _hostFollower.Reset();
                LobbyStatusText = "";
            }
            return;
        }
        _menuSeenMs = -1;

        // 24/7 MP Host empty-run watchdog: if all human teammates disconnect/abandon a hosted MP run
        // for 60 continuous seconds, cleanly abandon the deserted run so the bot immediately hosts a fresh room.
        if (!CombatOnly && MpHost && run.Players.Count > 1 && RunManager.Instance.NetService?.Type == NetGameType.Host)
        {
            RunLobby? rl = RunManager.Instance.RunLobby;
            int connectedPeers = rl?.Players?.Count ?? run.Players.Count;
            if (connectedPeers <= 1)
            {
                if (_mpAloneSinceMs < 0)
                {
                    _mpAloneSinceMs = nowMs;
                    Log.Info($"autoplay(mp-host): all teammates left hosted run (peers={connectedPeers}); starting {MpEmptyRunAbandonMs / 1000}s reset countdown");
                }
                double aloneMs = nowMs - _mpAloneSinceMs;
                int remainSec = Math.Max(0, (int)Math.Ceiling((MpEmptyRunAbandonMs - aloneMs) / 1000.0));
                RunStatusText = Labels.Chinese
                    ? $"队友已离线 · {remainSec}s 后自动结束残局并重开房间"
                    : $"Teammates disconnected · resetting room in {remainSec}s";
                if (aloneMs >= MpEmptyRunAbandonMs && !_mpAbandoningEmptyRun)
                {
                    _mpAbandoningEmptyRun = true;
                    Log.Info("autoplay(mp-host): hosted run deserted for 60s; calling RunManager.Instance.Abandon() to re-host fresh lobby");
                    try
                    {
                        RunManager.Instance.Abandon();
                    }
                    catch (Exception ex)
                    {
                        Log.Warn("autoplay(mp-host): RunManager.Instance.Abandon() failed: " + ex.Message);
                        _mpAbandoningEmptyRun = false;
                        _mpAloneSinceMs = nowMs - MpEmptyRunAbandonMs + 10_000;
                    }
                    return;
                }
            }
            else
            {
                if (_mpAloneSinceMs >= 0)
                {
                    Log.Info($"autoplay(mp-host): teammate reconnected (peers={connectedPeers}); cancelling empty-run reset");
                }
                _mpAloneSinceMs = -1;
                _mpAbandoningEmptyRun = false;
                RunStatusText = "";
            }
        }
        else
        {
            _mpAloneSinceMs = -1;
            _mpAbandoningEmptyRun = false;
            RunStatusText = "";
        }

        if (nowMs < _mpActionCooldownUntilMs)
        {
            return;
        }

        if (_openedShopInventory != null && (!TryGetActiveShop(out NMerchantInventory? activeShopInv, out _) || !ReferenceEquals(activeShopInv, _openedShopInventory)))
        {
            _openedShopInventory = null;
        }

        if (Assist.Running)
        {
            return;
        }

        if (_awaitingExecOutcome)
        {
            _awaitingExecOutcome = false;
            loop.RequestImmediateScan();
            if (Assist.Failed > _failedBeforeExec)
            {
                _consecutiveFailures++;
                _lastAttemptCountedFailure = true;
                if (_consecutiveFailures >= 5)
                {
                    if (MpBotMode)
                    {
                        Log.Warn("autoplay(mp): 5 consecutive action failures; cooling down 10s instead of permanent pause");
                        _consecutiveFailures = 0;
                        _pendingSig = 0;
                        _mpActionCooldownUntilMs = nowMs + 10_000;
                        return;
                    }
                    TripCircuitBreaker(
                        "自动运行已暂停：连续 5 次点击失败，请手动处理当前界面",
                        "Auto-play paused: 5 consecutive action failures — please handle the current screen");
                    return;
                }
            }
            else
            {
                _lastAttemptCountedFailure = false;
            }
        }

        // Auto-dismiss read-only card summary capstones (e.g. Pandora's Box NSimpleCardsViewScreen)
        // after a watchable showcase delay so players see the transformed cards without stalling Auto-Play.
        // Never touches player-opened Pause / Deck / Settings capstones.
        if (!CombatOnly && NCapstoneContainer.Instance?.CurrentCapstoneScreen is NSimpleCardsViewScreen cardsView
            && GodotObject.IsInstanceValid(cardsView))
        {
            _pendingSig = 0;
            if (NModalContainer.Instance?.OpenModal != null)
            {
                _simpleCardsViewSeenMs = -1;
                return;
            }
            if (_simpleCardsViewSeenMs < 0)
            {
                _simpleCardsViewSeenMs = nowMs;
                Log.Info("autoplay: detected NSimpleCardsViewScreen (e.g. Pandora's Box preview); will auto-confirm after showcase delay");
            }
            int viewDelayMs = Math.Clamp(Math.Max(MacroMs, 1500), 1000, 4500);
            if (nowMs - _simpleCardsViewSeenMs >= viewDelayMs)
            {
                NButton? confirmBtn = cardsView.GetNodeOrNull<NButton>("ConfirmButton");
                if (confirmBtn != null && GodotObject.IsInstanceValid(confirmBtn) && confirmBtn.Visible && confirmBtn.IsEnabled)
                {
                    Log.Info("autoplay: auto-confirming NSimpleCardsViewScreen");
                    confirmBtn.ForceClick();
                    Assist.DismissStuckHoverTips(releaseFocus: true);
                    loop.RequestImmediateScan();
                    _simpleCardsViewSeenMs = nowMs + 1000;
                }
            }
            return;
        }
        _simpleCardsViewSeenMs = -1;

        // Never double-fire on a stale LastScan before Scanner has run a fresh Step().
        if (loop.ScanGeneration == _lastExecScanGen)
        {
            return;
        }

        ScanResult? scan = loop.LastScan;
        if (scan == null || scan.State is ScanState.NoRun or ScanState.Multiplayer or ScanState.Busy)
        {
            _pendingSig = 0;
            return;
        }

        Decision d = scan.Decision;
        if (!AllowsDecision(DecisionMode, d.Kind, IsCombatActive()))
        {
            _pendingSig = 0;
            _awaitingExecOutcome = false;
            RunStatusText = Labels.Chinese ? $"仅战斗自动 · {Labels.Kind(d.Kind)}由你操作" : $"Combat-only Auto · {Labels.Kind(d.Kind)} is yours";
            return;
        }
        if (CombatOnly)
        {
            RunStatusText = SolverSessionMode
                ? SlPolicyDrivingStatusText
                : (Labels.Chinese ? "仅战斗自动 · AI 正在执行战斗决策" : "Combat-only Auto · AI is handling combat");
        }

        // Ancient dialogue (e.g. Neow) fast advance: click the dialogue hitbox with short ~350ms pacing
        // WITHOUT recording _lastExecSig so multi-line introductions never stall for DoubleClickGuardMs per line.
        if (d.Kind == DecisionKind.Event
            && NRun.Instance?.EventRoom is NEventRoom evRoom && GodotObject.IsInstanceValid(evRoom)
            && evRoom.Layout is NAncientEventLayout anc && GodotObject.IsInstanceValid(anc)
            && anc._dialogueHitbox is NClickableControl hit && GodotObject.IsInstanceValid(hit)
            && hit.Visible && hit.IsEnabled)
        {
            _pendingSig = 0;
            if (nowMs - _lastAncientAdvanceMs >= 350)
            {
                _lastAncientAdvanceMs = nowMs;
                hit.EmitSignal(NClickableControl.SignalName.Released, hit);
                Assist.DismissStuckHoverTips(releaseFocus: true);
            }
            return;
        }

        int targetRow;
        bool isAuto = scan.State == ScanState.Auto;
        JsonObject? reply = isAuto ? null : loop.AskReply;
        if (isAuto)
        {
            targetRow = scan.AutoIndex;
        }
        else
        {
            if (reply == null || loop.AskDecision == null || !ReferenceEquals(loop.AskDecision, d))
            {
                _pendingSig = 0;
                return;
            }
            if (reply["actions"] is not JsonArray arr || arr.Count == 0)
            {
                return;
            }
            targetRow = (int)arr[0]!["row"]!;
        }

        if (targetRow < 0 || targetRow >= d.Actions.Count)
        {
            loop.InvalidateInferenceForCurrentFrame($"targetRow={targetRow} out of [0,{d.Actions.Count})");
            _pendingSig = 0;
            return;
        }

        if (!isAuto && reply != null)
        {
            RunState? policyRun = RunManager.Instance?.DebugOnlyGetState();
            if (IsDailyPolicyRun(policyRun))
            {
                ApplyEventPolicyGuard(d, reply, ref targetRow);
                ApplyDailyChallengePolicy(d, reply, ref targetRow, policyRun!);
            }
            else
            {
                ApplyEventPolicyGuard(d, reply, ref targetRow);
                ApplyKindleHealGuard(d, reply, ref targetRow);
                if (MacroGuardEnabled)
                {
                    ApplyMacroPolicyGuard(d, reply, ref targetRow);
                }
            }
        }

        // Include frame content hash & CardSelect pick progress so consecutive clicks on the same duplicate card class
        // (e.g. picking 2 Defends in a multi-card Transform screen) never stall on the anti-double-click guard,
        // while an unchanged frame still blocks accidental double-clicks.
        ulong pickedSalt = d.Context is CardSelectContext csc ? ((ulong)(uint)csc.Picked.Count * 0x9E3779B97F4A7C15UL) : 0UL;
        ulong sig = d.ShapeHash()
            ^ (loop.DecisionHash * 0xBF58476D1CE4E5B9UL)
            ^ pickedSalt
            ^ ((ulong)(uint)targetRow << 32)
            ^ (isAuto ? 0x8000000000000000UL : 0UL);
        if (sig == 0)
        {
            sig = 1;
        }

        if (sig != _failTrackSig)
        {
            _failTrackSig = sig;
            _consecutiveFailures = 0;
            _lastAttemptCountedFailure = false;
        }

        // Anti-double-click guard: never re-fire the exact same decision signature within DoubleClickGuardMs.
        if (sig == _lastExecSig && nowMs - _lastExecMs < DoubleClickGuardMs)
        {
            _pendingSig = 0;
            return;
        }

        if (sig != _pendingSig)
        {
            int delay = d.Kind == DecisionKind.Shop && NeedsShopInventoryOpen(d.Actions[targetRow].Verb)
                ? Math.Clamp(MacroMs / 3, 250, 550)
                : ComputeDelayMs(d, targetRow, scan);
            _pendingSig = sig;
            _executeAtMs = nowMs + delay;
            _plannedLabel = Labels.Of(d, targetRow);
            return;
        }

        if (nowMs < _executeAtMs)
        {
            return;
        }

        // Shop / Fake Merchant UX: always open the inventory first (even when leaving without buying)
        // so items & highlight box are visible and purchases never happen from outside the UI.
        if (d.Kind == DecisionKind.Shop && TryOpenShopInventoryFor(d.Actions[targetRow].Verb))
        {
            int afterOpenDelay = d.Actions[targetRow].Verb == Verb.Proceed
                ? Math.Clamp(Math.Max(ShopOpenMs + 700, Math.Min(MacroMs, 1800)), 900, 15000)
                : Math.Clamp(ShopOpenMs, 100, 15000);
            _executeAtMs = nowMs + afterOpenDelay;
            return;
        }

        if (d.Kind == DecisionKind.CardReward && !Assist.IsCardRewardActionReady(d.Actions[targetRow]))
        {
            return;
        }

        if (sig == _lastExecSig && !_lastAttemptCountedFailure)
        {
            _consecutiveFailures++;
            if (_consecutiveFailures >= 5)
            {
                if (MpBotMode)
                {
                    Log.Warn($"autoplay(mp): action did not advance after 5 retries ({_plannedLabel}); cooling down 10s");
                    _consecutiveFailures = 0;
                    _pendingSig = 0;
                    _mpActionCooldownUntilMs = nowMs + 10_000;
                    return;
                }
                TripCircuitBreaker(
                    $"自动运行已暂停：同一操作连续 5 次未生效（{_plannedLabel}），请手动处理",
                    $"Auto-play paused: action did not advance after 5 retries ({_plannedLabel})");
                return;
            }
        }

        _lastExecSig = sig;
        _lastExecMs = nowMs;
        _lastExecScanGen = loop.ScanGeneration;
        _failedBeforeExec = Assist.Failed;
        _awaitingExecOutcome = true;
        _lastAttemptCountedFailure = false;
        _pendingSig = 0;
        _lastHumanMouseMoveMs = -10000;
        _lastClearedHoverControl = null;
        Log.Info($"autoplay click: {d.Kind}{(isAuto ? "/auto" : "")} -> {_plannedLabel}");
        Assist.Apply(d, targetRow);
        loop.RequestImmediateScan();
    }

    private void UpdateHoverHygiene(double nowMs)
    {
        try
        {
            NGame? game = NGame.Instance;
            Viewport? vp = game != null && GodotObject.IsInstanceValid(game) ? game.GetViewport() : null;
            if (vp == null)
            {
                return;
            }
            bool focused = DisplayServer.WindowIsFocused();
            Vector2 pos = vp.GetMousePosition();
            if (!_hasMousePos)
            {
                _hasMousePos = true;
                _lastMousePos = pos;
            }
            else if (focused && pos.DistanceSquaredTo(_lastMousePos) > 4f)
            {
                _lastMousePos = pos;
                _lastHumanMouseMoveMs = nowMs;
                _lastClearedHoverControl = null;
                return;
            }
            if (!focused || (nowMs - _lastHumanMouseMoveMs) >= HoverClearMs)
            {
                _lastClearedHoverControl = Assist.DismissStuckHoverTips(
                    releaseFocus: true,
                    unhoverParkedControl: true,
                    previouslyCleared: _lastClearedHoverControl);
            }
        }
        catch
        {
            // Non-fatal UI hygiene; never interrupt auto-play loop.
        }
    }

    private void LogPolicyGuardOnce(Decision d, int origRow, int newRow, string message)
    {
        if (!ReferenceEquals(_lastPolicyGuardLogDecision, d)
            || _lastPolicyGuardLogOrigRow != origRow
            || _lastPolicyGuardLogNewRow != newRow)
        {
            _lastPolicyGuardLogDecision = d;
            _lastPolicyGuardLogOrigRow = origRow;
            _lastPolicyGuardLogNewRow = newRow;
            Log.Info(message);
        }
    }

    private void ApplyEventPolicyGuard(Decision d, JsonObject reply, ref int targetRow)
    {
        try
        {
            if (!SunkenTreasuryGreedGuard || d.Kind != DecisionKind.Event)
            {
                return;
            }
            if (targetRow < 0 || targetRow >= d.Actions.Count)
            {
                return;
            }
            if (reply["actions"] is not JsonArray arr || arr.Count == 0)
            {
                return;
            }

            static bool IsChestRow(Decision dd, int r, string chestId)
            {
                if (r < 0 || r >= dd.Actions.Count)
                {
                    return false;
                }
                LegalAction la = dd.Actions[r];
                if (la.Source.Kind != RefKind.EventOption)
                {
                    return false;
                }
                string tk = la.Source.EventOption.TextKey ?? "";
                string lk = la.Source.EventOption.Title.LocEntryKey ?? "";
                string blob = tk + "|" + lk;
                return blob.Contains("SUNKEN_TREASURY", StringComparison.Ordinal)
                    && blob.Contains(chestId, StringComparison.Ordinal);
            }

            if (!IsChestRow(d, targetRow, "SECOND_CHEST"))
            {
                return;
            }

            int firstRow = -1;
            double bestFirstProb = -1.0;
            foreach (JsonObject? item in arr)
            {
                if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                    || r < 0 || r >= d.Actions.Count || item["banned"]?.GetValue<bool>() == true)
                {
                    continue;
                }
                if (!IsChestRow(d, r, "FIRST_CHEST"))
                {
                    continue;
                }
                double prob = item["prob"] is JsonValue pv && pv.TryGetValue(out double pr) ? pr : 0.0;
                if (prob > bestFirstProb)
                {
                    bestFirstProb = prob;
                    firstRow = r;
                }
            }
            if (firstRow >= 0 && firstRow != targetRow)
            {
                LogPolicyGuardOnce(d, targetRow, firstRow, $"autoplay event guard (SUNKEN_TREASURY anti-GREED): replacing SECOND_CHEST row {targetRow} ({Labels.Of(d, targetRow)}) with FIRST_CHEST row {firstRow} ({Labels.Of(d, firstRow)}, model prob={bestFirstProb:0.###}) to avoid non-ethereal unplayable Greed curse");
                targetRow = firstRow;
            }
        }
        catch (Exception e)
        {
            Log.Warn("event greed guard error (keeping original choice): " + e.Message);
        }
    }

    private void ApplyKindleHealGuard(Decision d, JsonObject reply, ref int targetRow)
    {
        try
        {
            if (KindleHealGuardHpRatio <= 0f || d.Kind != DecisionKind.Rest)
            {
                return;
            }
            if (targetRow < 0 || targetRow >= d.Actions.Count)
            {
                return;
            }
            LegalAction cur = d.Actions[targetRow];
            if (cur.Source.Kind != RefKind.RestOption || cur.Source.RestOption?.OptionId != "KINDLE")
            {
                return;
            }
            if (reply["actions"] is not JsonArray arr || arr.Count == 0)
            {
                return;
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || run.Players.Count == 0)
            {
                return;
            }
            int curHp = run.Players[0].Creature.CurrentHp;
            int maxHp = run.Players[0].Creature.MaxHp;
            if (maxHp <= 0)
            {
                return;
            }
            float hpRatio = curHp / (float)maxHp;
            if (hpRatio >= KindleHealGuardHpRatio)
            {
                return;
            }

            int healRow = -1;
            double healProb = 0.0;
            foreach (JsonObject? item in arr)
            {
                if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                    || r < 0 || r >= d.Actions.Count || item["banned"]?.GetValue<bool>() == true)
                {
                    continue;
                }
                LegalAction la = d.Actions[r];
                if (la.Source.Kind == RefKind.RestOption && la.Source.RestOption?.OptionId == "HEAL")
                {
                    healRow = r;
                    healProb = item["prob"] is JsonValue pv && pv.TryGetValue(out double pr) ? pr : 0.0;
                    break;
                }
            }
            if (healRow >= 0)
            {
                LogPolicyGuardOnce(d, targetRow, healRow, $"autoplay kindle guard (HP {curHp}/{maxHp} ({hpRatio:0.##}) < {KindleHealGuardHpRatio:0.##}, char={run.Players[0].Character?.Id.Entry}): replacing low-HP Kindle (relic charge) with Heal rest row {healRow} (model prob={healProb:0.###})");
                targetRow = healRow;
            }
        }
        catch (Exception e)
        {
            Log.Warn("kindle heal guard error (keeping original choice): " + e.Message);
        }
    }

    private void ApplyMacroPolicyGuard(Decision d, JsonObject reply, ref int targetRow)
    {
        try
        {
            if (reply["actions"] is not JsonArray arr || arr.Count == 0)
            {
                return;
            }
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || run.Players.Count == 0)
            {
                return;
            }
            int curHp = run.Players[0].Creature.CurrentHp;
            int maxHp = run.Players[0].Creature.MaxHp;
            float hpRatio = maxHp > 0 ? curHp / (float)maxHp : 1f;
            double pwin = -1.0;
            if (reply["pwin"] is JsonValue pwv && pwv.TryGetValue(out double pw))
            {
                pwin = pw;
            }
            bool lowHp = MacroGuardHpRatio > 0f && hpRatio < MacroGuardHpRatio;
            bool lowPwin = MacroGuardPwinThreshold > 0f && pwin >= 0.0 && pwin < MacroGuardPwinThreshold;
            bool lowHpEliteConf = MacroGuardHpEliteRatio > 0f && hpRatio < MacroGuardHpEliteRatio
                && MacroGuardHpElitePwinMax > 0f && pwin >= 0.0 && pwin < MacroGuardHpElitePwinMax;

            if (d.Kind == DecisionKind.Map)
            {
                if (!lowHp && !lowPwin && !lowHpEliteConf)
                {
                    return;
                }
                LegalAction cur = d.Actions[targetRow];
                if (cur.Verb != Verb.Travel || cur.Source.MapPoint == null || cur.Source.MapPoint.PointType.ToString() != "Elite")
                {
                    return;
                }
                int bestRow = -1;
                double bestProb = -1.0;
                foreach (JsonObject? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || item["banned"]?.GetValue<bool>() == true)
                    {
                        continue;
                    }
                    LegalAction la = d.Actions[r];
                    if (la.Verb != Verb.Travel || la.Source.MapPoint == null)
                    {
                        continue;
                    }
                    string pt = la.Source.MapPoint.PointType.ToString();
                    if (pt == "Elite" || pt == "Boss")
                    {
                        continue;
                    }
                    double prob = item["prob"] is JsonValue pv && pv.TryGetValue(out double pr) ? pr : 0.0;
                    if (prob > bestProb)
                    {
                        bestProb = prob;
                        bestRow = r;
                    }
                }
                if (bestRow >= 0 && bestRow != targetRow)
                {
                    string reason = lowPwin
                        ? $"pwin={pwin:0.###} < {MacroGuardPwinThreshold:0.##}"
                        : (lowHpEliteConf
                            ? $"HP {curHp}/{maxHp} ({hpRatio:0.##}) < {MacroGuardHpEliteRatio:0.##} & pwin={pwin:0.###} < {MacroGuardHpElitePwinMax:0.##}"
                            : $"HP {curHp}/{maxHp} ({hpRatio:0.##}) < {MacroGuardHpRatio:0.##}");
                    LogPolicyGuardOnce(d, targetRow, bestRow, $"autoplay macro guard ({reason}, char={run.Players[0].Character?.Id.Entry}): replacing non-unique Elite row {targetRow} ({Labels.Of(d, targetRow)}) with {Labels.Of(d, bestRow)} (model prob={bestProb:0.###})");
                    targetRow = bestRow;
                }
            }
            else if (d.Kind == DecisionKind.Rest)
            {
                if (!lowHp)
                {
                    return;
                }
                LegalAction cur = d.Actions[targetRow];
                if (cur.Source.Kind != RefKind.RestOption || cur.Source.RestOption?.OptionId != "SMITH")
                {
                    return;
                }
                foreach (JsonObject? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || item["banned"]?.GetValue<bool>() == true)
                    {
                        continue;
                    }
                    LegalAction la = d.Actions[r];
                    if (la.Source.Kind == RefKind.RestOption && la.Source.RestOption?.OptionId == "HEAL")
                    {
                        LogPolicyGuardOnce(d, targetRow, r, $"autoplay macro guard (HP {curHp}/{maxHp} < {MacroGuardHpRatio:0.##}): replacing Smith with Rest (HEAL row {r})");
                        targetRow = r;
                        return;
                    }
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("macro guard error (keeping original choice): " + e.Message);
        }
    }

    private int ComputeDelayMs(Decision d, int row, ScanResult scan)
    {
        LegalAction a = d.Actions[row];
        if (d.Kind == DecisionKind.Map && a.Verb == Verb.Travel)
        {
            return MapMs;
        }
        if (scan.State == ScanState.Auto)
        {
            return scan.UiOnly ? Math.Max(220, AutoProceedMs * 2 / 3) : AutoProceedMs;
        }
        if (d.Kind == DecisionKind.Combat)
        {
            return a.Verb == Verb.EndTurn ? CombatEndTurnMs : CombatCardMs;
        }
        if (d.Kind == DecisionKind.CardSelect)
        {
            return CardSelectMs;
        }
        return MacroMs;
    }

    private static bool TryGetActiveShop(out NMerchantInventory? inv, out NMerchantButton? button)
    {
        NMerchantRoom? room = NRun.Instance?.MerchantRoom;
        if (room != null && GodotObject.IsInstanceValid(room))
        {
            inv = room.Inventory;
            button = room.MerchantButton;
            return inv != null && GodotObject.IsInstanceValid(inv);
        }
        NFakeMerchant? fake = NRun.Instance?.EventRoom?.CustomEventNode as NFakeMerchant;
        if (fake != null && GodotObject.IsInstanceValid(fake))
        {
            inv = fake.Inventory;
            button = fake.MerchantButton;
            return inv != null && GodotObject.IsInstanceValid(inv);
        }
        inv = null;
        button = null;
        return false;
    }

    private bool NeedsShopInventoryOpen(Verb verb)
    {
        if (verb is Verb.UsePotion or Verb.DiscardPotion)
        {
            return false;
        }
        if (!TryGetActiveShop(out NMerchantInventory? inv, out NMerchantButton? btn) || inv == null)
        {
            return false;
        }
        if (inv.IsOpen)
        {
            _openedShopInventory = inv;
            return false;
        }
        if (verb != Verb.ChooseOption && ReferenceEquals(_openedShopInventory, inv))
        {
            return false;
        }
        return btn != null && GodotObject.IsInstanceValid(btn) && btn.IsEnabled && btn.IsVisibleInTree();
    }

    private bool TryOpenShopInventoryFor(Verb verb)
    {
        if (verb is Verb.UsePotion or Verb.DiscardPotion)
        {
            return false;
        }
        if (!TryGetActiveShop(out NMerchantInventory? inv, out NMerchantButton? btn) || inv == null)
        {
            return false;
        }
        if (inv.IsOpen)
        {
            _openedShopInventory = inv;
            return false;
        }
        if (verb != Verb.ChooseOption && ReferenceEquals(_openedShopInventory, inv))
        {
            return false;
        }
        if (btn == null || !GodotObject.IsInstanceValid(btn) || !btn.IsEnabled || !btn.IsVisibleInTree())
        {
            return false;
        }
        btn.ForceClick();
        Assist.DismissStuckHoverTips(releaseFocus: true);
        _openedShopInventory = inv;
        return true;
    }

    private async Task<bool> WaitUntil(Func<bool> cond, double timeoutSeconds)
    {
        double deadline = Time.GetTicksMsec() / 1000.0 + timeoutSeconds;
        while (true)
        {
            if (CombatOnly)
            {
                throw new OperationCanceledException();
            }
            if (cond())
            {
                return true;
            }
            if (Time.GetTicksMsec() / 1000.0 > deadline)
            {
                return false;
            }
            await Assist.Frames(2);
        }
    }

    private async Task WaitMsResponsive(int totalMs)
    {
        if (totalMs <= 0)
        {
            return;
        }
        double endTick = (double)Time.GetTicksMsec() + totalMs;
        while (Enabled && (double)Time.GetTicksMsec() < endTick)
        {
            if (CombatOnly)
            {
                throw new OperationCanceledException();
            }
            await Assist.Frames(3);
        }
        if (CombatOnly)
        {
            throw new OperationCanceledException();
        }
    }

    private void RecordMenuFailure()
    {
        _menuFailCount++;
        if (MpBotMode)
        {
            // Never permanently kill 24/7 MP Bot on transient Steam/network failures: cap backoff at 30s.
            double delayMs = Math.Min(30_000.0, 5000.0 * (1 << Math.Min(_menuFailCount - 1, 3)));
            _menuBackoffUntilMs = _lastTickMs + delayMs;
            Log.Warn($"autoplay(mp): menu/lobby attempt #{_menuFailCount} failed; retrying in {(int)(delayMs / 1000.0)}s");
            return;
        }
        if (_menuFailCount >= 3)
        {
            TripCircuitBreaker(
                "自动开局已暂停：主菜单连续 3 次启动失败（请检查未揭晓的时间线纪元或存档状态）",
                "Auto-start paused: 3 consecutive main menu launch failures (check Timeline epochs or save state)");
        }
        else
        {
            _menuBackoffUntilMs = _lastTickMs + 5000.0 * _menuFailCount;
        }
    }

    private async Task HandleGameOverAndRestartAsync(bool wasMp)
    {
        try
        {
            _openedShopInventory = null;
            NGameOverScreen? go = null;
            await WaitUntil(() => (go = NOverlayStack.Instance?.Peek() as NGameOverScreen) != null || !RunManager.Instance.IsInProgress, 20);
            if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
            {
                return;
            }
            if (go != null && GodotObject.IsInstanceValid(go))
            {
                NGameOverContinueButton? cont = go._continueButton ?? Assist.FindAll<NGameOverContinueButton>(go).FirstOrDefault();
                if (cont != null && await WaitUntil(() => !GodotObject.IsInstanceValid(go) || (GodotObject.IsInstanceValid(cont) && cont.IsEnabled && cont.IsVisibleInTree()), 20))
                {
                    if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode)) return;
                    if (GodotObject.IsInstanceValid(go) && GodotObject.IsInstanceValid(cont) && cont.IsEnabled && cont.IsVisibleInTree())
                    {
                        cont.ForceClick();
                    }
                }

                // Wait for either Daily mode's LeaderboardButton or the MainMenuButton to become ready.
                NGameOverContinueButton? lbBtn = null;
                NReturnToMainMenuButton? mmBtn = null;
                await WaitUntil(() =>
                {
                    if (!GodotObject.IsInstanceValid(go)) return true;
                    lbBtn = go._leaderboardButton;
                    mmBtn = go._mainMenuButton ?? Assist.FindAll<NReturnToMainMenuButton>(go).FirstOrDefault();
                    bool lbReady = lbBtn != null && GodotObject.IsInstanceValid(lbBtn) && lbBtn.Visible && lbBtn.IsEnabled;
                    bool mmReady = mmBtn != null && GodotObject.IsInstanceValid(mmBtn) && mmBtn.Visible && mmBtn.IsEnabled;
                    return lbReady || mmReady;
                }, 35);
                if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
                {
                    return;
                }
                if (GodotObject.IsInstanceValid(go) && lbBtn != null && GodotObject.IsInstanceValid(lbBtn) && lbBtn.Visible && lbBtn.IsEnabled)
                {
                    lbBtn.ForceClick();
                    await WaitUntil(() =>
                    {
                        if (!GodotObject.IsInstanceValid(go)) return true;
                        mmBtn = go._mainMenuButton ?? Assist.FindAll<NReturnToMainMenuButton>(go).FirstOrDefault();
                        return mmBtn != null && GodotObject.IsInstanceValid(mmBtn) && mmBtn.Visible && mmBtn.IsEnabled;
                    }, 20);
                    if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
                    {
                        return;
                    }
                }
                await WaitMsResponsive(GameOverMs);
                if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
                {
                    return;
                }
                if (GodotObject.IsInstanceValid(go) && mmBtn != null && GodotObject.IsInstanceValid(mmBtn) && mmBtn.IsEnabled && mmBtn.IsVisibleInTree())
                {
                    mmBtn.ForceClick();
                }
            }

            await WaitUntil(() => !RunManager.Instance.IsInProgress, 30);
            await Assist.Frames(25);
            if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
            {
                return;
            }
            if (!CombatOnly && MpBotMode && NModalContainer.Instance?.OpenModal is NErrorPopup postErr)
            {
                TryDismissErrorPopup(postErr);
                await Assist.Frames(10);
            }
            NMainMenu? mm = NGame.Instance?.MainMenu;
            if ((mm == null || !GodotObject.IsInstanceValid(mm) || !mm.IsVisibleInTree()) && NGame.Instance != null && GodotObject.IsInstanceValid(NGame.Instance))
            {
                await NGame.Instance.ReturnToMainMenu();
            }
            if (!await WaitUntil(() => NGame.Instance?.MainMenu is NMainMenu m && GodotObject.IsInstanceValid(m) && m.IsVisibleInTree(), 30))
            {
                Log.Warn("autoplay: timed out waiting for main menu after game over");
                return;
            }
            await Assist.Frames(20);
            if (!Enabled || CombatOnly || (!AutoRestart && !MpBotMode))
            {
                return;
            }
            if (!CombatOnly && MpBotMode && NModalContainer.Instance?.OpenModal is NErrorPopup menuErr)
            {
                TryDismissErrorPopup(menuErr);
                await Assist.Frames(10);
            }
            mm = NGame.Instance?.MainMenu;
            NSubmenu? postSub = mm != null && GodotObject.IsInstanceValid(mm) ? mm.SubmenuStack?.Peek() : null;
            if (postSub is NTimelineScreen)
            {
                Log.Info("autoplay: processing post-run timeline unlocks before relaunching");
                return;
            }
            if (postSub != null && !(MpHost && postSub is NMultiplayerSubmenu or NMultiplayerHostSubmenu))
            {
                Log.Info($"autoplay: main menu submenu ({postSub.GetType().Name}) is open after game over; skipping auto-launch");
                return;
            }
            if (MpHost)
            {
                if (!await LaunchMultiplayerHostOnMenuAsync() && Enabled && !CombatOnly && MpHost)
                {
                    RecordMenuFailure();
                }
            }
            else if (MpSparring)
            {
                Log.Info("autoplay(mp-sparring): returned to main menu; waiting for next Steam invite");
            }
            else if (AutoRestart && !wasMp)
            {
                if (!await LaunchSoloRunOnMenuAsync() && Enabled && !CombatOnly && AutoRestart)
                {
                    RecordMenuFailure();
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            Log.Error("autoplay post-run restart failed: " + e);
            if (Enabled && !CombatOnly && (AutoRestart || MpBotMode))
            {
                RecordMenuFailure();
            }
        }
        finally
        {
            _restarting = false;
        }
    }

    private async Task StartFromMainMenuAsync()
    {
        try
        {
            if (Enabled && !CombatOnly && AutoRestart && !MpBotMode)
            {
                bool started = await LaunchSoloRunOnMenuAsync();
                if (!started && Enabled && !CombatOnly && AutoRestart && !MpBotMode)
                {
                    RecordMenuFailure();
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            Log.Error("autoplay menu start failed: " + e);
            if (Enabled && !CombatOnly && AutoRestart && !MpBotMode)
            {
                RecordMenuFailure();
            }
        }
        finally
        {
            _restarting = false;
        }
    }

    private async Task StartMultiplayerHostFromMainMenuAsync()
    {
        try
        {
            if (Enabled && !CombatOnly && MpHost)
            {
                bool hosted = await LaunchMultiplayerHostOnMenuAsync();
                if (!hosted && Enabled && !CombatOnly && MpHost)
                {
                    RecordMenuFailure();
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            Log.Error("autoplay(mp-host) menu host failed: " + e);
            if (Enabled && !CombatOnly && MpHost)
            {
                RecordMenuFailure();
            }
        }
        finally
        {
            _restarting = false;
        }
    }

    private bool TryHandlePendingSteamInvite(RunState? run, bool isRealGameOver, double nowMs)
    {
        if (!_inviteWatcher.TryPeek(out SteamInvite invite))
        {
            return false;
        }
        // Expire stale invites older than 20s.
        if (System.Environment.TickCount64 - invite.ReceivedMs > 20_000)
        {
            _inviteWatcher.TryTake(out _);
            return false;
        }
        // Deduplicate rapid duplicate notifications for the exact same Steam lobby.
        if (invite.LobbyId == _lastHandledInviteLobbyId && nowMs - _lastHandledInviteMs < 10_000)
        {
            _inviteWatcher.TryTake(out _);
            return false;
        }
        // Check if already connected to that exact lobby.
        NSubmenu? curTop = NGame.Instance?.MainMenu is NMainMenu mm && GodotObject.IsInstanceValid(mm)
            ? mm.SubmenuStack?.Peek()
            : null;
        string? curLobbyRaw = curTop switch
        {
            NCharacterSelectScreen cs when GodotObject.IsInstanceValid(cs) => cs.Lobby?.NetService?.GetRawLobbyIdentifier(),
            NMultiplayerLoadGameScreen ls when GodotObject.IsInstanceValid(ls) => ls._runLobby?.NetService?.GetRawLobbyIdentifier(),
            _ => null,
        };
        if (!string.IsNullOrEmpty(curLobbyRaw) && string.Equals(curLobbyRaw, invite.LobbyId.ToString(), StringComparison.Ordinal))
        {
            _inviteWatcher.TryTake(out _);
            return false;
        }
        // Never ditch live human teammates in an active multiplayer run.
        if (run != null && !isRealGameOver && run.Players.Count > 1)
        {
            int livePeers = RunManager.Instance.RunLobby?.Players?.Count ?? run.Players.Count;
            if (livePeers > 1)
            {
                _inviteWatcher.TryTake(out _);
                Log.Info($"autoplay(mp-invite): ignored invite to lobby {invite.LobbyId} while playing with {livePeers - 1} active teammate(s)");
                return false;
            }
        }
        // Also never ditch a lobby that is already launching a run.
        if (curTop is NCharacterSelectScreen launchingCs && GodotObject.IsInstanceValid(launchingCs)
            && launchingCs.Lobby != null && launchingCs.Lobby.IsAboutToBeginGame())
        {
            _inviteWatcher.TryTake(out _);
            return false;
        }
        if (curTop is NMultiplayerLoadGameScreen launchingLs && GodotObject.IsInstanceValid(launchingLs)
            && launchingLs._runLobby != null && launchingLs._runLobby.IsAboutToBeginGame())
        {
            _inviteWatcher.TryTake(out _);
            return false;
        }

        if (!_inviteWatcher.TryTake(out invite))
        {
            return false;
        }
        _lastHandledInviteLobbyId = invite.LobbyId;
        _lastHandledInviteMs = nowMs;
        _restarting = true;
        _menuSeenMs = -1;
        _pendingSig = 0;
        LobbyStatusText = Labels.Chinese
            ? "联机陪练：收到 Steam 邀请，正在立即加入房间…"
            : "MP Sparring: Steam invite received, joining room…";
        Log.Info($"autoplay(mp-invite): auto-accepting Steam invite to lobby={invite.LobbyId} from={invite.InviterId}");
        _ = AcceptSteamInviteAsync(invite);
        return true;
    }

    private async Task AcceptSteamInviteAsync(SteamInvite invite)
    {
        try
        {
            if (!Enabled || CombatOnly || !MpBotMode)
            {
                return;
            }
            SteamClientConnectionInitializer conn = SteamClientConnectionInitializer.FromLobby(invite.LobbyId);
            ulong? inviter = invite.InviterId != 0 ? invite.InviterId : (ulong?)null;
            Task joinTask = SteamJoinCallbackHandler.JoinToHost(invite.LobbyId, inviter, conn);

            // While JoinToHost runs, auto-confirm any QUIT_AND_JOIN_CONFIRMATION popup (if leaving solo/deserted run)
            // and dismiss first-time multiplayer warning or FTUE popups cleanly.
            double lastClickMs = -10000;
            await WaitUntil(() =>
            {
                if (joinTask.IsCompleted || !Enabled || CombatOnly || !MpBotMode)
                {
                    return true;
                }
                double now = Time.GetTicksMsec();
                if (now - lastClickMs >= 500)
                {
                    object? modal = NModalContainer.Instance?.OpenModal;
                    if (modal is NGenericPopup quitPopup && GodotObject.IsInstanceValid(quitPopup))
                    {
                        NButton? yesBtn = quitPopup._verticalPopup?.YesButton;
                        if (IsButtonClickable(yesBtn))
                        {
                            Log.Info("autoplay(mp-invite): confirming quit-and-join popup");
                            yesBtn!.ForceClick();
                            lastClickMs = now;
                        }
                    }
                    else if (modal is NMultiplayerWarningPopup && TryDismissMpWarningPopup())
                    {
                        lastClickMs = now;
                    }
                    else if (modal is NFtue && Assist.TryDismissFtueModal())
                    {
                        lastClickMs = now;
                    }
                }
                return false;
            }, 35);

            if (joinTask.IsCompleted)
            {
                await joinTask;
            }
            _configuredLobby = null;
            _trackedHostLobby = null;
            _hostFollower.Reset();
            _mpLobbySeenMs = -1;
            Log.Info($"autoplay(mp-invite): finished join flow for lobby={invite.LobbyId}");
        }
        catch (OperationCanceledException) { }
        catch (Exception e)
        {
            Log.Warn("autoplay(mp-invite) join failed: " + e.Message);
        }
        finally
        {
            _restarting = false;
        }
    }

    private static bool TryGetLocalLobbyPlayer(StartRunLobby lobby, out StartRunLobbyPlayer local)
    {
        if (lobby.Players != null && lobby.NetService != null)
        {
            ulong myId = lobby.NetService.NetId;
            for (int i = 0; i < lobby.Players.Count; i++)
            {
                if (lobby.Players[i].id == myId)
                {
                    local = lobby.Players[i];
                    return true;
                }
            }
        }
        local = default;
        return false;
    }

    private static bool TryGetHostLobbyPlayer(StartRunLobby lobby, ulong myId, out StartRunLobbyPlayer host)
    {
        if (lobby.Players != null)
        {
            ulong hostId = lobby.NetService is NetClientGameService nc && nc.HostNetId != 0
                ? nc.HostNetId
                : 0UL;
            if (hostId != 0 && hostId != myId)
            {
                for (int i = 0; i < lobby.Players.Count; i++)
                {
                    if (lobby.Players[i].id == hostId)
                    {
                        host = lobby.Players[i];
                        return true;
                    }
                }
            }
            for (int i = 0; i < lobby.Players.Count; i++)
            {
                if (lobby.Players[i].slotId == 0 && lobby.Players[i].id != myId)
                {
                    host = lobby.Players[i];
                    return true;
                }
            }
            for (int i = 0; i < lobby.Players.Count; i++)
            {
                if (lobby.Players[i].id != myId)
                {
                    host = lobby.Players[i];
                    return true;
                }
            }
        }
        host = default;
        return false;
    }

    private static string? GetCurrentSelectedCharacterId(NCharacterSelectScreen screen, StartRunLobbyPlayer local)
    {
        if (screen._selectedButton != null && GodotObject.IsInstanceValid(screen._selectedButton))
        {
            if (screen._selectedButton.Character?.Id != null && !string.IsNullOrWhiteSpace(screen._selectedButton.Character.Id.Entry))
            {
                return screen._selectedButton.Character.Id.Entry.Trim().ToUpperInvariant();
            }
            if (screen._selectedButton.IsRandom)
            {
                return "RANDOM_CHARACTER";
            }
        }
        string? entry = local.character?.Id.Entry;
        return string.IsNullOrWhiteSpace(entry) ? null : entry.Trim().ToUpperInvariant();
    }

    private static bool TryFindUnlockedCharButton(NCharacterSelectScreen screen, string? targetChar, out NCharacterSelectButton? btn)
    {
        btn = null;
        if (string.IsNullOrWhiteSpace(targetChar))
        {
            return false;
        }
        Node? container = screen._charButtonContainer ?? screen.GetNodeOrNull("CharSelectButtons/ButtonContainer");
        if (container == null || !GodotObject.IsInstanceValid(container))
        {
            return false;
        }
        bool wantRandom = string.Equals(targetChar, "RANDOM_CHARACTER", StringComparison.OrdinalIgnoreCase);
        btn = Assist.FindAll<NCharacterSelectButton>(container)
            .FirstOrDefault(b => GodotObject.IsInstanceValid(b) && b.Visible && !b.IsLocked
                && ((b.Character != null && string.Equals(b.Character.Id.Entry, targetChar, StringComparison.OrdinalIgnoreCase))
                    || (wantRandom && b.IsRandom)));
        return btn != null;
    }

    private static bool IsButtonClickable(NButton? btn) =>
        btn != null && GodotObject.IsInstanceValid(btn) && btn.Visible && btn.IsVisibleInTree() && btn.IsEnabled;

    private static bool TryDismissMpWarningPopup()
    {
        try
        {
            if (NModalContainer.Instance?.OpenModal is not NMultiplayerWarningPopup warn
                || !GodotObject.IsInstanceValid(warn)
                || warn.IsQueuedForDeletion())
            {
                return false;
            }
            // IL-verified: YesButton = OnBackButtonPressed (aborts), NoButton = OnIgnoreButtonPressed (proceeds).
            NButton? proceedBtn = warn._verticalPopup?.NoButton;
            if (!IsButtonClickable(proceedBtn))
            {
                return false;
            }
            Log.Info("autoplay(mp): dismissing NMultiplayerWarningPopup via Ignore (NoButton)");
            proceedBtn!.ForceClick();
            Assist.DismissStuckHoverTips(releaseFocus: true);
            return true;
        }
        catch (Exception e)
        {
            Log.Warn("TryDismissMpWarningPopup failed: " + e.Message);
            return false;
        }
    }

    private static bool TryDismissErrorPopup(NErrorPopup err)
    {
        try
        {
            if (!GodotObject.IsInstanceValid(err) || err.IsQueuedForDeletion())
            {
                return false;
            }
            // IL-verified: when _showReportBugButton is true, YesButton opens feedback screen and NoButton cancels;
            // when _showReportBugButton is false, YesButton is OK and NoButton is hidden.
            NButton? closeBtn = err._showReportBugButton
                ? err._verticalPopup?.NoButton
                : err._verticalPopup?.YesButton;
            if (!IsButtonClickable(closeBtn))
            {
                return false;
            }
            Log.Info($"autoplay(mp): dismissing NErrorPopup ({err._title})");
            closeBtn!.ForceClick();
            Assist.DismissStuckHoverTips(releaseFocus: true);
            return true;
        }
        catch (Exception e)
        {
            Log.Warn("TryDismissErrorPopup failed: " + e.Message);
            return false;
        }
    }

    private void TickTimeline(NTimelineScreen screen, double nowMs)
    {
        bool zh = Labels.Chinese;
        LobbyStatusText = zh ? "正在确认通关解锁，完成后自动重开…" : "Confirming timeline unlocks before relaunching…";
        if (nowMs - _lastTimelineActionMs < 650)
        {
            return;
        }

        if (screen.CurrentUnlockScreen is { } unlock && GodotObject.IsInstanceValid(unlock) && unlock.IsVisibleInTree())
        {
            TryTimelineClick(unlock.GetNodeOrNull<NUnlockConfirmButton>("ConfirmButton"),
                zh ? "确认解锁奖励" : "confirm unlock reward", nowMs);
            return;
        }

        NTimelineTutorial? tutorial = Assist.FindAll<NTimelineTutorial>(screen).FirstOrDefault(Assist.Clickable);
        if (tutorial != null)
        {
            TryTimelineClick(Assist.FindAll<NAcknowledgeButton>(tutorial).FirstOrDefault(IsButtonClickable),
                zh ? "确认时间线教程" : "acknowledge timeline tutorial", nowMs);
            return;
        }

        NEpochInspectScreen? inspect = screen.GetNodeOrNull<NEpochInspectScreen>("%EpochInspectScreen");
        if (inspect != null && inspect.IsVisibleInTree())
        {
            TryTimelineClick(inspect.GetNodeOrNull<NCloseButton>("%CloseButton"),
                zh ? "继续解锁剧情" : "continue epoch reveal", nowMs);
            return;
        }

        NEpochSlot? pending = Assist.FindAll<NEpochSlot>(screen)
            .FirstOrDefault(slot => slot.State == EpochSlotState.Obtained && slot.HasSpawned && IsButtonClickable(slot));
        if (pending != null)
        {
            TryTimelineClick(pending, $"{(zh ? "解锁节点" : "reveal epoch")} {pending.model.Id}", nowMs);
            return;
        }

        if (nowMs - _lastTimelineActionMs >= 2000)
        {
            NBackButton? backBtn = screen.GetNodeOrNull<NBackButton>("BackButton")
                ?? screen.GetNodeOrNull<NBackButton>("%BackButton")
                ?? Assist.FindAll<NBackButton>(screen).FirstOrDefault(b => IsButtonClickable(b));
            if (TryTimelineClick(backBtn,
                zh ? "解锁完成，返回主菜单" : "timeline complete; return to main menu", nowMs))
            {
                LobbyStatusText = zh ? "通关解锁已确认，准备自动重开…" : "Timeline complete; preparing to relaunch…";
            }
        }
    }

    private bool TryTimelineClick(NButton? button, string description, double nowMs)
    {
        if (!IsButtonClickable(button))
        {
            return false;
        }
        Log.Info("autoplay(timeline): " + description);
        button!.ForceClick();
        Assist.DismissStuckHoverTips(releaseFocus: true);
        _lastTimelineActionMs = nowMs;
        return true;
    }

    private void TickMultiplayerCharSelectLobby(NCharacterSelectScreen screen, StartRunLobby lobby, double nowMs)
    {
        bool zh = Labels.Chinese;
        if (lobby.NetService == null || !lobby.NetService.IsConnected)
        {
            LobbyStatusText = zh ? "联机陪练：等待联机大厅就绪…" : "MP Bot: connecting lobby…";
            if (!CombatOnly && MpBotMode && NModalContainer.Instance?.OpenModal == null)
            {
                if (_mpLobbyDisconnectedSinceMs < 0)
                {
                    _mpLobbyDisconnectedSinceMs = nowMs;
                }
                else if (nowMs - _mpLobbyDisconnectedSinceMs >= 15_000)
                {
                    _mpLobbyDisconnectedSinceMs = nowMs - 10_000;
                    if (IsButtonClickable(screen._backButton))
                    {
                        Log.Warn("autoplay(mp): multiplayer lobby disconnected for 15s; leaving zombie lobby");
                        screen._backButton!.ForceClick();
                    }
                }
            }
            return;
        }
        _mpLobbyDisconnectedSinceMs = -1;
        if (!TryGetLocalLobbyPlayer(lobby, out StartRunLobbyPlayer local))
        {
            LobbyStatusText = zh ? "联机陪练：同步大厅席位中…" : "MP Bot: syncing lobby slot…";
            return;
        }

        int count = lobby.Players.Count;
        int readyCount = 0;
        for (int i = 0; i < count; i++)
        {
            if (lobby.Players[i].isReady)
            {
                readyCount++;
            }
        }
        int maxPlayers = lobby._maxPlayers > 0 ? lobby._maxPlayers : 4;
        bool isHost = lobby.NetService.Type == NetGameType.Host;

        if (lobby.IsAboutToBeginGame())
        {
            LobbyStatusText = zh
                ? $"联机陪练：全员就绪 ({count}/{maxPlayers})，正在进入高塔…"
                : $"MP Lobby: all ready ({count}/{maxPlayers}), embarking…";
            return;
        }

        // Client Sparring / Host-Follow Character Selection (Lag-by-1 State Machine):
        // - First host pick H0 -> bot picks H0 ("房主选什么你也选什么")
        // - Host switches H0 -> H1 -> bot stays on H0 ("房主换一个后你先不换")
        // - Host switches H1 -> H2 -> bot moves to H1 ("再换一个的话你换到上一个")
        if (!isHost && MpBotMode)
        {
            if (!ReferenceEquals(_trackedHostLobby, lobby))
            {
                _trackedHostLobby = lobby;
                _hostFollower.Reset();
            }

            bool hasHost = TryGetHostLobbyPlayer(lobby, lobby.NetService.NetId, out StartRunLobbyPlayer hostPlayer);
            if (hasHost && hostPlayer.character?.Id != null)
            {
                string? prevDesired = _hostFollower.DesiredBotCharacter;
                if (_hostFollower.ObserveHost(hostPlayer.character.Id.Entry, nowMs))
                {
                    Log.Info($"autoplay(mp-follow): host={_hostFollower.LastHostCharacter} -> bot target={_hostFollower.DesiredBotCharacter} (was {prevDesired ?? "none"})");
                }
            }

            string? desiredChar = _hostFollower.DesiredBotCharacter;
            string? currentChar = GetCurrentSelectedCharacterId(screen, local);
            string hostLabel = !string.IsNullOrEmpty(_hostFollower.LastHostCharacter)
                ? Labels.CharacterName(_hostFollower.LastHostCharacter)
                : (zh ? "等待中" : "?");
            string botLabel = !string.IsNullOrEmpty(currentChar ?? desiredChar)
                ? Labels.CharacterName(currentChar ?? desiredChar!)
                : "?";

            bool needCharSwitch = !string.IsNullOrEmpty(desiredChar)
                && !string.Equals(currentChar, desiredChar, StringComparison.OrdinalIgnoreCase)
                && TryFindUnlockedCharButton(screen, desiredChar, out NCharacterSelectButton? targetBtn);

            if (needCharSwitch)
            {
                LobbyStatusText = zh
                    ? $"联机陪练 · 房主[{hostLabel}] → AI切换[{Labels.CharacterName(desiredChar!)}]"
                    : $"MP Follow · Host[{hostLabel}] -> AI[{Labels.CharacterName(desiredChar!)}]";

                if (NModalContainer.Instance?.OpenModal != null || SaveManager.Instance?.Progress?.PendingCharacterUnlock != ModelId.none)
                {
                    return;
                }
                if (_mpLobbySeenMs < 0)
                {
                    _mpLobbySeenMs = nowMs;
                    _mpLobbyReadyAtMs = nowMs + 600;
                    return;
                }
                if (nowMs < _mpLobbyReadyAtMs)
                {
                    return;
                }
                if (local.isReady)
                {
                    if (IsButtonClickable(screen._unreadyButton))
                    {
                        Log.Info($"autoplay(mp-follow): unreadying to follow host's previous character -> {desiredChar}");
                        screen._unreadyButton!.ForceClick();
                        Assist.DismissStuckHoverTips(releaseFocus: true);
                        _mpLobbyReadyAtMs = nowMs + 350;
                    }
                    return;
                }
                if (TryFindUnlockedCharButton(screen, desiredChar, out NCharacterSelectButton? btnToSelect) && btnToSelect != null && btnToSelect.IsEnabled)
                {
                    Log.Info($"autoplay(mp-follow): selecting character {desiredChar} (host={_hostFollower.LastHostCharacter})");
                    btnToSelect.Select();
                    Assist.DismissStuckHoverTips(releaseFocus: true);
                    _mpLobbyReadyAtMs = nowMs + 450;
                }
                return;
            }

            if (local.isReady)
            {
                LobbyStatusText = zh
                    ? $"联机陪练 · 房主[{hostLabel}] · AI[{botLabel}] · 已准备 ({readyCount}/{count})"
                    : $"MP Follow · Host[{hostLabel}] · AI[{botLabel}] · Ready ({readyCount}/{count})";
                return;
            }

            LobbyStatusText = zh
                ? $"联机陪练 · 房主[{hostLabel}] · AI[{botLabel}] · 准备中 ({readyCount}/{count})…"
                : $"MP Follow · Host[{hostLabel}] · AI[{botLabel}] · Readying ({readyCount}/{count})…";

            if (NModalContainer.Instance?.OpenModal != null || SaveManager.Instance?.Progress?.PendingCharacterUnlock != ModelId.none)
            {
                return;
            }
            if (_mpLobbySeenMs < 0)
            {
                _mpLobbySeenMs = nowMs;
                _mpLobbyReadyAtMs = nowMs + 800;
                return;
            }
            if (nowMs < _mpLobbyReadyAtMs)
            {
                return;
            }
            // Brief debounce while host is actively cycling characters; ready promptly once host settles or readies up.
            double settleMs = (hasHost && hostPlayer.isReady) ? 350 : 1200;
            if (_hostFollower.LastHostChangeMs >= 0 && nowMs - _hostFollower.LastHostChangeMs < settleMs)
            {
                return;
            }
            NButton? clientEmbark = screen._embarkButton ?? screen.GetNodeOrNull<NButton>("ConfirmButton");
            if (IsButtonClickable(clientEmbark))
            {
                Log.Info($"autoplay(mp-follow): marking Ready as {currentChar ?? "default"} (host={_hostFollower.LastHostCharacter}, players={count}/{maxPlayers})");
                clientEmbark!.ForceClick();
                Assist.DismissStuckHoverTips(releaseFocus: true);
                _mpLobbyReadyAtMs = nowMs + 2000;
            }
            return;
        }

        // Host mode (or generic AutoRestart client mode)
        if (local.isReady)
        {
            LobbyStatusText = count <= 1
                ? (zh
                    ? $"联机陪练房已开启 · 已准备，等待玩家加入 (1/{maxPlayers})"
                    : $"MP Auto-Host open · Ready, waiting for players (1/{maxPlayers})")
                : (zh
                    ? $"联机陪练房 · 已准备，等待队友就绪 ({readyCount}/{count})"
                    : $"MP Lobby · Ready, waiting for teammates ({readyCount}/{count})");
            return;
        }

        LobbyStatusText = zh
            ? $"联机陪练房 · 自动选角并准备中 ({count}/{maxPlayers})…"
            : $"MP Lobby · selecting character & readying ({count}/{maxPlayers})…";

        if (!MpBotMode && !AutoRestart)
        {
            return;
        }
        if (NModalContainer.Instance?.OpenModal != null)
        {
            return;
        }
        if (SaveManager.Instance?.Progress?.PendingCharacterUnlock != ModelId.none)
        {
            return;
        }

        if (_mpLobbySeenMs < 0)
        {
            _mpLobbySeenMs = nowMs;
            _mpLobbyReadyAtMs = nowMs + 900;
            return;
        }
        if (nowMs - _mpLobbySeenMs < 900)
        {
            return;
        }

        if (!ReferenceEquals(_configuredLobby, lobby))
        {
            _configuredLobby = lobby;
            string? targetChar = string.Equals(Character, "AUTO", StringComparison.OrdinalIgnoreCase)
                ? (!string.IsNullOrEmpty(_lastRunCharacter) ? _lastRunCharacter : null)
                : Character;
            if (!string.IsNullOrEmpty(targetChar))
            {
                string? currentChar = GetCurrentSelectedCharacterId(screen, local);
                if (!string.Equals(currentChar, targetChar, StringComparison.OrdinalIgnoreCase))
                {
                    if (TryFindUnlockedCharButton(screen, targetChar, out NCharacterSelectButton? btn) && btn != null)
                    {
                        Log.Info($"autoplay(mp): selecting character {targetChar} in lobby");
                        btn.Select();
                    }
                    else
                    {
                        Log.Warn($"autoplay(mp): target character '{targetChar}' is locked or unavailable; keeping current");
                    }
                }
            }
            if (isHost)
            {
                int targetAscCfg = Ascension < 0 ? _lastRunAscension : Ascension;
                if (targetAscCfg >= 0)
                {
                    int targetAsc = Math.Clamp(targetAscCfg, 0, Math.Max(0, lobby.MaxAscension));
                    if (lobby.Ascension != targetAsc)
                    {
                        Log.Info($"autoplay(mp-host): syncing lobby ascension -> A{targetAsc}");
                        lobby.SyncAscensionChange(targetAsc);
                    }
                }
            }
            _mpLobbyReadyAtMs = nowMs + 600;
            return;
        }

        if (nowMs < _mpLobbyReadyAtMs)
        {
            return;
        }
        NButton? embark = screen._embarkButton ?? screen.GetNodeOrNull<NButton>("ConfirmButton");
        if (IsButtonClickable(embark) && (!isHost || count >= 2))
        {
            Log.Info($"autoplay(mp): marking Ready in multiplayer lobby (host={isHost}, players={count}/{maxPlayers}, asc=A{lobby.Ascension})");
            embark!.ForceClick();
            Assist.DismissStuckHoverTips(releaseFocus: true);
            _mpLobbyReadyAtMs = nowMs + 2000;
        }
    }

    private void TickMultiplayerLoadLobby(NMultiplayerLoadGameScreen screen, LoadRunLobby lobby, double nowMs)
    {
        bool zh = Labels.Chinese;
        if (lobby.NetService == null || !lobby.NetService.IsConnected)
        {
            LobbyStatusText = zh ? "联机读档房：连接中…" : "MP Load Lobby: connecting…";
            return;
        }
        ulong myId = lobby.NetService.NetId;
        bool myReady = lobby.IsPlayerReady(myId);
        int count = lobby.Players?.Count ?? 1;
        if (lobby.IsAboutToBeginGame())
        {
            LobbyStatusText = zh ? $"联机读档房：全员就绪 ({count})，正在载入对局…" : $"MP Load Lobby: all ready ({count}), loading…";
            return;
        }
        if (myReady)
        {
            LobbyStatusText = zh ? $"联机读档房 · 已准备，等待队友加入/准备 ({count})" : $"MP Load Lobby · Ready, waiting for teammates ({count})";
            return;
        }
        LobbyStatusText = zh ? $"联机读档房 · 自动准备中 ({count})…" : $"MP Load Lobby · readying ({count})…";
        if ((!MpBotMode && !AutoRestart) || NModalContainer.Instance?.OpenModal != null)
        {
            return;
        }
        if (_mpLobbySeenMs < 0)
        {
            _mpLobbySeenMs = nowMs;
            _mpLobbyReadyAtMs = nowMs + 900;
            return;
        }
        if (nowMs < _mpLobbyReadyAtMs)
        {
            return;
        }
        NButton? confirm = screen._confirmButton ?? screen.GetNodeOrNull<NButton>("ConfirmButton");
        if (IsButtonClickable(confirm))
        {
            Log.Info($"autoplay(mp): marking Ready in multiplayer load lobby (players={count})");
            confirm!.ForceClick();
            Assist.DismissStuckHoverTips(releaseFocus: true);
            _mpLobbyReadyAtMs = nowMs + 2000;
        }
    }

    private async Task<bool> LaunchMultiplayerHostOnMenuAsync()
    {
        NMainMenu? mm = NGame.Instance?.MainMenu;
        if (mm == null || !GodotObject.IsInstanceValid(mm) || !mm.IsVisibleInTree())
        {
            return false;
        }
        if (NModalContainer.Instance?.OpenModal is NMultiplayerWarningPopup)
        {
            TryDismissMpWarningPopup();
            await Assist.Frames(6);
        }
        if (NModalContainer.Instance?.OpenModal != null)
        {
            return false;
        }

        NSubmenu? top = mm.SubmenuStack?.Peek();
        if (top is NCharacterSelectScreen alreadyCs && GodotObject.IsInstanceValid(alreadyCs)
            && alreadyCs.Lobby?.NetService?.Type.IsMultiplayer() == true
            && alreadyCs.Lobby.NetService.IsConnected)
        {
            _menuFailCount = 0;
            return true;
        }
        if (top is NMultiplayerLoadGameScreen)
        {
            _menuFailCount = 0;
            return true;
        }

        double lastModalClickMs = -10000;
        void TryDismissTransientModals()
        {
            double now = Time.GetTicksMsec();
            if (now - lastModalClickMs < 600)
            {
                return;
            }
            if (NModalContainer.Instance?.OpenModal is NMultiplayerWarningPopup && TryDismissMpWarningPopup())
            {
                lastModalClickMs = now;
            }
            else if (NModalContainer.Instance?.OpenModal is NFtue && Assist.TryDismissFtueModal())
            {
                lastModalClickMs = now;
            }
        }

        // Step 1: From clean Main Menu -> click Multiplayer button.
        if (top == null)
        {
            NButton? mpBtn = mm._multiplayerButton ?? mm.GetNodeOrNull<NButton>("MainMenuTextButtons/MultiplayerButton");
            if (!IsButtonClickable(mpBtn))
            {
                Log.Warn("autoplay(mp-host): MultiplayerButton not available or disabled on main menu");
                return false;
            }
            LobbyStatusText = Labels.Chinese ? "联机陪练：正在打开多人大厅…" : "MP Host: opening Multiplayer menu…";
            Log.Info("autoplay(mp-host): clicking MultiplayerButton on main menu");
            mpBtn!.ForceClick();

            bool openedMp = await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(mm) || !Enabled || CombatOnly || !MpHost) return true;
                TryDismissTransientModals();
                return mm.SubmenuStack?.Peek() is NMultiplayerSubmenu or NMultiplayerHostSubmenu or NCharacterSelectScreen
                    || NModalContainer.Instance?.OpenModal is NErrorPopup;
            }, 15);
            if (!openedMp || !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(mm))
            {
                return false;
            }
            if (NModalContainer.Instance?.OpenModal is NErrorPopup)
            {
                return false;
            }
            await Assist.Frames(6);
            top = mm.SubmenuStack?.Peek();
        }

        // Step 2: On NMultiplayerSubmenu -> resume an existing run or click Host.
        if (top is NMultiplayerSubmenu mpSub && GodotObject.IsInstanceValid(mpSub))
        {
            bool buttonsReady = await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(mpSub) || !Enabled || CombatOnly || !MpHost) return true;
                TryDismissTransientModals();
                if (mpSub._loadingOverlay != null && GodotObject.IsInstanceValid(mpSub._loadingOverlay) && mpSub._loadingOverlay.Visible)
                {
                    return false;
                }
                return IsButtonClickable(mpSub._hostButton) || IsButtonClickable(mpSub._loadButton) || IsButtonClickable(mpSub._abandonButton);
            }, 12);
            if (!buttonsReady || !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(mpSub))
            {
                return false;
            }

            if (!IsButtonClickable(mpSub._hostButton) && IsButtonClickable(mpSub._loadButton))
            {
                LobbyStatusText = Labels.Chinese ? "联机陪练：读取多人存档…" : "MP Host: resuming saved multiplayer run…";
                Log.Info("autoplay(mp-host): resuming saved multiplayer run through the load lobby");
                mpSub._loadButton!.ForceClick();
                bool loadOpened = await WaitUntil(() =>
                    !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(mm)
                    || mm.SubmenuStack?.Peek() is NMultiplayerLoadGameScreen
                    || NModalContainer.Instance?.OpenModal is NErrorPopup, 15);
                return loadOpened && Enabled && !CombatOnly && MpHost && mm.SubmenuStack?.Peek() is NMultiplayerLoadGameScreen;
            }

            if (!IsButtonClickable(mpSub._hostButton))
            {
                Log.Warn("autoplay(mp-host): Host button not clickable on NMultiplayerSubmenu");
                return false;
            }
            LobbyStatusText = Labels.Chinese ? "联机陪练：选择创建房间…" : "MP Host: opening Host options…";
            Log.Info("autoplay(mp-host): clicking Host button on NMultiplayerSubmenu");
            mpSub._hostButton!.ForceClick();

            bool advanced = await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(mm) || !Enabled || CombatOnly || !MpHost) return true;
                TryDismissTransientModals();
                NSubmenu? cur = mm.SubmenuStack?.Peek();
                if (cur is NMultiplayerHostSubmenu) return true;
                if (cur is NCharacterSelectScreen cs && GodotObject.IsInstanceValid(cs)
                    && cs.Lobby?.NetService?.Type.IsMultiplayer() == true && cs.Lobby.NetService.IsConnected)
                {
                    return true;
                }
                return NModalContainer.Instance?.OpenModal is NErrorPopup;
            }, 25);
            if (!advanced || !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(mm))
            {
                return false;
            }
            if (NModalContainer.Instance?.OpenModal is NErrorPopup)
            {
                return false;
            }
            await Assist.Frames(6);
            top = mm.SubmenuStack?.Peek();
        }

        // Step 3: On NMultiplayerHostSubmenu -> click Standard to create a Steam lobby.
        if (top is NMultiplayerHostSubmenu hostSub && GodotObject.IsInstanceValid(hostSub))
        {
            bool stdReady = await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(hostSub) || !Enabled || CombatOnly || !MpHost) return true;
                TryDismissTransientModals();
                if (hostSub._loadingOverlay != null && GodotObject.IsInstanceValid(hostSub._loadingOverlay) && hostSub._loadingOverlay.Visible)
                {
                    return false;
                }
                return IsButtonClickable(hostSub._standardButton);
            }, 12);
            if (!stdReady || !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(hostSub) || !IsButtonClickable(hostSub._standardButton))
            {
                return false;
            }
            LobbyStatusText = Labels.Chinese ? "联机陪练：正在创建 Steam 标准联机房…" : "MP Host: creating Standard Steam lobby…";
            Log.Info("autoplay(mp-host): clicking Standard button on NMultiplayerHostSubmenu");
            hostSub._standardButton!.ForceClick();

            bool lobbyOpened = await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(mm) || !Enabled || CombatOnly || !MpHost) return true;
                TryDismissTransientModals();
                if (NModalContainer.Instance?.OpenModal is NErrorPopup) return true;
                return mm.SubmenuStack?.Peek() is NCharacterSelectScreen cs
                    && GodotObject.IsInstanceValid(cs)
                    && cs.Lobby?.NetService?.Type.IsMultiplayer() == true
                    && cs.Lobby.NetService.IsConnected;
            }, 30);
            if (!lobbyOpened || !Enabled || CombatOnly || !MpHost || !GodotObject.IsInstanceValid(mm))
            {
                return false;
            }
            if (NModalContainer.Instance?.OpenModal is NErrorPopup)
            {
                return false;
            }
            await Assist.Frames(6);
            top = mm.SubmenuStack?.Peek();
        }

        if (top is NCharacterSelectScreen readyCs && GodotObject.IsInstanceValid(readyCs)
            && readyCs.Lobby?.NetService?.Type.IsMultiplayer() == true
            && readyCs.Lobby.NetService.IsConnected)
        {
            _menuFailCount = 0;
            _menuBackoffUntilMs = 0;
            _configuredLobby = null;
            _mpLobbySeenMs = -1;
            Log.Info("autoplay(mp-host): Steam multiplayer room created successfully; waiting for players to join");
            return true;
        }

        Log.Warn($"autoplay(mp-host): failed to reach connected multiplayer lobby (top={top?.GetType().Name ?? "null"})");
        return false;
    }

    private async Task<bool> LaunchSoloRunOnMenuAsync()
    {
        NMainMenu? mm = NGame.Instance?.MainMenu;
        if (mm == null || !GodotObject.IsInstanceValid(mm) || !mm.IsVisibleInTree())
        {
            return false;
        }
        if ((mm.SubmenuStack?.SubmenusOpen ?? false) || NModalContainer.Instance?.OpenModal != null)
        {
            return false;
        }

        // Safe save protection: if an existing saved run is present, resume it instead of abandoning it.
        NButton? contBtn = mm.GetNodeOrNull<NButton>("MainMenuTextButtons/ContinueButton");
        if (contBtn != null && GodotObject.IsInstanceValid(contBtn) && contBtn.Visible && contBtn.IsEnabled)
        {
            Log.Info("autoplay: resuming existing saved run via ContinueButton");
            contBtn.ForceClick();
            bool resumed = await WaitUntil(() =>
                (RunManager.Instance.IsInProgress && RunManager.Instance.DebugOnlyGetState()?.CurrentRoom != null && !RunManager.Instance.IsChangingRooms)
                || NModalContainer.Instance?.OpenModal != null, 45);
            await Assist.Frames(10);
            if (resumed && RunManager.Instance.IsInProgress)
            {
                _menuFailCount = 0;
                return true;
            }
            Log.Warn("autoplay: ContinueButton failed to resume saved run");
            return false;
        }

        NButton? spBtn = mm.GetNodeOrNull<NButton>("MainMenuTextButtons/SingleplayerButton");
        if (spBtn == null || !GodotObject.IsInstanceValid(spBtn) || !spBtn.Visible || !spBtn.IsEnabled)
        {
            Log.Warn("autoplay: SingleplayerButton not available or disabled on main menu (unrevealed epochs / locked state)");
            return false;
        }
        string? targetChar = string.Equals(Character, "AUTO", StringComparison.OrdinalIgnoreCase)
            ? (!string.IsNullOrEmpty(_lastRunCharacter) ? _lastRunCharacter : null)
            : Character;
        int targetAscCfg = Ascension < 0 ? _lastRunAscension : Ascension;
        bool wantDread = string.Equals(RestartGameMode, "DREAD", StringComparison.OrdinalIgnoreCase)
            || (string.Equals(RestartGameMode, "AUTO", StringComparison.OrdinalIgnoreCase) && _lastRunGameMode == GameMode.Dread);
        bool wantDaily = string.Equals(RestartGameMode, "DAILY", StringComparison.OrdinalIgnoreCase)
            || (string.Equals(RestartGameMode, "AUTO", StringComparison.OrdinalIgnoreCase) && _lastRunGameMode == GameMode.Daily);
        string launchModeLabel = wantDaily ? "Daily" : (wantDread ? "Dread" : "Standard");

        Log.Info($"autoplay: starting new solo run (mode={launchModeLabel} char={targetChar ?? "KEEP_CURRENT"} asc={(wantDread ? "A10(Dread)" : (targetAscCfg >= 0 ? "A" + targetAscCfg : "KEEP_CURRENT"))} rotating={_lastRunRotatingDread})");
        spBtn.ForceClick();

        NCharacterSelectScreen? charSel = null;
        NSingleplayerSubmenu? spSubmenu = null;
        NButton? standard = null;
        bool opened = await WaitUntil(() =>
        {
            if (!GodotObject.IsInstanceValid(mm)) return true;
            charSel = FindCharacterSelectScreen(mm);
            spSubmenu = FindSingleplayerSubmenu(mm);
            standard = spSubmenu?._standardButton
                ?? spSubmenu?.GetNodeOrNull<NButton>("%StandardButton")
                ?? mm.GetNodeOrNull<Control>("Submenus/SingleplayerSubmenu")?.GetNodeOrNull<NButton>("%StandardButton");
            return (charSel != null && GodotObject.IsInstanceValid(charSel) && charSel.Visible)
                || (standard != null && GodotObject.IsInstanceValid(standard) && standard.Visible);
        }, 15);
        if (!opened || !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(mm))
        {
            return false;
        }
        bool charSelVisible = charSel != null && GodotObject.IsInstanceValid(charSel) && charSel.Visible;
        if (!charSelVisible)
        {
            if (wantDaily)
            {
                bool dailyLaunched = await TryLaunchDailyFromSubmenuAsync(mm, spSubmenu, targetChar);
                if (dailyLaunched)
                {
                    return true;
                }
                spSubmenu = FindSingleplayerSubmenu(mm);
                standard = spSubmenu?._standardButton
                    ?? spSubmenu?.GetNodeOrNull<NButton>("%StandardButton")
                    ?? mm.GetNodeOrNull<Control>("Submenus/SingleplayerSubmenu")?.GetNodeOrNull<NButton>("%StandardButton");
                if (spSubmenu == null || !GodotObject.IsInstanceValid(spSubmenu) || !spSubmenu.Visible || standard == null)
                {
                    return false;
                }
                wantDread = false;
            }
            if (wantDread)
            {
                NButton? dreadBtn = spSubmenu?._dreadButton
                    ?? spSubmenu?.GetNodeOrNull<NButton>("%DreadButton")
                    ?? mm.GetNodeOrNull<Control>("Submenus/SingleplayerSubmenu")?.GetNodeOrNull<NButton>("%DreadButton");
                if (dreadBtn != null && GodotObject.IsInstanceValid(dreadBtn) && dreadBtn.Visible && dreadBtn.IsEnabled)
                {
                    dreadBtn.ForceClick();
                    NDreadScreen? dreadScreen = null;
                    bool dreadOpened = await WaitUntil(() =>
                    {
                        if (!GodotObject.IsInstanceValid(mm)) return true;
                        dreadScreen = FindDreadScreen(mm);
                        return dreadScreen != null && GodotObject.IsInstanceValid(dreadScreen) && dreadScreen.Visible;
                    }, 15);
                    if (!dreadOpened || !Enabled || CombatOnly || !AutoRestart || dreadScreen == null || !GodotObject.IsInstanceValid(dreadScreen))
                    {
                        return false;
                    }
                    return await LaunchDreadRunScreenAsync(dreadScreen, targetChar);
                }
                Log.Warn("autoplay: Dread mode is locked or unavailable on SingleplayerSubmenu; falling back to Standard mode");
            }
            if (standard != null && GodotObject.IsInstanceValid(standard))
            {
                standard.ForceClick();
                if (!await WaitUntil(() => !GodotObject.IsInstanceValid(mm) || (FindCharacterSelectScreen(mm)?.Visible ?? false), 15))
                {
                    return false;
                }
            }
        }
        if (!GodotObject.IsInstanceValid(mm))
        {
            return false;
        }

        NCharacterSelectScreen? screen = FindCharacterSelectScreen(mm);
        if (screen == null || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        // Wait for any pending character unlock animation on CharacterSelectScreen to finish.
        await WaitUntil(() =>
            !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen)
            || SaveManager.Instance?.Progress?.PendingCharacterUnlock == ModelId.none, 15);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        await Assist.Frames(6);
        if (!GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        // Dismiss NAscensionSingleplayerFtue if it appeared after an unlock.
        if (NModalContainer.Instance?.OpenModal is NFtue)
        {
            await WaitUntil(() => !Enabled || CombatOnly || !AutoRestart || NModalContainer.Instance?.OpenModal is not NFtue || Assist.TryDismissFtueModal(), 5);
            await Assist.Frames(4);
        }
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        Node? container = screen.GetNodeOrNull("CharSelectButtons/ButtonContainer");
        if (container != null && GodotObject.IsInstanceValid(container) && !string.IsNullOrEmpty(targetChar))
        {
            NCharacterSelectButton? btn = Assist.FindAll<NCharacterSelectButton>(container)
                .FirstOrDefault(b => GodotObject.IsInstanceValid(b) && b.Character != null && string.Equals(b.Character.Id.Entry, targetChar, StringComparison.OrdinalIgnoreCase));
            if (btn != null && !btn.IsLocked && btn.Visible)
            {
                btn.Select();
            }
            else
            {
                Log.Warn($"autoplay: target character '{targetChar}' is locked or unavailable; keeping current unlocked character");
            }
        }
        await Assist.Frames(8);
        if (!GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        if (screen.Lobby != null && targetAscCfg >= 0)
        {
            int targetAsc = Math.Clamp(targetAscCfg, 0, Math.Max(0, screen.Lobby.MaxAscension));
            if (screen.Lobby.Ascension != targetAsc)
            {
                screen.Lobby.SyncAscensionChange(targetAsc);
            }
        }
        await Assist.Frames(5);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        NButton? confirm = screen.GetNodeOrNull<NButton>("ConfirmButton");
        if (confirm != null && GodotObject.IsInstanceValid(confirm)
            && await WaitUntil(() => !GodotObject.IsInstanceValid(confirm) || (confirm.IsEnabled && confirm.IsVisibleInTree()), 10))
        {
            if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(confirm) || !confirm.IsEnabled)
            {
                return false;
            }
            confirm.ForceClick();
            // Embark may open NAcceptTutorialsFtue (first run) or NAscensionSingleplayerFtue; dismiss cleanly via UI button.
            await WaitUntil(() =>
            {
                if (NModalContainer.Instance?.OpenModal is NFtue)
                {
                    Assist.TryDismissFtueModal();
                }
                return RunManager.Instance.IsInProgress
                    && RunManager.Instance.DebugOnlyGetState()?.CurrentRoom != null
                    && !RunManager.Instance.IsChangingRooms;
            }, 45);
            await Assist.Frames(10);
            if (RunManager.Instance.IsInProgress)
            {
                _menuFailCount = 0;
                return true;
            }
        }
        return false;
    }

    private static NSingleplayerSubmenu? FindSingleplayerSubmenu(NMainMenu mm)
    {
        if (mm.SubmenuStack?.Peek() is NSingleplayerSubmenu top && GodotObject.IsInstanceValid(top))
        {
            return top;
        }
        NSingleplayerSubmenu? direct = mm.GetNodeOrNull<NSingleplayerSubmenu>("Submenus/SingleplayerSubmenu");
        if (direct != null && GodotObject.IsInstanceValid(direct))
        {
            return direct;
        }
        return Assist.FindAll<NSingleplayerSubmenu>(mm).FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
    }

    private static NCharacterSelectScreen? FindCharacterSelectScreen(NMainMenu mm)
    {
        if (mm.SubmenuStack?.Peek() is NCharacterSelectScreen top && GodotObject.IsInstanceValid(top))
        {
            return top;
        }
        NCharacterSelectScreen? direct = mm.GetNodeOrNull<NCharacterSelectScreen>("Submenus/CharacterSelectScreen");
        if (direct != null && GodotObject.IsInstanceValid(direct))
        {
            return direct;
        }
        return Assist.FindAll<NCharacterSelectScreen>(mm).FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
    }

    private static NDreadScreen? FindDreadScreen(NMainMenu mm)
    {
        if (mm.SubmenuStack?.Peek() is NDreadScreen top && GodotObject.IsInstanceValid(top))
        {
            return top;
        }
        NDreadScreen? direct = mm.GetNodeOrNull<NDreadScreen>("Submenus/DreadScreen");
        if (direct != null && GodotObject.IsInstanceValid(direct))
        {
            return direct;
        }
        Node? submenus = mm.GetNodeOrNull("Submenus");
        if (submenus != null && GodotObject.IsInstanceValid(submenus))
        {
            NDreadScreen? child = Assist.FindAll<NDreadScreen>(submenus).FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
            if (child != null)
            {
                return child;
            }
        }
        return Assist.FindAll<NDreadScreen>(mm).FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
    }

    private async Task<bool> DismissDreadDisclaimerIfPresentAsync(NDreadScreen screen)
    {
        NDreadInfoDisclaimer? disc = Assist.FindAll<NDreadInfoDisclaimer>(screen)
            .FirstOrDefault(d => GodotObject.IsInstanceValid(d) && !d.IsQueuedForDeletion());
        if (disc == null)
        {
            return false;
        }
        NButton? okBtn = disc._confirmButton
            ?? disc.GetNodeOrNull<NButton>("%ConfirmButton")
            ?? Assist.FindAll<NDreadDisclaimerConfirmButton>(disc).FirstOrDefault(GodotObject.IsInstanceValid);
        if (okBtn != null && GodotObject.IsInstanceValid(okBtn))
        {
            await WaitUntil(() => !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(disc) || !GodotObject.IsInstanceValid(okBtn) || okBtn.IsEnabled, 5);
            if (!Enabled || CombatOnly || !AutoRestart)
            {
                return false;
            }
            if (GodotObject.IsInstanceValid(disc) && GodotObject.IsInstanceValid(okBtn) && okBtn.IsEnabled)
            {
                Log.Info("autoplay: dismissing NDreadInfoDisclaimer");
                okBtn.ForceClick();
                await WaitUntil(() => !GodotObject.IsInstanceValid(disc) || !disc.IsInsideTree() || disc.IsQueuedForDeletion(), 5);
                await Assist.Frames(4);
                return true;
            }
        }
        return false;
    }

    private async Task<bool> LaunchDreadRunScreenAsync(NDreadScreen screen, string? targetChar)
    {
        // Wait for any pending character unlock animation to finish.
        await WaitUntil(() =>
            !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen)
            || SaveManager.Instance?.Progress?.PendingCharacterUnlock == ModelId.none, 15);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        await Assist.Frames(6);
        if (!GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        await DismissDreadDisclaimerIfPresentAsync(screen);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        if (NModalContainer.Instance?.OpenModal is NFtue)
        {
            await WaitUntil(() => !Enabled || CombatOnly || !AutoRestart || NModalContainer.Instance?.OpenModal is not NFtue || Assist.TryDismissFtueModal(), 5);
            await Assist.Frames(4);
        }
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        // Wait for any Dread win-streak / chain-break animation to complete (which disables buttons while running).
        await WaitUntil(() =>
            !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen)
            || (!screen._doingChainAnimation && screen._lobby != null), 15);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        await Assist.Frames(6);
        if (!GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        // Dismiss a delayed disclaimer if it appeared while waiting.
        await DismissDreadDisclaimerIfPresentAsync(screen);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        NCharacterSelectButton? rotBtn = screen._rotatingCharacterButton;
        NDreadBeginRotationTickbox? tickbox = screen._startRotationTickbox ?? screen.GetNodeOrNull<NDreadBeginRotationTickbox>("%RotatingTickbox");
        Control? container = screen._charButtonContainer ?? screen.GetNodeOrNull<Control>("%ButtonContainer");
        var charButtons = (container != null && GodotObject.IsInstanceValid(container)
                ? Assist.FindAll<NCharacterSelectButton>(container)
                : screen._charSelectButtons)
            .Where(b => b != null && GodotObject.IsInstanceValid(b) && !ReferenceEquals(b, rotBtn) && b.Character != null && b.Character is not RotatingCharacter)
            .ToList();

        bool wantRotating = string.Equals(Character, "AUTO", StringComparison.OrdinalIgnoreCase) && _lastRunRotatingDread;
        if (wantRotating)
        {
            if (rotBtn != null && GodotObject.IsInstanceValid(rotBtn) && rotBtn.Visible && !rotBtn.IsLocked)
            {
                if (!rotBtn.IsSelected)
                {
                    rotBtn.Select();
                }
            }
            else
            {
                if (screen._selectedButton == null || !GodotObject.IsInstanceValid(screen._selectedButton) || screen._selectedButton.IsLocked)
                {
                    NCharacterSelectButton? pick = (!string.IsNullOrEmpty(targetChar)
                            ? charButtons.FirstOrDefault(b => !b.IsLocked && b.Visible && string.Equals(b.Character!.Id.Entry, targetChar, StringComparison.OrdinalIgnoreCase))
                            : null)
                        ?? charButtons.FirstOrDefault(b => !b.IsLocked && b.Visible);
                    pick?.Select();
                }
                await Assist.Frames(4);
                if (!GodotObject.IsInstanceValid(screen))
                {
                    return false;
                }
                if (tickbox != null && GodotObject.IsInstanceValid(tickbox) && tickbox.Visible && tickbox.IsEnabled && !tickbox.IsTicked)
                {
                    tickbox.ForceClick();
                }
            }
        }
        else
        {
            NCharacterSelectButton? picked = null;
            if (!string.IsNullOrEmpty(targetChar))
            {
                picked = charButtons.FirstOrDefault(b => string.Equals(b.Character!.Id.Entry, targetChar, StringComparison.OrdinalIgnoreCase));
                if (picked != null && !picked.IsLocked && picked.Visible)
                {
                    picked.Select();
                }
                else
                {
                    Log.Warn($"autoplay: Dread target character '{targetChar}' is locked or unavailable; keeping current unlocked character");
                    picked = null;
                }
            }
            if (picked == null
                && (screen._selectedButton == null
                    || !GodotObject.IsInstanceValid(screen._selectedButton)
                    || ReferenceEquals(screen._selectedButton, rotBtn)
                    || screen._selectedButton.Character is RotatingCharacter
                    || screen._selectedButton.IsLocked))
            {
                charButtons.FirstOrDefault(b => !b.IsLocked && b.Visible)?.Select();
            }
            await Assist.Frames(4);
            if (!GodotObject.IsInstanceValid(screen))
            {
                return false;
            }
            if (tickbox != null && GodotObject.IsInstanceValid(tickbox) && tickbox.Visible && tickbox.IsEnabled && tickbox.IsTicked)
            {
                tickbox.ForceClick();
            }
        }

        await Assist.Frames(6);
        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        // Dread mode is fixed at Ascension 10 — never call SyncAscensionChange on NDreadScreen.
        NButton? confirm = screen._embarkButton ?? screen.GetNodeOrNull<NButton>("%ConfirmButton");
        if (confirm != null && GodotObject.IsInstanceValid(confirm)
            && await WaitUntil(() =>
            {
                if (!GodotObject.IsInstanceValid(screen) || !GodotObject.IsInstanceValid(confirm)) return true;
                return !screen._doingChainAnimation && confirm.IsEnabled && confirm.IsVisibleInTree();
            }, 15))
        {
            if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(confirm) || !confirm.IsEnabled)
            {
                return false;
            }
            confirm.ForceClick();
            await WaitUntil(() =>
            {
                if (NModalContainer.Instance?.OpenModal is NFtue)
                {
                    Assist.TryDismissFtueModal();
                }
                return RunManager.Instance.IsInProgress
                    && RunManager.Instance.DebugOnlyGetState()?.CurrentRoom != null
                    && !RunManager.Instance.IsChangingRooms;
            }, 45);
            await Assist.Frames(10);
            if (RunManager.Instance.IsInProgress)
            {
                _menuFailCount = 0;
                return true;
            }
        }
        return false;
    }
}
