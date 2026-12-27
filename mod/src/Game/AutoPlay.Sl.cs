using System;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Game;

public sealed partial class AutoPlay
{
    public int SolverNormalSeconds { get; set; } = 20;
    public int SolverEliteSeconds { get; set; } = 30;
    public int SolverBossSeconds { get; set; } = 45;
    public int SolverDop { get; set; }
    public bool SolverPolicyFallback { get; set; } = true;

    public bool SlSolverOwnsCombat
        => Enabled && SolverSessionMode && _slSolverDriving && !_slFallbackActive && !_slMpPolicyActive;

    public CombatSolverBridge.SolverView? SlLastView => _slLastView;

    public string SlPolicyDrivingStatusText
    {
        get
        {
            if (_slMpPolicyActive)
            {
                return Labels.Chinese
                    ? "多人战斗 · 策略模型接管（求解器原生仅支持单人）"
                    : "Multiplayer combat · policy AI driving (solver is single-player only)";
            }
            return PolicyStatusForSlFallback(_slLastView);
        }
    }

    private bool _slSolverDriving;
    private bool _slDelegationActive;
    private bool _slDelegationDirty;
    private object? _slSolverRoom;
    private bool _slEverEngagedRoom;
    private int _slLastTurnForSolver = -1;
    private double _slPauseStartedMs = -1;
    private double _slSelectionStallSinceMs = -1;
    private int _slResumeAttemptsThisTurn;
    private bool _slFallbackActive;
    private bool _slMpPolicyActive;
    private CombatSolverBridge.SolverView? _slLastView;

    private void MarkSlDelegationDirty() => _slDelegationDirty = true;

    private bool TryDriveCombatSolver(AdvisorLoop loop, RunState run)
    {
        if (!SolverSessionMode)
        {
            StopCombatSolver();
            return false;
        }

        if (!CombatManager.Instance.IsInProgress)
        {
            if (_slSolverDriving || _slDelegationActive || _slMpPolicyActive || _slEverEngagedRoom)
            {
                StopCombatSolver();
            }
            _slMpPolicyActive = false;
            _slLastView = null;
            if (SolverHybrid)
            {
                SetSlStatus(loop, Labels.Chinese
                    ? "混合爬塔 · AI 负责选牌与局外（进入单人战斗自动交求解器）"
                    : "Solver+AI · AI handles card picks & macro (solver takes solo combat)");
                return false;
            }
            SetSlStatus(loop, Labels.Chinese
                ? "求解器模式 · 局外由你操作（进入单人战斗自动接管）"
                : "Solver mode · non-combat is yours (auto-engages in solo combat)");
            return true;
        }

        bool isMp = run.Players.Count != 1 || CombatSolverBridge.IsMultiplayerSession;
        if (isMp)
        {
            if (_slSolverDriving || _slDelegationActive || _slMpPolicyActive || _slEverEngagedRoom)
            {
                StopCombatSolver();
            }
            _slMpPolicyActive = true;
            _slFallbackActive = false;
            _slLastView = null;
            SetSlStatus(loop, SlPolicyDrivingStatusText);
            return false;
        }

        if (!CombatSolverBridge.Available)
        {
            if (_slSolverDriving || _slDelegationActive)
            {
                StopCombatSolver();
            }
            _slFallbackActive = true;
            SetSlStatus(loop, Labels.Chinese
                ? "未加载 Combat Solver · 策略模型接管战斗"
                : "Combat Solver unavailable · policy AI driving combat");
            return false;
        }

        _slMpPolicyActive = false;
        object? room = run.CurrentRoom;
        if (!ReferenceEquals(_slSolverRoom, room))
        {
            if (_slSolverDriving)
            {
                CombatSolverBridge.TrySetFullAuto(false);
            }
            _slSolverRoom = room;
            _slSolverDriving = false;
            _slEverEngagedRoom = false;
            _slFallbackActive = false;
            _slLastTurnForSolver = -1;
            _slPauseStartedMs = -1;
            _slResumeAttemptsThisTurn = 0;
            _slSelectionStallSinceMs = -1;
        }

        if (CombatSolverBridge.UnifiedApiAvailable && (!_slDelegationActive || _slDelegationDirty))
        {
            int fallbackSec = Math.Max(SolverNormalSeconds, Math.Max(SolverEliteSeconds, SolverBossSeconds));
            bool ok = CombatSolverBridge.BeginDelegation(
                SolverNormalSeconds, SolverEliteSeconds, SolverBossSeconds, fallbackSec, SolverDop);
            if (ok)
            {
                bool first = !_slDelegationActive;
                _slDelegationActive = true;
                _slDelegationDirty = false;
                if (first)
                {
                    Log.Info($"autoplay CombatSolver delegation session started: normal={SolverNormalSeconds}s elite={SolverEliteSeconds}s boss={SolverBossSeconds}s dop={(SolverDop > 0 ? SolverDop.ToString() : "follow-solver")}");
                }
            }
        }

        CombatSolverBridge.SolverView view = CombatSolverBridge.CaptureView();
        _slLastView = view;

        if (view.TurnNumber != _slLastTurnForSolver)
        {
            _slLastTurnForSolver = view.TurnNumber;
            _slResumeAttemptsThisTurn = 0;
            _slPauseStartedMs = -1;
            _slFallbackActive = false;
        }

        bool solverWorking = view.Valid && view.CombatActive
            && (view.IsSearching || view.IsDeploying
                || (view.FullAutoEnabled && !view.AutomaticSearchPaused && !string.Equals(view.StatusCode, "paused", StringComparison.Ordinal)));

        if (solverWorking)
        {
            if (!_slSolverDriving)
            {
                Log.Info($"autoplay CombatSolver driving combat: status={view.StatusCode} turn={view.TurnNumber} budget={view.EffectiveSolveSeconds}s potion={view.PotionPolicyName} (Wuppy HP in economic objective)");
            }
            _slSolverDriving = true;
            _slFallbackActive = false;
            _slPauseStartedMs = -1;
            _slSelectionStallSinceMs = -1;
            SetSlStatus(loop, CombatSolverBridge.DescribeStatus(view));
            return true;
        }

        _slSolverDriving = false;

        if (_slFallbackActive)
        {
            _slSolverDriving = false;
            SetSlStatus(loop, PolicyStatusForSlFallback(view));
            return false;
        }

        bool driftStop = string.Equals(view.LastStopReason, "consecutive_drift_replans", StringComparison.Ordinal);
        if (driftStop && SolverPolicyFallback)
        {
            _slFallbackActive = true;
            _slSolverDriving = false;
            SetSlStatus(loop, PolicyStatusForSlFallback(view));
            return false;
        }

        if (SolverPolicyFallback && !solverWorking && CombatSolverBridge.IsSelectionPromptOpen())
        {
            if (_slSelectionStallSinceMs < 0)
            {
                _slSelectionStallSinceMs = _lastTickMs;
                Log.Info($"autoplay CombatSolver idle on open selection prompt; {1500}ms grace before policy fallback");
            }
            double stalledMs = _lastTickMs - _slSelectionStallSinceMs;
            if (stalledMs >= 1500)
            {
                _slFallbackActive = true;
                _slSolverDriving = false;
                _slSelectionStallSinceMs = -1;
                Log.Warn($"autoplay CombatSolver selection prompt unhandled for {stalledMs:0}ms (status={view.StatusCode} canSolve={view.CanSolveNow} rejection={view.CanSolveRejection}); policy fallback engaged");
                SetSlStatus(loop, PolicyStatusForSlFallback(view));
                return false;
            }
        }
        else
        {
            _slSelectionStallSinceMs = -1;
        }

        bool readyToEngage = CombatSolverBridge.IsReadyToEngage();
        if (readyToEngage && _slResumeAttemptsThisTurn < 2)
        {
            if (_slPauseStartedMs < 0)
            {
                _slPauseStartedMs = _lastTickMs;
            }
            double requiredWait = _slEverEngagedRoom ? 1500 : 300;
            if (_lastTickMs - _slPauseStartedMs >= requiredWait)
            {
                bool invoked = CombatSolverBridge.TrySetFullAuto(true);
                _slEverEngagedRoom = true;
                _slResumeAttemptsThisTurn++;
                _slPauseStartedMs = _lastTickMs;
                view = CombatSolverBridge.CaptureView();
                _slLastView = view;
                bool nowWorking = view.Valid && (view.IsSearching || view.IsDeploying
                    || (view.FullAutoEnabled && !view.AutomaticSearchPaused && view.StatusCode != "paused"));
                Log.Info($"autoplay CombatSolver engage/resume attempt={_slResumeAttemptsThisTurn} turn={view.TurnNumber} invoked={invoked} working={nowWorking} status={view.StatusCode} reason={view.LastStopReason}");
                if (nowWorking)
                {
                    _slSolverDriving = true;
                    _slFallbackActive = false;
                    _slPauseStartedMs = -1;
                    SetSlStatus(loop, CombatSolverBridge.DescribeStatus(view));
                    return true;
                }
                if (SolverPolicyFallback)
                {
                    _slFallbackActive = true;
                    _slSolverDriving = false;
                    SetSlStatus(loop, PolicyStatusForSlFallback(view));
                    return false;
                }
            }
        }

        if (!SolverPolicyFallback)
        {
            _slSolverDriving = false;
            SetSlStatus(loop, Labels.Chinese
                ? "求解器已暂停 · 策略兜底关闭，由你操作"
                : "Solver paused · policy fallback disabled, manual control");
            return true;
        }

        if (readyToEngage && _slResumeAttemptsThisTurn >= 2)
        {
            _slFallbackActive = true;
            _slSolverDriving = false;
            SetSlStatus(loop, PolicyStatusForSlFallback(view));
            return false;
        }

        SetSlStatus(loop, Labels.Chinese
            ? $"求解器等待接管（第 {view.TurnNumber} 回合）"
            : $"Preparing solver handoff (turn {view.TurnNumber})");
        return true;
    }

    private static string PolicyStatusForSlFallback(CombatSolverBridge.SolverView? view)
    {
        string baseText = Labels.Chinese ? "策略模型接管战斗" : "Policy AI driving combat";
        string suffix = Labels.Chinese ? "（求解器暂停兜底）" : " (solver paused fallback)";
        if (view != null && string.Equals(view.LastStopReason, "consecutive_drift_replans", StringComparison.Ordinal))
        {
            suffix = Labels.Chinese ? "（求解器连续漂移，本回合兜底）" : " (solver drift fallback)";
        }
        else if (view != null && view.UsesUnifiedApi && !view.CanSolveNow && !string.IsNullOrWhiteSpace(view.CanSolveRejection)
            && view.CanSolveRejection.Contains("单人", StringComparison.Ordinal))
        {
            suffix = Labels.Chinese ? "（求解器不支持当前战斗）" : " (solver unsupported combat)";
        }
        return baseText + suffix;
    }

    private void SetSlStatus(AdvisorLoop loop, string text)
    {
        if (!string.Equals(RunStatusText, text, StringComparison.Ordinal))
        {
            RunStatusText = text;
            loop.RequestStatusRefresh();
        }
    }

    private void StopCombatSolver()
    {
        bool hadWork = _slSolverDriving || _slDelegationActive || _slEverEngagedRoom || _slMpPolicyActive;
        if (_slSolverDriving || _slEverEngagedRoom)
        {
            CombatSolverBridge.TrySetFullAuto(false);
        }
        if (_slDelegationActive)
        {
            CombatSolverBridge.EndDelegation();
            _slDelegationActive = false;
        }
        _slDelegationDirty = false;
        _slSolverDriving = false;
        _slSelectionStallSinceMs = -1;
        _slSolverRoom = null;
        _slEverEngagedRoom = false;
        _slFallbackActive = false;
        _slMpPolicyActive = false;
        _slLastTurnForSolver = -1;
        _slPauseStartedMs = -1;
        _slResumeAttemptsThisTurn = 0;
        _slLastView = null;
        if (hadWork)
        {
            Log.Info("autoplay CombatSolver delegation stopped and session settings restored");
        }
    }

    public void OnSlSearchReply(long serial, JsonObject reply)
    {
        // Legacy external shadow-host SL branches are no longer scheduled; ignore late replies safely.
        Log.Info("autoplay ignoring legacy external SL reply (solver bridge / policy fallback handles combat)");
    }

    private void ResetSlSearch()
    {
        StopCombatSolver();
    }
}
