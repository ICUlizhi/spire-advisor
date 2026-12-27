using System;
using System.Collections.Generic;
using System.Linq;
using System.Diagnostics;
using System.IO;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using System.Text.RegularExpressions;
using Godot;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Managers;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireAdvisor.Learning;
using SpireAdvisor.Net;
using SpireAdvisor.Ui;
using SpireHost.Driver;

namespace SpireAdvisor.Advisor;

/// <summary>
/// Per-frame loop (SceneTree.process_frame): scan the game for a decision point, encode the public observation frame,
/// query the local inference server asynchronously, update the HUD + Top-K UI highlights, and optionally drive
/// watchable auto-play (F10). Runs on the main thread and never blocks on network I/O.
/// </summary>
public sealed class AdvisorLoop : IDisposable
{
    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly FrameSource _frames;
    private readonly Node _root;
    private readonly Scanner _scanner;
    private readonly AdvisorClient _client;
    private readonly ManagedServer? _server;
    private Hud _hud = null!;
    private readonly TopBarWinRate _topBarWinRate;
    private SettingsPanel _settings = null!;
    private Highlighter _marks = null!;
    private bool _pendingUiRebuild;
    private readonly AutoPlay _autoPlay;
    private LearningPanel _learning = null!;
    private readonly KimiClient _kimi = new KimiClient();
    private readonly Key _highlightKey, _toggleKey, _detailKey, _assistKey, _autoplayKey, _settingsKey, _learningKey;
    private bool _highlightDown, _toggleDown, _detailDown, _assistDown, _autoplayDown, _settingsDown, _learningDown;
    private string _learningPrompt = "";
    private long _learningRenderedSerial = -1;
    private long _learningKimiPromptSerial = -1;
    private int _learningRequest;
    private bool _kimiForDivergence;
    private CancellationTokenSource? _kimiCts;
    private JsonObject? _explainReply;
    private long _explainSerial = -1;
    private long _explainRequestedSerial = -1;
    private long _explainSeq;
    private long _explainTargetDecisionSerial = -1;
    private bool _explainPending;
    private int _explainCompareRow = -1;
    private readonly List<string> _prevReviewLabels = new List<string>();
    private string _prevReviewPrompt = "";
    private StepReviewEntry? _latestStepReview;
    private readonly List<StepReviewEntry> _runKeyDivergences = new List<StepReviewEntry>();
    private int _reviewEpisode = -1;
    private int _runReviewedSteps;
    private int _runTopMatches;
    private int _runBookLines;
    private int _runBlunders;
    private double _runDetDeltaPwin;
    private int _seenConnectGen = -1;
    private string _liveModelName = "";
    private string _liveModelFile = "";
    private int _liveModelVersion;
    private string _liveModelCharacter = "";
    private bool? _liveModelIsDread;
    private string _liveFrameCharacter = "";
    private string _liveSelectionMode = "auto";
    private string _liveSelectedModel = "auto";
    private string _autoSwitchError = "";
    private string _modelSwitchError = "";
    private readonly List<ModelOption> _availableModels = new List<ModelOption>();
    private long _controlSerial;
    private long _pendingSelectSerial;
    private bool _modelSwitching;
    private bool _autoPlayMismatchPaused;
    private int _rfMismatchStreak;
    private int _lastMismatchRf;
    private double _lastFrameMs;
    private CardSelectKind _shownSelKind;
    private readonly List<CardModel> _shownPicked = new List<CardModel>();
    private CardSelectBuilder? _shownSelection;
    private int _shownAutoIndex = -1;
    private readonly string _session = Guid.NewGuid().ToString("N").Substring(0, 8);
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private double _nextScan;
    private AbstractRoom? _slReplayRoom;
    private readonly List<int> _slReplayActions = new List<int>();
    private bool _slReplayComplete = true;
    private bool _slSkipResolvedAction;
    private GameMode _lastUnsupportedSlMode = GameMode.None;

    // ---- the decision point on screen ----
    private ulong _lastHash;
    private Request? _lastInferReq;
    private long _lastInferPostTicks;
    private bool _solverHudActive;
    private long _lastInvalidateSerial = -1;
    private double _modelSwitchStartedMs;
    private int _lastEpisode = -1;
    private int _step;
    private int _autoSteps;
    private bool _skipNextStepIncrement;
    private long _serial;
    private long _shownSerial = -1;
    private readonly List<LegalAction> _shownActions = new List<LegalAction>();
    private readonly List<string> _shownLabels = new List<string>();
    private DecisionKind _shownKind;
    private ScanState _shownState;
    private Decision? _shownDecision;
    private string _contextLine = "";
    private JsonObject? _reply;
    private double? _runPwin;
    private double _encodeMs;

    // ---- the previous ASKED decision, until the action taken there is known ----
    private readonly List<LegalAction> _asked = new List<LegalAction>();
    private readonly List<string> _askedLabels = new List<string>();
    private DecisionKind _askedKind;
    private CardSelectBuilder? _askedSelection;
    private int[] _askedPicked = Array.Empty<int>();
    private bool _askedOpen;
    private ulong _askedHash;
    private int _askedStep = -1;
    private int _prevAction = -1;
    private int _prevStepId = -1;
    private bool _shownMapPeek;
    private JsonObject? _askedReply;

    private string _lastError = "";
    private string _serverError = "";
    private string _autoPlayWarning = "";

    /// <summary>The current ASK decision with its reply, for assist / auto-play (null otherwise).</summary>
    public Decision? AskDecision { get; private set; }

    public JsonObject? AskReply => _shownState == ScanState.Ask && _shownSerial == _serial ? _reply : null;

    public ScanResult? LastScan { get; private set; }

    /// <summary>Incremented on every scanner Step() so AutoPlay never double-fires on a stale LastScan.</summary>
    public long ScanGeneration { get; private set; }

    /// <summary>Active run context for read-only Harmony trackers (e.g. DrawKnowledgeTracker).</summary>
    public RunContext? CurrentRunContext => _scanner.EnsureRunContext();

    /// <summary>Active run context queried inside Harmony draw-knowledge hooks (never wipes in-flight _op.Value).</summary>
    public RunContext? CurrentRunContextFromHook => _scanner.EnsureRunContext(fromHook: true);

    /// <summary>Content hash of the most recently encoded decision frame (changes on every distinct game state).</summary>
    public ulong DecisionHash => _lastHash;

    public void RequestImmediateScan() => _nextScan = 0;

    public void InvalidateInferenceForCurrentFrame(string reason)
    {
        if (_lastInvalidateSerial == _serial && _reply == null)
        {
            _nextScan = 0;
            return;
        }
        _lastInvalidateSerial = _serial;
        _lastHash = 0;
        _reply = null;
        _askedOpen = false;
        _nextScan = 0;
        Log.Warn($"forcing fresh inference ({reason}): serial={_serial} shownLabels={_shownLabels.Count} shownActions={_shownActions.Count}");
    }

    public void RequestStatusRefresh() => Render();

    public long PostSlSearch(Decision decision, int topRow)
    {
        RunState? slRunState = RunManager.Instance?.DebugOnlyGetState();
        if (slRunState != null && slRunState.Players.Count != 1)
        {
            return -1;
        }
        GameMode runMode = CurrentRunGameModeEnum();
        if (runMode != GameMode.Standard && runMode != GameMode.Dread)
        {
            if (_lastUnsupportedSlMode != runMode)
            {
                _lastUnsupportedSlMode = runMode;
                Log.Warn($"legacy external SL unsupported for game mode {runMode}; skipping search immediately");
            }
            return -1;
        }
        if (!_slReplayComplete)
        {
            Log.Warn("external SL replay history incomplete; using NoSL");
            return -1;
        }
        string? saveJson = ReadCurrentRunSaveJson();
        if (string.IsNullOrWhiteSpace(saveJson))
        {
            return -1;
        }
        List<int> rows = new List<int> { topRow };
        if (AskReply?["actions"] is JsonArray actions)
        {
            foreach (JsonNode? node in actions)
            {
                if (node?["row"] is JsonValue value && value.TryGetValue(out int row)
                    && row >= 0 && row < decision.Actions.Count && !rows.Contains(row))
                {
                    rows.Add(row);
                    if (rows.Count >= Math.Clamp(_cfg.AutoplaySlBranchCount, 2, 3))
                    {
                        break;
                    }
                }
            }
        }
        Request req = new Request { Serial = ++_controlSerial };
        req.Header["op"] = "sl_search";
        req.Header["id"] = req.Serial;
        req.Header["game"] = _session + "-" + _scanner.Episode;
        req.Header["snapshot_id"] = req.Serial;
        req.Header["save_json"] = saveJson;
        req.Header["replay_actions"] = new JsonArray(_slReplayActions.Select(x => (JsonNode)x).ToArray());
        req.Header["expected_obs_hash"] = _lastHash.ToString();
        req.Header["expected_kind"] = (int)decision.Kind;
        req.Header["expected_n_actions"] = decision.Actions.Count;
        req.Header["candidate_rows"] = new JsonArray(rows.Select(x => (JsonNode)x).ToArray());
        req.Header["max_steps"] = Math.Clamp(_cfg.AutoplaySlMaxSteps, 1, 32);
        req.Header["reset_flags"] = _frames.CurrentResetFlags;
        string gameMode = CurrentRunGameMode();
        if (!string.IsNullOrEmpty(gameMode))
        {
            req.Header["game_mode"] = gameMode;
        }
        string character = CurrentRunCharacterId();
        if (!string.IsNullOrEmpty(character))
        {
            req.Header["character"] = character;
        }
        _client.PostControl(req);
        return req.Serial;
    }

    private string? ReadCurrentRunSaveJson()
    {
        try
        {
            string profilePath = SaveManager.Instance.GetProfileScopedPath(
                UserDataPathProvider.SavesDir + "/current_run.save").Replace('\\', '/');
            string fullPath = Path.IsPathRooted(profilePath) ? profilePath : ProjectSettings.GlobalizePath(profilePath);
            if (!File.Exists(fullPath))
            {
                Log.Warn("external SL room save not found: " + fullPath);
                return null;
            }
            return File.ReadAllText(fullPath);
        }
        catch (Exception e)
        {
            Log.Warn("external SL save read failed: " + e.Message);
            return null;
        }
    }

    public AdvisorLoop(Config cfg, string configPath, FrameSource frames, Node root, ManagedServer? server = null)
    {
        _cfg = cfg;
        _configPath = configPath;
        _frames = frames;
        _root = root;
        _server = server;
        _scanner = new Scanner(frames);
        _autoPlay = new AutoPlay(cfg);
        RefreshBackgroundGuard();
        _client = new AdvisorClient(cfg.ServerHost, server != null && cfg.AutoManageServer ? server.EffectivePort : cfg.ServerPort);
        if (server != null)
        {
            server.EffectivePortChanged += port => _client.SetPort(port);
            server.ServerReady += () => _client.WakeReconnect();
        }
        _highlightKey = ParseKeyOrDefault(cfg.HighlightKey, Key.F6);
        _detailKey = ParseKeyOrDefault(cfg.DetailKey, Key.F7);
        _toggleKey = ParseKeyOrDefault(cfg.ToggleKey, Key.F8);
        _assistKey = ParseKeyOrDefault(cfg.AssistKey, Key.F9);
        _autoplayKey = ParseKeyOrDefault(cfg.AutoplayKey, Key.F10);
        _settingsKey = ParseKeyOrDefault(cfg.SettingsKey, Key.F11);
        _learningKey = ParseKeyOrDefault(cfg.LearningKey, Key.F5);
        _topBarWinRate = new TopBarWinRate(cfg.ShowTopbarWinrate);
        _autoPlay.OnAutoPaused = msg =>
        {
            _autoPlayWarning = msg;
            RefreshBackgroundGuard();
            _settings.RefreshFromConfig();
            ConnectionStatus(null);
            Render();
        };
        BuildUi(
            hudPos: new Vector2(cfg.HudX, cfg.HudY),
            hudVisible: cfg.StartVisible,
            hudDetailed: cfg.StartDetailed,
            hudCollapsed: cfg.HudCollapsed,
            settingsPos: null,
            reopenSettings: false);
    }

    private void BuildUi(
        Vector2 hudPos,
        bool hudVisible,
        bool hudDetailed,
        bool hudCollapsed,
        Vector2? settingsPos,
        bool reopenSettings)
    {
        _hud = new Hud(_root, _cfg.HudScale, hudPos, hudVisible, hudDetailed, hudCollapsed);
        _hud.SetKeysHint(_cfg.DetailKey, _cfg.ToggleKey, _cfg.SettingsKey);
        _marks = new Highlighter(_root, _cfg.HudScale) { Enabled = _cfg.HighlightEnabled };
        _settings = new SettingsPanel(
            _root,
            _cfg,
            _configPath,
            _cfg.HudScale,
            () => _autoPlay.Enabled,
            en =>
            {
                if (_autoPlay.Enabled != en)
                {
                    _autoPlay.Enabled = en;
                    _autoPlay.ResetPending();
                    _autoPlayWarning = "";
                    _autoPlayMismatchPaused = en && IsSevereCharacterMismatch();
                    RefreshBackgroundGuard();
                    Log.Info("settings auto-play -> " + (en ? "ON" : "OFF") + (_autoPlayMismatchPaused ? " (paused: mismatch)" : ""));
                    UpdateHeaderModel();
                    UpdateMismatchWarning();
                    ConnectionStatus(null);
                }
            },
            _server,
            initialPosition: settingsPos);
        _learning = new LearningPanel(_root, _cfg.HudScale, new Vector2(_cfg.LearningX, _cfg.LearningY));
        _learning.Moved = p =>
        {
            _cfg.LearningX = p.X;
            _cfg.LearningY = p.Y;
            _cfg.Save(_configPath);
        };
        _learning.CloseRequested = () => SetLearningMode(false);
        _learning.OpenSettingsRequested = () => _settings.Toggle();
        _learning.BlindToggleRequested = () =>
        {
            _cfg.LearningBlindMode = !_cfg.LearningBlindMode;
            _cfg.Save(_configPath);
            _learning.SetBlindMode(_cfg.LearningBlindMode);
            _learningRenderedSerial = -1;
            _lastMarked = -1;
            _settings.RefreshFromConfig();
            RenderLearning();
            Render();
        };
        _learning.DeepExplainRequested = () => RequestDeepExplain(force: true, compareRow: _explainCompareRow);
        _learning.CompareBranchRequested = row =>
        {
            _explainCompareRow = row;
            RequestDeepExplain(force: true, compareRow: row);
        };
        _learning.KimiRequested = deep => _ = ExplainWithKimi(deep, reviewDivergence: false);
        _learning.KimiReviewRequested = (entry, deep) => _ = ExplainWithKimi(deep, reviewDivergence: true, explicitReview: entry);
        _learning.ExportReviewRequested = ExportRunReview;
        _learning.SetBlindMode(_cfg.LearningBlindMode);
        _learning.SetEnabled(_cfg.LearningModeEnabled);
        _settings.Changed = () =>
        {
            _autoPlay.ApplyConfig(_cfg);
            _marks.Enabled = _cfg.HighlightEnabled;
            _topBarWinRate.Enabled = _cfg.ShowTopbarWinrate;
            _topBarWinRate.Sync(IsInActiveRun());
            _learning.SetBlindMode(_cfg.LearningBlindMode);
            _learning.SetEnabled(_cfg.LearningModeEnabled);
            _learningRenderedSerial = -1;
            _lastMarked = -1;
            RefreshBackgroundGuard();
            if (_cfg.LearningModeEnabled && _cfg.LearningAutoExplain)
            {
                RequestDeepExplain(force: false);
            }
            RenderLearning();
            Render();
        };
        _settings.UiRebuildRequested = () => _pendingUiRebuild = true;
        _settings.Closed = () =>
        {
            _lastMarked = -1;
            _nextScan = 0;
        };
        _settings.SelectModelRequested = RequestSelectModel;
        _settings.RefreshModelsRequested = () => RequestListModels(refresh: true);
        _hud.OpenSettings = () => _settings.Toggle();
        _hud.DetailToggled = () => Render();
        _hud.CollapsedChanged = collapsed =>
        {
            _cfg.HudCollapsed = collapsed;
            try { _cfg.Save(_configPath); } catch { }
        };
        _hud.ToggleSparring = ToggleHudSparringHeader;
        _hud.SetSparringState(_autoPlay.Enabled && (_autoPlay.MpSparring || _autoPlay.MpHost));
        _hud.Moved = p =>
        {
            _cfg.HudX = p.X;
            _cfg.HudY = p.Y;
            try { _cfg.Save(_configPath); } catch { }
        };
        SyncSettingsModelState();
        if (reopenSettings)
        {
            _settings.Show();
        }
    }

    private void RebuildUiNow()
    {
        _pendingUiRebuild = false;
        bool wasSettingsOpen = _settings.Visible;
        Vector2 settingsPos = _settings.PanelPosition;
        Vector2 hudPos = _hud.Position;
        bool hudVisible = _hud.Visible;
        bool hudDetailed = _hud.Detailed;
        bool hudCollapsed = _hud.Collapsed;

        Labels.Detect(_cfg.Language);
        Entry.EnsureFontsForCurrentLanguage();

        try { _settings.Dispose(); } catch { }
        try { _hud.Dispose(); } catch { }
        try { _marks.Dispose(); } catch { }

        BuildUi(hudPos, hudVisible, hudDetailed, hudCollapsed, settingsPos, wasSettingsOpen);

        if (AskDecision != null && LastScan != null)
        {
            _shownLabels.Clear();
            for (int i = 0; i < AskDecision.Actions.Count; i++)
            {
                _shownLabels.Add(Labels.Of(AskDecision, i));
            }
            _contextLine = ContextLine(AskDecision, LastScan);
        }
        _lastMarked = -1;
        _topBarWinRate.Sync(IsInActiveRun());
        UpdateHeaderModel();
        UpdateMismatchWarning();
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            if (_shownState == ScanState.Multiplayer)
            {
                _hud.SetStatus(Labels.Chinese ? "多人对局：暂不支持" : "multiplayer run: not supported");
            }
            else if (!_client.Connected)
            {
                ConnectionStatus(null);
            }
            else
            {
                string readyText = Labels.Chinese ? "本地 AI 已就绪 · 等待对局开始" : "AI server ready · waiting for a run";
                _hud.SetStatus(!string.IsNullOrEmpty(_autoPlayWarning) ? _autoPlayWarning : readyText);
            }
            _hud.SetMetrics(null, null, null, null, null);
        }
        else
        {
            ConnectionStatus(null);
            Render();
        }
    }

    public void Dispose()
    {
        try { _autoPlay.Dispose(); } catch { }
        try { _kimiCts?.Cancel(); _kimiCts?.Dispose(); } catch { }
        try { _settings.Dispose(); } catch { }
        try { _hud.Dispose(); } catch { }
        try { _marks.Dispose(); } catch { }
        try { _topBarWinRate.Dispose(); } catch { }
        try { _kimi.Dispose(); } catch { }
        try { _client.Dispose(); } catch { }
    }

    private bool IsInActiveRun()
    {
        RunManager? rm = RunManager.Instance;
        if (rm == null || !rm.IsInProgress)
        {
            return false;
        }
        RunState? state = rm.DebugOnlyGetState();
        return state != null && state.Players.Count >= 1;
    }

    private void RefreshBackgroundGuard()
    {
        BackgroundGuard.SetActive(_cfg.BackgroundKeepAlive && _autoPlay.Enabled);
    }

    private static Key ParseKeyOrDefault(string? name, Key fallback) =>
        !string.IsNullOrWhiteSpace(name) && Enum.TryParse(name, true, out Key k) ? k : fallback;

    /// <summary>Applies one recommended action through the game's UI entry points.</summary>
    public Action<Decision, int>? Assist;

    private bool _firstFrame = true;

    public void OnFrame()
    {
        bool didStep = false;
        try
        {
            if (_firstFrame)
            {
                _firstFrame = false;
                Log.Info("first frame");
            }
            if (_pendingUiRebuild)
            {
                RebuildUiNow();
            }
            double now = _clock.Elapsed.TotalMilliseconds;
            Keys();
            CheckReconnect();
            if (_modelSwitching && _modelSwitchStartedMs > 0 && now - _modelSwitchStartedMs > 60000)
            {
                _modelSwitching = false;
                _lastHash = 0;
                Log.Warn("model switch timed out after 60s; resuming inference requests");
            }
            PollControlReplies();
            PollReply();
            PollExplainReply();
            if (!_client.Connected && _runPwin.HasValue)
            {
                _runPwin = null;
                _topBarWinRate.SetWinRate(null);
            }
            _topBarWinRate.Sync(IsInActiveRun());
            if (now >= _nextScan)
            {
                _nextScan = now + _cfg.ScanIntervalMs;
                Step(now);
                didStep = true;
            }
            if (_settings.Visible)
            {
                if (_lastMarked >= 0)
                {
                    _marks.Clear();
                    _lastMarked = -1;
                }
            }
            else if (_autoPlay.SlSolverOwnsCombat)
            {
                if (_lastMarked != -2)
                {
                    _marks.Clear();
                    _ranked.Clear();
                    _lastMarked = -2;
                }
            }
            else
            {
                RefreshMarks(now);
                _marks.Update((now - _lastFrameMs) / 1000.0);
            }
            _lastFrameMs = now;
            _settings.Tick(now);
            bool mismatchPaused = _autoPlay.Enabled && IsSevereCharacterMismatch();
            if (mismatchPaused != _autoPlayMismatchPaused)
            {
                _autoPlayMismatchPaused = mismatchPaused;
                if (mismatchPaused)
                {
                    Log.Warn($"autoplay paused due to character/model mismatch (run={CurrentRunCharacterId()}, model={_liveModelCharacter}, file={_liveModelFile})");
                }
                else if (_autoPlay.Enabled)
                {
                    Log.Info($"autoplay resumed after character/model match (run={CurrentRunCharacterId()}, model={_liveModelCharacter}, file={_liveModelFile})");
                }
                UpdateHeaderModel();
                UpdateMismatchWarning();
                ConnectionStatus(null);
            }
            bool slMode = _autoPlay.SolverSessionMode;
            _autoPlay.Tick(this, now, paused: _settings.Visible || _modelSwitching || (mismatchPaused && !slMode));
            if (_autoPlay.SlSolverOwnsCombat && now - _lastSolverHudRefreshMs >= 250)
            {
                _lastSolverHudRefreshMs = now;
                Render();
            }
            if (didStep)
            {
                _lastError = "";
            }
        }
        catch (Exception e)
        {
            string msg = e.GetType().Name + ": " + e.Message;
            if (msg != _lastError)
            {
                _lastError = msg;
                Log.Error("advisor loop: " + e);
            }
            _hud.SetStatus((Labels.Chinese ? "内部错误（已记录日志）: " : "internal error (logged): ") + msg);
        }
    }

    private bool ApplyResetFlags(int flags)
    {
        if (!_frames.SetResetFlags(flags))
        {
            return false;
        }
        _lastHash = 0;
        _reply = null;
        _askedOpen = false;
        _askedHash = 0;
        _askedStep = -1;
        _prevAction = -1;
        _prevStepId = -1;
        _shownMapPeek = false;
        _nextScan = 0;
        Log.Info($"encoder reset_flags -> {flags} (known_draw={_frames.Encoder.Options.KnownDrawPositions}, structured_refs={_frames.Encoder.Options.StructuredRefs}, public_inputs_v2={_frames.Encoder.Options.PublicInputsV2}, calc3_bits=0x{((flags >> 14) & 0x3FF):X3}, calc4={_frames.Encoder.Options.Calc4Truth}, calc5={_frames.Encoder.Options.Calc5Truth}, calc6={_frames.Encoder.Options.Calc6Truth}, calc6r5={_frames.Encoder.Options.UseCalc6r5}, calc6r6={_frames.Encoder.Options.Calc6r6Truth})");
        return true;
    }

    private void CheckReconnect()
    {
        if (!_client.Connected)
        {
            return;
        }
        int cgen = _client.ConnectGeneration;
        if (cgen == _seenConnectGen)
        {
            return;
        }
        _seenConnectGen = cgen;
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        _modelSwitching = false;
        _modelSwitchError = "";
        _liveModelName = "";
        _liveModelFile = "";
        _liveModelVersion = 0;
        _liveModelCharacter = "";
        _liveModelIsDread = null;
        _liveFrameCharacter = "";
        _autoSwitchError = "";
        if (_client.Hello != null)
        {
            ApplyModelMetaFromReply(_client.Hello, isFullHello: true);
        }
        if (_client.Hello?["model"]?["tokenizer"]?["reset_flags"] is JsonValue hrf && hrf.TryGetValue(out int helloRf))
        {
            ApplyResetFlags(helloRf);
        }
        // Force immediate re-query of the current decision point after a fresh connection or server restart
        // without double-incrementing _step for the same decision.
        bool hadAskDecision = _shownState == ScanState.Ask && (_lastHash != 0 || _step > 0);
        if (hadAskDecision)
        {
            _skipNextStepIncrement = true;
        }
        _lastHash = 0;
        _reply = null;
        _serverError = "";
        _askedOpen = false;
        _askedHash = 0;
        _askedStep = -1;
        _prevAction = -1;
        _prevStepId = -1;
        _shownMapPeek = false;
        _nextScan = 0;

        // Re-apply persisted manual model selection automatically on fresh server connection.
        string wanted = (_cfg.SelectedModel ?? "auto").Trim();
        if (!string.IsNullOrEmpty(wanted)
            && !string.Equals(wanted, "auto", StringComparison.OrdinalIgnoreCase)
            && (!string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase)
                || (!string.Equals(_liveModelFile, wanted, StringComparison.OrdinalIgnoreCase)
                    && !string.Equals(_liveSelectedModel, wanted, StringComparison.OrdinalIgnoreCase))))
        {
            RequestSelectModel(wanted);
        }
        else
        {
            SyncSettingsModelState();
            UpdateHeaderModel();
            UpdateMismatchWarning();
        }
    }

    private string CurrentRunCharacterId()
    {
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            return "";
        }
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            var me = LocalPlayer.Resolve(run, out _);
            if (me?.Character?.Id != null)
            {
                return Labels.NormalizeCharacterId(me.Character.Id.Entry);
            }
        }
        catch { }
        return _liveFrameCharacter;
    }

    private GameMode CurrentRunGameModeEnum()
    {
        if (_shownState == ScanState.Multiplayer)
        {
            return GameMode.None;
        }
        try
        {
            RunManager? rm = RunManager.Instance;
            if (rm == null || !rm.IsInProgress || rm.HasRunEnded)
            {
                return GameMode.None;
            }
            RunState? run = rm.DebugOnlyGetState();
            if (run != null && run.Players.Count == 1)
            {
                return run.GameMode;
            }
        }
        catch { }
        return GameMode.None;
    }

    private string CurrentRunGameMode()
    {
        GameMode gm = CurrentRunGameModeEnum();
        return gm == GameMode.None ? "" : gm.ToString();
    }

    private void RequestListModels(bool refresh)
    {
        if (!_client.Connected)
        {
            PopulateLocalFallbackModels();
            SyncSettingsModelState();
            return;
        }
        Request req = new Request { Serial = ++_controlSerial };
        req.Header["op"] = "list_models";
        req.Header["refresh"] = refresh;
        _client.PostControl(req);
    }

    private void RequestSelectModel(string target)
    {
        string normalized = string.IsNullOrWhiteSpace(target) ? "auto" : target.Trim();
        _cfg.SelectedModel = normalized;
        _modelSwitchError = "";
        if (!_client.Connected)
        {
            SyncSettingsModelState();
            return;
        }
        _modelSwitching = true;
        _modelSwitchStartedMs = _clock.Elapsed.TotalMilliseconds;
        Request req = new Request { Serial = ++_controlSerial };
        _pendingSelectSerial = req.Serial;
        req.Header["op"] = "select_model";
        req.Header["model"] = normalized;
        if (string.Equals(normalized, "auto", StringComparison.OrdinalIgnoreCase))
        {
            string runChar = CurrentRunCharacterId();
            if (!string.IsNullOrEmpty(runChar))
            {
                req.Header["character"] = runChar;
            }
            string runMode = CurrentRunGameMode();
            if (!string.IsNullOrEmpty(runMode))
            {
                req.Header["game_mode"] = runMode;
            }
        }
        _client.PostControl(req);
        Log.Info($"requesting model switch -> {normalized}");
        SyncSettingsModelState();
        UpdateMismatchWarning();
        ConnectionStatus(null);
        Render();
    }

    private void PopulateLocalFallbackModels()
    {
        if (_server == null)
        {
            return;
        }
        List<string> files = _server.ScanLocalModelFiles();
        _availableModels.Clear();
        for (int i = 0; i < files.Count; i++)
        {
            string f = files[i];
            bool active = !string.IsNullOrEmpty(_liveModelFile) && string.Equals(f, _liveModelFile, StringComparison.OrdinalIgnoreCase);
            _availableModels.Add(new ModelOption(f, GuessCharFromFileName(f), active, false, isDread: GuessIsDreadFromFileName(f)));
        }
    }

    private static bool GuessIsDreadFromFileName(string name)
    {
        if (string.IsNullOrEmpty(name)) return false;
        if (name.Contains("恐惧")) return true;
        string stem = Path.GetFileNameWithoutExtension(name);
        return Regex.IsMatch(stem, "(?<![a-z])dread(?![a-z])", RegexOptions.IgnoreCase);
    }

    private static string GuessCharFromFileName(string name)
    {
        string low = (name ?? "").ToLowerInvariant();
        if (low.Contains("defect") || low.Contains("robot") || low.Contains("故障") || low.Contains("机器人")) return "DEFECT";
        if (low.Contains("ironclad") || low.Contains("warrior") || low.Contains("铁甲") || low.Contains("战士")) return "IRONCLAD";
        if (low.Contains("fool") || low.Contains("愚者")) return "FOOL";
        if (low.Contains("regent") || low.Contains("储君")) return "REGENT";
        if (low.Contains("necrobinder") || low.Contains("necro") || low.Contains("亡灵") || low.Contains("契约师")) return "NECROBINDER";
        if (low.Contains("silent") || low.Contains("静默") || low.Contains("猎手")) return "SILENT";
        return "";
    }

    private void ApplyModelMetaFromReply(JsonObject reply, bool isFullHello)
    {
        if (reply["model"] is JsonObject mo)
        {
            string? name = (string?)mo["name"];
            if (!string.IsNullOrEmpty(name)) _liveModelName = name;
            string? file = (string?)mo["file"];
            if (!string.IsNullOrEmpty(file)) _liveModelFile = file;
            string? ch = (string?)mo["character"];
            if (!string.IsNullOrEmpty(ch)) _liveModelCharacter = Labels.NormalizeCharacterId(ch);
            else if (isFullHello) _liveModelCharacter = "";
            if (mo["version"] is JsonValue mv && mv.TryGetValue(out int mvi))
            {
                _liveModelVersion = mvi;
            }
            if (mo["is_dread"] is JsonValue mid && mid.TryGetValue(out bool midVal))
            {
                _liveModelIsDread = midVal;
            }
            else if (isFullHello)
            {
                _liveModelIsDread = null;
            }
        }
        else if (reply["model"] is JsonValue rmn && rmn.TryGetValue(out string? rmName) && !string.IsNullOrEmpty(rmName))
        {
            _liveModelName = rmName;
        }
        if (reply["version"] is JsonValue rmv && rmv.TryGetValue(out int rmVer))
        {
            _liveModelVersion = rmVer;
        }
        if (reply["model_file"] is JsonValue mf && mf.TryGetValue(out string? mfStr) && !string.IsNullOrEmpty(mfStr))
        {
            _liveModelFile = mfStr;
        }
        if (reply.ContainsKey("model_character"))
        {
            string? mc = reply["model_character"] is JsonValue mcv && mcv.TryGetValue(out string? mcs) ? mcs : null;
            _liveModelCharacter = string.IsNullOrEmpty(mc) ? "" : Labels.NormalizeCharacterId(mc);
        }
        if (reply.ContainsKey("model_is_dread"))
        {
            _liveModelIsDread = reply["model_is_dread"] is JsonValue mdv && mdv.TryGetValue(out bool mdVal) ? mdVal : null;
        }
        if (reply.ContainsKey("frame_character"))
        {
            string? fc = reply["frame_character"] is JsonValue fcv && fcv.TryGetValue(out string? fcs) ? fcs : null;
            if (!string.IsNullOrEmpty(fc))
            {
                _liveFrameCharacter = Labels.NormalizeCharacterId(fc);
            }
        }
        if (reply["selection_mode"] is JsonValue smv && smv.TryGetValue(out string? smStr) && !string.IsNullOrEmpty(smStr))
        {
            _liveSelectionMode = smStr;
        }
        if (reply["selected_model"] is JsonValue selV && selV.TryGetValue(out string? selStr) && !string.IsNullOrEmpty(selStr))
        {
            _liveSelectedModel = selStr;
        }
        if (reply.ContainsKey("auto_switch_error"))
        {
            string? err = reply["auto_switch_error"] is JsonValue ev && ev.TryGetValue(out string? es) ? es : null;
            _autoSwitchError = err ?? "";
        }
        if (reply["available_models"] is JsonArray arr)
        {
            _availableModels.Clear();
            for (int i = 0; i < arr.Count; i++)
            {
                if (arr[i] is not JsonObject item) continue;
                string file = (string?)item["file"] ?? "";
                if (string.IsNullOrEmpty(file)) continue;
                string id = (string?)item["id"] ?? file;
                string ch = item["character"] is JsonValue cv && cv.TryGetValue(out string? cs) && !string.IsNullOrEmpty(cs)
                    ? Labels.NormalizeCharacterId(cs)
                    : "";
                bool active = item["active"]?.GetValue<bool>() == true;
                bool failed = item["failed"]?.GetValue<bool>() == true;
                bool isDread = item["is_dread"] is JsonValue idv && idv.TryGetValue(out bool idb) && idb;
                _availableModels.Add(new ModelOption(file, ch, active, failed, id, isDread));
            }
        }
        else if (!string.IsNullOrEmpty(_liveModelFile) && _availableModels.Count > 0)
        {
            // Keep Active indicator synced after infer auto-switches even before list_models runs.
            for (int i = 0; i < _availableModels.Count; i++)
            {
                ModelOption cur = _availableModels[i];
                bool act = string.Equals(cur.File, _liveModelFile, StringComparison.OrdinalIgnoreCase)
                    || string.Equals(cur.Id, _liveSelectedModel, StringComparison.OrdinalIgnoreCase);
                if (cur.Active != act)
                {
                    _availableModels[i] = new ModelOption(cur.File, cur.Character, act, cur.Failed, cur.Id, cur.IsDread);
                }
            }
        }
    }

    private void PollControlReplies()
    {
        while (true)
        {
            JsonObject? reply = _client.TakeControlReply(out long cserial);
            if (reply == null)
            {
                return;
            }
            string op = (string?)reply["op"] ?? "";
            if (op == "sl_search")
            {
                _autoPlay.OnSlSearchReply(cserial, reply);
                continue;
            }
            if (reply["ok"]?.GetValue<bool>() != true)
            {
                string err = (string?)reply["error"] ?? "unknown error";
                Log.Warn($"control request #{cserial} failed: {err}");
                if (cserial == _pendingSelectSerial)
                {
                    _modelSwitching = false;
                    _modelSwitchError = err;
                }
                else if (_availableModels.Count == 0)
                {
                    PopulateLocalFallbackModels();
                }
                SyncSettingsModelState();
                UpdateMismatchWarning();
                ConnectionStatus(null);
                continue;
            }
            ApplyModelMetaFromReply(reply, isFullHello: op == "select_model");
            if (op == "select_model" || cserial == _pendingSelectSerial)
            {
                _modelSwitching = false;
                _modelSwitchError = "";
                _serverError = "";
                _rfMismatchStreak = 0;
                _lastMismatchRf = 0;
                if (reply["reset_flags"] is JsonValue rfv && rfv.TryGetValue(out int rf))
                {
                    ApplyResetFlags(rf);
                }
                else if (reply["model"]?["tokenizer"]?["reset_flags"] is JsonValue mrf && mrf.TryGetValue(out int mrfVal))
                {
                    ApplyResetFlags(mrfVal);
                }
                if (_shownState == ScanState.Ask && (_lastHash != 0 || _step > 0))
                {
                    _skipNextStepIncrement = true;
                }
                _lastHash = 0;
                _reply = null;
                _runPwin = null;
                _topBarWinRate.SetWinRate(null);
                _askedOpen = false;
                _askedHash = 0;
                _askedStep = -1;
                _prevAction = -1;
                _prevStepId = -1;
                _shownMapPeek = false;
                _nextScan = 0;
                Log.Info($"model switched -> file={_liveModelFile} char={_liveModelCharacter} mode={_liveSelectionMode} rf={_frames.CurrentResetFlags}");
            }
            SyncSettingsModelState();
            UpdateHeaderModel();
            UpdateMismatchWarning();
            ConnectionStatus(null);
            Render();
        }
    }

    private bool IsSevereCharacterMismatch()
    {
        if (!string.IsNullOrEmpty(_modelSwitchError))
        {
            return true;
        }
        if (!_client.Connected)
        {
            return false;
        }
        string runChar = CurrentRunCharacterId();
        string modelChar = _liveModelCharacter;
        return !string.IsNullOrEmpty(runChar)
            && !string.IsNullOrEmpty(modelChar)
            && !string.Equals(runChar, modelChar, StringComparison.OrdinalIgnoreCase);
    }

    private string? BuildMismatchWarning(out bool severe)
    {
        severe = false;
        bool zh = Labels.Chinese;
        string pausedNote = _autoPlay.Enabled
            ? (zh ? "（自动爬塔已暂停）" : " (Auto-Play paused)")
            : "";
        if (!string.IsNullOrEmpty(_modelSwitchError))
        {
            severe = true;
            return (zh ? $"⚠ 切换模型失败：{_modelSwitchError}" : $"⚠ Model switch failed: {_modelSwitchError}") + pausedNote;
        }
        if (!_client.Connected)
        {
            return null;
        }
        string runChar = CurrentRunCharacterId();
        string modelChar = _liveModelCharacter;
        if (!string.IsNullOrEmpty(runChar) && !string.IsNullOrEmpty(modelChar)
            && !string.Equals(runChar, modelChar, StringComparison.OrdinalIgnoreCase))
        {
            severe = true;
            string runName = Labels.CharacterName(runChar);
            string modelName = Labels.CharacterName(modelChar);
            string fileNote = string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : _liveModelFile;
            if (string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase))
            {
                return (zh
                    ? $"⚠ 角色与模型不匹配：当前【{runName}】，已手动固定【{modelName}】模型（{fileNote}）— 请按 {_cfg.SettingsKey} 切回自动或更换模型"
                    : $"⚠ Character/model mismatch: playing [{runName}] with pinned [{modelName}] model ({fileNote}) — press {_cfg.SettingsKey} to switch or restore Auto") + pausedNote;
            }
            if (!string.IsNullOrEmpty(_autoSwitchError))
            {
                return (zh
                    ? $"⚠ 自动切换【{runName}】模型失败：{_autoSwitchError}（当前仍使用【{modelName}】模型）"
                    : $"⚠ Auto-switch for [{runName}] failed: {_autoSwitchError} (still using [{modelName}] model)") + pausedNote;
            }
            return (zh
                ? $"⚠ 角色与模型不匹配：当前【{runName}】，模型目录未找到对应权重，当前使用【{modelName}】模型 — 请放入对应 .pt 或按 {_cfg.SettingsKey} 手动切换"
                : $"⚠ Character/model mismatch: playing [{runName}], no matching .pt in models/ (using [{modelName}] model) — add {runName} .pt or press {_cfg.SettingsKey}") + pausedNote;
        }
        if (!string.IsNullOrEmpty(_autoSwitchError) && !string.IsNullOrEmpty(runChar))
        {
            severe = false;
            return zh
                ? $"⚠ 自动切换模型异常：{_autoSwitchError}"
                : $"⚠ Auto-switch warning: {_autoSwitchError}";
        }
        if (_liveModelIsDread.HasValue
            && string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase))
        {
            GameMode runMode = CurrentRunGameModeEnum();
            string fileNote = string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : _liveModelFile;
            if (runMode == GameMode.Standard && _liveModelIsDread.Value)
            {
                severe = false;
                return zh
                    ? $"ℹ 当前为标准模式，已手动固定【恐惧】模型（{fileNote}）— 可按 {_cfg.SettingsKey} 切回自动匹配"
                    : $"ℹ Standard run with pinned [Dread] model ({fileNote}) — press {_cfg.SettingsKey} to restore Auto";
            }
            if (runMode == GameMode.Dread && !_liveModelIsDread.Value)
            {
                severe = false;
                return zh
                    ? $"ℹ 当前为恐惧模式，已手动固定【标准】模型（{fileNote}）— 可按 {_cfg.SettingsKey} 切回自动匹配"
                    : $"ℹ Dread run with pinned [Standard] model ({fileNote}) — press {_cfg.SettingsKey} to restore Auto";
            }
        }
        return null;
    }

    private void UpdateMismatchWarning()
    {
        string? warn = BuildMismatchWarning(out bool severe);
        _hud.SetWarning(warn, severe);
        SyncSettingsModelState(warn, severe);
    }

    private void SyncSettingsModelState()
    {
        string? warn = BuildMismatchWarning(out bool severe);
        SyncSettingsModelState(warn, severe);
    }

    private string CurrentProtocolTag()
    {
        SpireHost.Obs.Encoding.EncoderOptions o = _frames.Encoder.Options;
        if (o.Calc6r6Truth) return "Calc6r6";
        if (o.UseCalc6r5) return "Calc6r5";
        if (o.Calc6Truth) return "Calc6r4";
        if (o.Calc5Truth) return "Calc5";
        if (o.Calc4Truth) return "Calc4";
        if (o.PublicInputsV2 && o.Calc) return "Calc3";
        if (o.PublicInputsV2) return "PubV2";
        return o.Calc ? "Calc" : "";
    }

    private void SyncSettingsModelState(string? warn, bool severe)
    {
        if (!_client.Connected && _availableModels.Count == 0)
        {
            PopulateLocalFallbackModels();
        }
        string mode = _client.Connected
            ? _liveSelectionMode
            : (string.Equals(_cfg.SelectedModel, "auto", StringComparison.OrdinalIgnoreCase) ? "auto" : "manual");
        string selected = _client.Connected ? _liveSelectedModel : (_cfg.SelectedModel ?? "auto");
        _settings.SetModelState(
            _availableModels,
            mode,
            selected,
            _client.Connected ? (string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : _liveModelFile) : "",
            _liveModelCharacter,
            CurrentRunCharacterId(),
            _modelSwitching,
            warn,
            severe,
            _liveModelVersion,
            _client.Connected ? CurrentProtocolTag() : null);
    }

    private void Keys()
    {
        bool h = Input.IsKeyPressed(_highlightKey);
        bool d = Input.IsKeyPressed(_detailKey);
        bool t = Input.IsKeyPressed(_toggleKey);
        bool a = Input.IsKeyPressed(_assistKey);
        bool ap = Input.IsKeyPressed(_autoplayKey);
        bool st = Input.IsKeyPressed(_settingsKey);
        bool learn = Input.IsKeyPressed(_learningKey);

        if (h && !_highlightDown)
        {
            _marks.Enabled = !_marks.Enabled;
            _cfg.HighlightEnabled = _marks.Enabled;
            _cfg.Save(_configPath);
            _lastMarked = -1;
            _settings.RefreshFromConfig();
            Render();
        }
        if (t && !_toggleDown)
        {
            _hud.Toggle();
            Render();
        }
        if (d && !_detailDown)
        {
            _hud.ToggleDetail();
            Render();
        }
        if (a && !_assistDown && _cfg.AssistClickEnabled)
        {
            AssistTop();
        }
        if (ap && !_autoplayDown)
        {
            _autoPlay.Enabled = !_autoPlay.Enabled;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = _autoPlay.Enabled && IsSevereCharacterMismatch();
            RefreshBackgroundGuard();
            Log.Info("hotkey auto-play -> " + (_autoPlay.Enabled ? "ON" : "OFF") + (_autoPlayMismatchPaused ? " (paused: mismatch)" : ""));
            _settings.RefreshFromConfig();
            ConnectionStatus(null);
            Render();
        }
        if (learn && !_learningDown)
        {
            SetLearningMode(!_cfg.LearningModeEnabled);
        }
        if (st && !_settingsDown)
        {
            _settings.Toggle();
        }

        _highlightDown = h;
        _detailDown = d;
        _toggleDown = t;
        _assistDown = a;
        _autoplayDown = ap;
        _settingsDown = st;
        _learningDown = learn;
    }

    private void SetLearningMode(bool enabled)
    {
        _cfg.LearningModeEnabled = enabled;
        _cfg.Save(_configPath);
        _learning.SetBlindMode(_cfg.LearningBlindMode);
        _learning.SetEnabled(enabled);
        _learningRenderedSerial = -1;
        _lastMarked = -1;
        _settings.RefreshFromConfig();
        if (enabled && _cfg.LearningAutoExplain)
        {
            RequestDeepExplain(force: false);
        }
        RenderLearning();
        Render();
    }

    /// <summary>Applies the recommended action of the current decision (only when assist_click_enabled is true).</summary>
    public bool AssistTop()
    {
        JsonObject? reply = AskReply;
        Decision? d = AskDecision;
        if (reply == null || d == null || Assist == null)
        {
            return false;
        }
        if (reply["actions"] is not JsonArray acts || acts.Count == 0 || acts[0]?["row"] is not JsonValue rv || !rv.TryGetValue(out int row))
        {
            return false;
        }
        if (row < 0 || row >= d.Actions.Count)
        {
            return false;
        }
        Assist(d, row);
        return true;
    }

    private void ResetRunState()
    {
        AskDecision = null;
        _lastHash = 0;
        _solverHudActive = false;
        _shownSerial = -1;
        _shownDecision = null;
        _reply = null;
        _runPwin = null;
        _topBarWinRate.SetWinRate(null);
        _shownActions.Clear();
        _shownLabels.Clear();
        _shownPicked.Clear();
        _shownSelection = null;
        _shownAutoIndex = -1;
        _ranked.Clear();
        _lastMarked = -1;
        _asked.Clear();
        _askedLabels.Clear();
        _askedOpen = false;
        _askedHash = 0;
        _askedStep = -1;
        _askedSelection = null;
        _askedReply = null;
        _prevAction = -1;
        _prevStepId = -1;
        _shownMapPeek = false;
        _step = 0;
        _autoSteps = 0;
        _skipNextStepIncrement = false;
        _serverError = "";
        _liveFrameCharacter = "";
        _learningPrompt = "";
        _learningRenderedSerial = -1;
        _learningKimiPromptSerial = -1;
        _explainReply = null;
        _explainSerial = -1;
        _explainRequestedSerial = -1;
        _explainTargetDecisionSerial = -1;
        _explainPending = false;
        _explainCompareRow = -1;
        _prevReviewLabels.Clear();
        _prevReviewPrompt = "";
        _latestStepReview = null;
        _runKeyDivergences.Clear();
        _reviewEpisode = -1;
        _slReplayRoom = null;
        _slReplayActions.Clear();
        _slReplayComplete = true;
        _lastUnsupportedSlMode = GameMode.None;
        _runReviewedSteps = 0;
        _runTopMatches = 0;
        _runBookLines = 0;
        _runBlunders = 0;
        _runDetDeltaPwin = 0.0;
        _kimiForDivergence = false;
        _learningRequest++;
        try { _kimiCts?.Cancel(); _kimiCts?.Dispose(); } catch { }
        _kimiCts = null;
        _learning.ClearRunReviews();
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        InputLog.Events.Clear();
    }

    private void Step(double nowMs)
    {
        ScanGeneration++;
        ScanResult r = _scanner.Scan();
        LastScan = r;
        if (r.State is ScanState.NoRun or ScanState.Multiplayer)
        {
            ResetRunState();
            _shownState = r.State;
            if (r.State == ScanState.Multiplayer)
            {
                _hud.SetStatus(Labels.Chinese ? "多人对局：暂不支持" : "multiplayer run: not supported");
                _hud.SetQuickActions(null);
            }
            else if (!_client.Connected)
            {
                ConnectionStatus(null);
            }
            else
            {
                UpdateHeaderModel();
                string readyText = !_autoPlay.Enabled && _autoPlay.MpHost
                    ? (Labels.Chinese
                        ? $"本地 AI 已就绪 · 联机建房模式已开（按 {_cfg.AutoplayKey} 或点下方按钮启动）"
                        : $"AI ready · MP Auto-Host armed (press {_cfg.AutoplayKey} or click below)")
                    : !_autoPlay.Enabled && _autoPlay.MpSparring
                        ? (Labels.Chinese
                            ? $"本地 AI 已就绪 · 陪练接邀请已开（按 {_cfg.AutoplayKey} 或点「🤖 陪练」启动）"
                            : $"AI ready · MP Sparring armed (press {_cfg.AutoplayKey} or click Bot)")
                        : (Labels.Chinese ? "本地 AI 已就绪 · 等待对局开始" : "AI server ready · waiting for a run");
                string statusText = !string.IsNullOrEmpty(_autoPlayWarning)
                    ? _autoPlayWarning
                    : (!string.IsNullOrEmpty(_autoPlay.LobbyStatusText) ? _autoPlay.LobbyStatusText : readyText);
                _hud.SetStatus(statusText);
                SyncNoRunQuickActions();
            }
            _hud.SetContext("");
            _hud.ClearRows();
            _hud.SetMetrics(null, null, null, null, null);
            _marks.Clear();
            UpdateMismatchWarning();
            RenderLearning();
            return;
        }
        if (r.State == ScanState.Busy)
        {
            AskDecision = null;
            _marks.Clear();
            _lastMarked = -1;
            string busyMsg = Labels.Chinese ? "等待中 · " + BusyText(r.Note) : "waiting · " + r.Note;
            if (!string.IsNullOrEmpty(_autoPlay.RunStatusText))
            {
                busyMsg += " | " + _autoPlay.RunStatusText;
            }
            ConnectionStatus(busyMsg);
            UpdateMismatchWarning();
            return;
        }
        Decision d = r.Decision;
        int episode = _scanner.Episode;
        if (episode != _lastEpisode)
        {
            _lastEpisode = episode;
            ResetRunState();
            _autoPlayWarning = "";
        }
        bool isMapPeek = r.State == ScanState.Ask
            && d.Kind == DecisionKind.Map
            && (r.MapPeek || (_askedOpen && _askedKind != DecisionKind.Map && InputLog.Events.Count == 0));
        long t0 = Stopwatch.GetTimestamp();
        int encodedStep = (_skipNextStepIncrement && r.State == ScanState.Ask && !isMapPeek && _step > 0) ? _step : _step + 1;
        byte[] frame = _frames.Encode(d, episode, encodedStep, _autoSteps);
        _encodeMs = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
        ulong hash = FrameSource.ContentHash(frame);
        bool autoUxGuardOff = _autoPlay.Enabled;
        if (autoUxGuardOff) hash ^= 0x517CC1B727220A95UL;
        if (_autoPlay.SlSolverOwnsCombat && d.Kind is DecisionKind.Combat or DecisionKind.CardSelect)
        {
            _solverHudActive = true;
            AskDecision = null;
            _explainCompareRow = -1;
            _explainPending = false;
            RenderSolverOwnedHud();
            return;
        }
        if (_solverHudActive)
        {
            _solverHudActive = false;
            _lastHash = 0;
            _reply = null;
            Log.Info("solver HUD released; forcing fresh policy inference for current frame");
        }
        AskDecision = r.State == ScanState.Ask ? d : null;
        if (hash == _lastHash)
        {
            double sinceInferPostMs = _lastInferPostTicks == 0 ? 0.0 : (Stopwatch.GetTimestamp() - _lastInferPostTicks) * 1000.0 / Stopwatch.Frequency;
            bool inferRequestStuck = r.State == ScanState.Ask
                && _reply == null
                && !_modelSwitching
                && !_autoPlay.SlSolverOwnsCombat
                && _lastInferReq != null
                && _lastInferReq.Serial == _serial
                && _lastInferPostTicks != 0
                && sinceInferPostMs > 4000.0
                && (_client.Connected ? !_client.InferBusyOrPending : false);
            if (inferRequestStuck)
            {
                Request stuckReq = _lastInferReq!;
                _lastInferPostTicks = Stopwatch.GetTimestamp();
                _client.Post(stuckReq);
                Log.Warn($"infer reply missing >4000ms on unchanged frame while client idle; re-posting serial #{stuckReq.Serial} kind={d.Kind}");
            }
            if (_askedOpen && _shownState == ScanState.Ask && !_shownMapPeek && InputLog.Events.Count > 0)
            {
                InputLog.PruneUnmatched(_asked);
            }
            ConnectionStatus(null);
            UpdateMismatchWarning();
            if (!_settings.Visible && _lastMarked < 0 && ((_shownSerial == _serial && _reply != null) || _shownState == ScanState.Auto))
            {
                Render();
            }
            return;
        }
        bool uiConfirmHold = r.State == ScanState.Auto && r.UiOnly;
        bool returnToAsked = r.State == ScanState.Ask && !isMapPeek && _askedOpen && hash == _askedHash && InputLog.Events.Count == 0;
        bool holdAsked = uiConfirmHold || isMapPeek || returnToAsked;
        if (returnToAsked && _askedStep > 0 && encodedStep != _askedStep)
        {
            frame = _frames.Encode(d, episode, _askedStep, _autoSteps);
        }
        _lastHash = hash;
        _serverError = "";
        if (!holdAsked)
        {
            ResolvePrevious(r);
        }
        _shownState = r.State;
        _shownDecision = d;
        _shownKind = d.Kind;
        _shownMapPeek = isMapPeek;
        _shownActions.Clear();
        _shownActions.AddRange(d.Actions);
        _shownAutoIndex = r.AutoIndex;
        _shownSelection = d.Kind == DecisionKind.CardSelect ? r.Selection : null;
        _shownSelKind = d.Context is CardSelectContext scx ? scx.Kind : CardSelectKind.Unknown;
        _shownPicked.Clear();
        if (d.Context is CardSelectContext scx2)
        {
            _shownPicked.AddRange(scx2.Picked);
        }
        _lastMarked = -1;
        _shownLabels.Clear();
        for (int i = 0; i < d.Actions.Count; i++)
        {
            _shownLabels.Add(Labels.Of(d, i));
        }
        _contextLine = ContextLine(d, r);
        _reply = null;
        _explainCompareRow = -1;
        _explainPending = false;
        Request req = new Request { Serial = ++_serial, Frame = frame };
        _lastInferReq = req;
        _lastInferPostTicks = Stopwatch.GetTimestamp();
        req.Header["op"] = "infer";
        req.Header["id"] = _serial;
        req.Header["game"] = _session + "-" + episode;
        req.Header["reset_flags"] = _frames.CurrentResetFlags;
        if (autoUxGuardOff)
        {
            req.Header["ux_guard"] = false;
        }
        string runGameMode = CurrentRunGameMode();
        if (!string.IsNullOrEmpty(runGameMode))
        {
            req.Header["game_mode"] = runGameMode;
        }
        bool advanceAsk = r.State == ScanState.Ask && !isMapPeek && !returnToAsked;
        int loggedPrev = advanceAsk ? _prevAction : -1;
        if (advanceAsk)
        {
            if (_skipNextStepIncrement && _step > 0)
            {
                _skipNextStepIncrement = false;
            }
            else
            {
                _step++;
                _skipNextStepIncrement = false;
            }
            req.Header["prev_action"] = _prevAction;
            if (_prevStepId >= 0)
            {
                req.Header["prev_step_id"] = _prevStepId;
            }
            req.Header["peek"] = false;
            _autoSteps = 0;
            _asked.Clear();
            _asked.AddRange(d.Actions);
            _askedLabels.Clear();
            _askedLabels.AddRange(_shownLabels);
            _askedKind = d.Kind;
            _askedSelection = r.Selection;
            _askedPicked = r.Selection != null ? (int[])r.Selection.Context.OptionPicked.Clone() : Array.Empty<int>();
            _askedHash = hash;
            _askedStep = _step;
            _askedOpen = true;
            _askedReply = null;
            _prevAction = -1;
            _prevStepId = -1;
        }
        else
        {
            if (r.State == ScanState.Auto && !r.UiOnly)
            {
                _autoSteps++;
            }
            req.Header["prev_action"] = -1;
            req.Header["peek"] = true;
        }
        if (_cfg.DumpFrames)
        {
            string dir = Path.Combine(Log.Dir, "frames", _session + "-" + episode);
            Directory.CreateDirectory(dir);
            File.WriteAllBytes(Path.Combine(dir, $"{_serial:D5}-{d.Kind}{(r.State == ScanState.Auto ? "-auto" : "")}.bin"), frame);
        }
        _client.Post(req);
        Log.Info($"decision #{_serial} {r.State} {d.Kind} actions={d.Actions.Count} prev={loggedPrev} peek={!advanceAsk} encode={_encodeMs:0.00}ms bytes={frame.Length}");
        ConnectionStatus(null);
        Render();
        _ = nowMs;
    }

    private void TrackSlReplayRoom(ScanResult now)
    {
        if (_autoPlay.SolverSessionMode)
        {
            return;
        }
        AbstractRoom? room = RunManager.Instance?.DebugOnlyGetState()?.CurrentRoom;
        if (!ReferenceEquals(room, _slReplayRoom))
        {
            _slReplayRoom = room;
            _slReplayActions.Clear();
            _slReplayComplete = true;
            _slSkipResolvedAction = _askedOpen;
        }
    }

    private void TrackSlReplayAction(int action)
    {
        if (_autoPlay.SolverSessionMode)
        {
            return;
        }
        if (_slSkipResolvedAction)
        {
            _slSkipResolvedAction = false;
            return;
        }
        if (action < 0)
        {
            if (InputLog.Events.Count > 0)
            {
                _slReplayComplete = false;
                Log.Warn("external SL could not resolve a recorded input; replay disabled for this room");
            }
            return;
        }
        _slReplayActions.Add(action);
    }

    private void ResolvePrevious(ScanResult now)
    {
        TrackSlReplayRoom(now);
        if (!_askedOpen)
        {
            if (now.State == ScanState.Auto)
            {
                int autoAction = InputLog.Match(now.Decision.Actions, InputLog.Events);
                if (autoAction < 0 && now.Decision.Actions.Count == 1)
                {
                    autoAction = now.AutoIndex;
                }
                TrackSlReplayAction(autoAction);
            }
            InputLog.Events.Clear();
            return;
        }
        int resolvedStep = _askedStep;
        _askedOpen = false;
        _prevReviewLabels.Clear();
        _prevReviewLabels.AddRange(_askedLabels);
        _prevReviewPrompt = _learningPrompt;
        _askedHash = 0;
        _askedStep = -1;
        int action = _askedKind == DecisionKind.CardSelect && _askedSelection != null
            ? SelectionStep(now)
            : InputLog.Match(_asked, InputLog.Events);
        TrackSlReplayAction(action);
        InputLog.Events.Clear();
        _prevAction = action;
        _prevStepId = action >= 0 ? resolvedStep : -1;
        if (_cfg.LogDecisions)
        {
            DecisionLog(action);
        }
    }

    private int SelectionStep(ScanResult now)
    {
        CardSelectBuilder sel = _askedSelection!;
        if (now.Selection != null && ReferenceEquals(now.Selection.Prompt, sel.Prompt))
        {
            int[] picked = now.Selection.Context.OptionPicked;
            int changed = -1;
            for (int i = 0; i < picked.Length; i++)
            {
                int diff = picked[i] - _askedPicked[i];
                if (diff == 0)
                {
                    continue;
                }
                if (diff != 1 || changed >= 0)
                {
                    return -1;
                }
                changed = i;
            }
            return changed < 0 ? -1 : FindAsked(Verb.SelectCard, changed);
        }
        if (sel.Prompt.Task == null || !sel.Prompt.Task.IsCompletedSuccessfully)
        {
            return -1;
        }
        int before = 0;
        foreach (int c in _askedPicked)
        {
            before += c;
        }
        object? result = sel.Prompt.Task.GetType().GetProperty("Result")!.GetValue(sel.Prompt.Task);
        List<CardModel> final = result switch
        {
            CardModel one => new List<CardModel> { one },
            IEnumerable<CardModel> many => new List<CardModel>(many),
            _ => new List<CardModel>(),
        };
        if (final.Count == 0)
        {
            int skip = FindAsked(Verb.Skip, -1);
            return skip >= 0 ? skip : FindAsked(Verb.Cancel, -1);
        }
        if (final.Count == before)
        {
            return FindAsked(Verb.ConfirmSelection, -1);
        }
        if (final.Count == before + 1)
        {
            foreach (CardModel c in final)
            {
                int o = sel.OrdinalOf(c);
                if (o >= 0 && _askedPicked[o] < CountIn(final, sel, o))
                {
                    return FindAsked(Verb.SelectCard, o);
                }
            }
        }
        return -1;
    }

    private static int CountIn(List<CardModel> cards, CardSelectBuilder sel, int ordinal)
    {
        int n = 0;
        foreach (CardModel c in cards)
        {
            if (sel.OrdinalOf(c) == ordinal)
            {
                n++;
            }
        }
        return n;
    }

    private int FindAsked(Verb verb, int sourceIndex)
    {
        for (int i = 0; i < _asked.Count; i++)
        {
            if (_asked[i].Verb == verb && (sourceIndex < 0 || _asked[i].Source.Index == sourceIndex))
            {
                return i;
            }
        }
        return -1;
    }

    private void DecisionLog(int action)
    {
        JsonObject? reply = _askedReply;
        JsonArray top = new JsonArray();
        if (reply?["actions"] is JsonArray acts)
        {
            for (int i = 0; i < Math.Min(3, acts.Count); i++)
            {
                int row = (int)acts[i]!["row"]!;
                top.Add(new JsonObject { ["row"] = row, ["label"] = row < _askedLabels.Count ? _askedLabels[row] : "?", ["prob"] = (double)acts[i]!["prob"]! });
            }
        }
        JsonObject line = new JsonObject
        {
            ["t"] = DateTime.Now.ToString("o"),
            ["game"] = _session + "-" + _lastEpisode,
            ["step"] = _step,
            ["kind"] = _askedKind.ToString(),
            ["pwin"] = reply?["pwin"]?.DeepClone(),
            ["ux_guard_event"] = reply?["ux_guard_event"]?.DeepClone(),
            ["top3"] = top,
            ["chosen"] = action,
            ["chosen_label"] = action >= 0 && action < _askedLabels.Count ? _askedLabels[action] : null,
            ["agrees"] = top.Count > 0 && action >= 0 && (int)top[0]!["row"]! == action,
        };
        File.AppendAllText(Path.Combine(Log.Dir, "decisions-" + DateTime.Now.ToString("yyyyMMdd") + ".jsonl"), line.ToJsonString() + "\n");
    }

    private void PollReply()
    {
        JsonObject? reply = _client.TakeReply(out long serial);
        if (reply == null)
        {
            return;
        }
        // Always sync model metadata and reset_flags even if a newer scan superseded this serial,
        // so a slow auto-switch / reset_flags_mismatch negotiation is never dropped.
        ApplyModelMetaFromReply(reply, isFullHello: false);
        if (reply["reset_flags"] is JsonValue rfv && rfv.TryGetValue(out int rf))
        {
            bool changed = ApplyResetFlags(rf);
            if (reply["ok"]?.GetValue<bool>() != true && string.Equals((string?)reply["error"], "reset_flags_mismatch", StringComparison.Ordinal))
            {
                if (changed)
                {
                    _rfMismatchStreak = 0;
                    _lastMismatchRf = rf;
                }
                else
                {
                    if (_lastMismatchRf == rf)
                    {
                        _rfMismatchStreak++;
                    }
                    else
                    {
                        _lastMismatchRf = rf;
                        _rfMismatchStreak = 1;
                    }
                    if (_rfMismatchStreak >= 2)
                    {
                        _shownSerial = serial;
                        _reply = null;
                        _serverError = Labels.Chinese
                            ? $"观测协议不匹配 (reset_flags={rf})：请确认 SpireAdvisor Mod 与本地推理服务已同步更新到同一版本"
                            : $"Frame schema mismatch (reset_flags={rf}): ensure SpireAdvisor mod and inference server are updated to the same version";
                        UpdateHeaderModel();
                        UpdateMismatchWarning();
                        ConnectionStatus(null);
                        Render();
                        return;
                    }
                    _lastHash = 0;
                    _reply = null;
                    _askedOpen = false;
                    _askedHash = 0;
                    _askedStep = -1;
                    _prevAction = -1;
                    _prevStepId = -1;
                    _shownMapPeek = false;
                }
                _serverError = "";
                if (_shownState == ScanState.Ask && _step > 0)
                {
                    _skipNextStepIncrement = true;
                }
                _nextScan = 0;
                UpdateHeaderModel();
                UpdateMismatchWarning();
                return;
            }
        }
        if (serial != _serial)
        {
            return;
        }
        if (reply["ok"]?.GetValue<bool>() != true)
        {
            _shownSerial = serial;
            _reply = null;
            _serverError = (Labels.Chinese ? "推理服务报错: " : "server error: ") + (string?)reply["error"];
            UpdateHeaderModel();
            UpdateMismatchWarning();
            ConnectionStatus(null);
            Render();
            return;
        }
        _rfMismatchStreak = 0;
        _lastMismatchRf = 0;
        _serverError = "";
        if (_shownState == ScanState.Ask && reply["actions"] is JsonArray checkActs)
        {
            for (int i = 0; i < checkActs.Count; i++)
            {
                if (checkActs[i] is not JsonObject ca || ca["row"] is not JsonValue crv || !crv.TryGetValue(out int rIdx) || rIdx < 0 || rIdx >= _shownLabels.Count)
                {
                    Log.Warn($"dropping reply #{serial} with out-of-range row for {_shownLabels.Count} labels; forcing fresh infer");
                    _lastHash = 0;
                    _reply = null;
                    _nextScan = 0;
                    return;
                }
            }
        }
        _shownSerial = serial;
        _reply = reply;
        _explainReply = null;
        _explainSerial = -1;
        _explainPending = false;
        _explainCompareRow = -1;
        if (_shownState == ScanState.Ask && !_shownMapPeek)
        {
            _askedReply = reply;
        }
        if (_lastEpisode != _reviewEpisode)
        {
            _reviewEpisode = _lastEpisode;
            _latestStepReview = null;
            _runKeyDivergences.Clear();
            _runReviewedSteps = 0;
            _runTopMatches = 0;
            _runBookLines = 0;
            _runBlunders = 0;
            _runDetDeltaPwin = 0.0;
            _learning.ClearRunReviews();
        }
        if (reply["step_review"] is JsonObject stepRev)
        {
            StepReviewEntry? rev = LearningCoach.CreateStepReview(stepRev, _prevReviewLabels, _prevReviewPrompt);
            if (rev != null)
            {
                _latestStepReview = rev;
                _runReviewedSteps++;
                if (rev.Grade == "top") _runTopMatches++;
                else if (rev.Grade == "book") _runBookLines++;
                if (rev.Grade == "blunder") _runBlunders++;
                if (!rev.Stochastic && !rev.Agreed) _runDetDeltaPwin += rev.DeltaPwin;
                if (rev.IsKeyDivergence)
                {
                    _runKeyDivergences.Add(rev);
                    if (_runKeyDivergences.Count > 40)
                    {
                        _runKeyDivergences.RemoveAt(0);
                    }
                }
                RunReviewStats stats = new RunReviewStats(
                    _runReviewedSteps,
                    _runTopMatches,
                    _runBookLines,
                    _runKeyDivergences.Count,
                    _runBlunders,
                    _runDetDeltaPwin);
                _learning.SetStepReview(rev, _runKeyDivergences, stats);
            }
        }
        if (_cfg.LearningModeEnabled && _cfg.LearningAutoExplain && _shownState == ScanState.Ask)
        {
            RequestDeepExplain(force: false);
        }
        ConnectionStatus(null);
        Render();
    }

    private void PollExplainReply()
    {
        JsonObject? ex = _client.TakeExplainReply(out long reqSeq);
        if (ex == null || reqSeq != _explainSeq || _explainTargetDecisionSerial != _serial)
        {
            return;
        }
        _explainPending = false;
        if (ex["ok"]?.GetValue<bool>() != true)
        {
            Log.Warn("explain request failed: " + ((string?)ex["error"] ?? "unknown"));
            if (_explainRequestedSerial == _serial)
            {
                _explainRequestedSerial = -1;
            }
            _learningRenderedSerial = -1;
            RenderLearning();
            return;
        }
        _explainReply = ex;
        _explainSerial = _serial;
        _learningRenderedSerial = -1;
        RenderLearning();
    }

    private void RequestDeepExplain(bool force, int compareRow = -1)
    {
        if (!_client.Connected || _shownState != ScanState.Ask || _shownSerial != _serial || _reply == null)
        {
            return;
        }
        if (!force && _explainRequestedSerial == _serial)
        {
            return;
        }
        if (_client.Hello?["supports_explain"]?.GetValue<bool>() == false)
        {
            return;
        }
        long reqSeq = ++_explainSeq;
        _explainRequestedSerial = _serial;
        _explainTargetDecisionSerial = _serial;
        _explainPending = true;
        Request req = new Request
        {
            Serial = reqSeq,
            Header = new JsonObject
            {
                ["op"] = "explain",
                ["id"] = _serial,
                ["game"] = _session + "-" + _lastEpisode,
                ["compare_row"] = compareRow,
            },
        };
        _client.PostExplain(req);
        _learningRenderedSerial = -1;
        RenderLearning();
    }

    private void ToggleHudSparringHeader()
    {
        if (_autoPlay.Enabled && (_autoPlay.MpSparring || _autoPlay.MpHost))
        {
            _autoPlay.Enabled = false;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = false;
            Log.Info("hud header -> MP Bot OFF");
            RefreshBackgroundGuard();
            _settings.RefreshFromConfig();
            UpdateHeaderModel();
            UpdateMismatchWarning();
            SyncNoRunQuickActions();
            _nextScan = 0;
            return;
        }
        ToggleMpSparringQuick();
    }

    private void ToggleMpSparringQuick()
    {
        bool start = !(_autoPlay.Enabled && _autoPlay.MpSparring && !_autoPlay.MpHost);
        if (start)
        {
            _cfg.AutoplayMpSparring = true;
            _cfg.AutoplayMpHost = false;
            _cfg.Save(_configPath);
            _autoPlay.ApplyConfig(_cfg);
            _autoPlay.Enabled = true;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = IsSevereCharacterMismatch();
            Log.Info("hud quick-action -> MP Sparring (Auto-Invite + Host-Follow) ON");
        }
        else
        {
            _autoPlay.Enabled = false;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = false;
            Log.Info("hud quick-action -> MP Sparring Bot OFF");
        }
        RefreshBackgroundGuard();
        _settings.RefreshFromConfig();
        UpdateHeaderModel();
        UpdateMismatchWarning();
        SyncNoRunQuickActions();
        _nextScan = 0;
    }

    private void ToggleMpHostBotQuick()
    {
        bool start = !(_autoPlay.Enabled && _autoPlay.MpHost);
        if (start)
        {
            _cfg.AutoplayMpHost = true;
            _cfg.AutoplayMpSparring = true;
            _cfg.Save(_configPath);
            _autoPlay.ApplyConfig(_cfg);
            _autoPlay.Enabled = true;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = IsSevereCharacterMismatch();
            Log.Info("hud quick-action -> MP Auto-Host Bot ON");
        }
        else
        {
            _autoPlay.Enabled = false;
            _autoPlay.ResetPending();
            _autoPlayWarning = "";
            _autoPlayMismatchPaused = false;
            Log.Info("hud quick-action -> MP Auto-Host Bot OFF");
        }
        RefreshBackgroundGuard();
        _settings.RefreshFromConfig();
        UpdateHeaderModel();
        UpdateMismatchWarning();
        SyncNoRunQuickActions();
        _nextScan = 0;
    }

    private void SyncNoRunQuickActions()
    {
        if (_shownState != ScanState.NoRun || !_client.Connected)
        {
            return;
        }
        bool zh = Labels.Chinese;
        bool sparringOn = _autoPlay.Enabled && _autoPlay.MpSparring && !_autoPlay.MpHost;
        bool hostOn = _autoPlay.Enabled && _autoPlay.MpHost;
        string sparringLabel = sparringOn
            ? (zh ? "⏹ 关闭陪练(接邀请)" : "⏹ Stop Sparring")
            : (zh ? "🤖 陪练模式(接邀请)" : "🤖 Sparring (Auto-Invite)");
        string hostLabel = hostOn
            ? (zh ? "⏹ 停止自动建房" : "⏹ Stop Auto-Host")
            : (zh ? "🏠 自动建房(24h)" : "🏠 Auto-Host (24/7)");
        _hud.SetQuickActions(new (string, Action)[]
        {
            (sparringLabel, ToggleMpSparringQuick),
            (hostLabel, ToggleMpHostBotQuick),
        });
    }

    private void ConnectionStatus(string? busy)
    {
        if (_client.Connected)
        {
            if (_shownState == ScanState.NoRun)
            {
                SyncNoRunQuickActions();
            }
            else
            {
                _hud.SetQuickActions(null);
            }
            string? status = busy;
            if (string.IsNullOrEmpty(status))
            {
                bool waitingInfer = _shownState is ScanState.Ask or ScanState.Auto && (_shownSerial != _serial || _reply == null);
                status = !string.IsNullOrEmpty(_serverError) ? _serverError
                    : _modelSwitching ? (Labels.Chinese ? "⏳ 正在切换并加载模型…" : "⏳ Switching & loading model…")
                    : waitingInfer ? (Labels.Chinese ? "⏳ 正在推理 / 切换模型…" : "⏳ Thinking / switching model…")
                    : _autoPlayMismatchPaused ? (Labels.Chinese ? "⏸ 自动爬塔已暂停：角色与模型不匹配（切换匹配模型后自动恢复）" : "⏸ Auto-Play paused: character/model mismatch (resumes once matched)")
                    : !string.IsNullOrEmpty(_autoPlayWarning) ? _autoPlayWarning
                    : !string.IsNullOrEmpty(_autoPlay.RunStatusText) ? _autoPlay.RunStatusText
                    : !string.IsNullOrEmpty(_autoPlay.LobbyStatusText) ? _autoPlay.LobbyStatusText
                    : null;
            }
            _hud.SetStatus(status);
            return;
        }

        bool zh = Labels.Chinese;
        ManagedServer? srv = _server;
        if (srv == null)
        {
            _hud.SetQuickActions(null);
            _hud.SetStatus((zh ? "未连接推理服务（自动重连中）" : "inference server not connected (retrying) ") + _cfg.ServerHost + ":" + _client.Port);
            return;
        }

        switch (srv.State)
        {
            case ManagedServerState.WaitingForModels:
                _hud.SetStatus(zh
                    ? "未找到模型权重 (.pt)：请从 GitHub 下载角色权重放入 models 目录（放好后几秒内自动启动，无需重启游戏）"
                    : "No .pt model weights found: download weights from GitHub into the models folder (auto-starts in seconds, no restart needed)");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📂 打开模型目录" : "📂 Open Models Folder", srv.OpenModelsFolder),
                    (zh ? "🌐 下载模型" : "🌐 Download Models", srv.OpenDownloadPage),
                });
                break;

            case ManagedServerState.InstallingPython:
                _hud.SetStatus(zh
                    ? "首次启动：未检测到本机 Python，正在自动下载绿色便携版 Python 3.11（仅约 11 MB，免安装不改系统）…"
                    : "First-time setup: downloading portable Python 3.11 (~11 MB, isolated, no system install)…");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.CreatingVenv:
                _hud.SetStatus(zh
                    ? "首次启动：正在自动创建独立 Python 虚拟环境，请稍候…"
                    : "First-time setup: creating isolated Python environment…");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.InstallingDeps:
                {
                    string prog = srv.Detail;
                    _hud.SetStatus(string.IsNullOrEmpty(prog)
                        ? (zh
                            ? "首次启动：正在安装 PyTorch / NumPy（自动测速选源，仅首次需 1~3 分钟）…"
                            : "First-time setup: installing PyTorch / NumPy (auto-selecting fastest mirror)…")
                        : (zh
                            ? $"首次启动：{prog}"
                            : $"First-time setup: {prog}"));
                    _hud.SetQuickActions(new (string, Action)[]
                    {
                        (zh ? "📄 查看进度日志" : "📄 View Setup Log", srv.OpenLogFile),
                    });
                    break;
                }

            case ManagedServerState.Starting:
            case ManagedServerState.Idle:
                _hud.SetStatus(zh
                    ? "正在自动启动本地 AI 推理服务并加载模型…"
                    : "Starting local AI inference server & loading model…");
                _hud.SetQuickActions(null);
                break;

            case ManagedServerState.Running:
                _client.WakeReconnect();
                _hud.SetStatus(zh
                    ? "本地 AI 推理服务已就绪，正在连接…"
                    : "Local AI inference server ready, connecting…");
                _hud.SetQuickActions(null);
                break;

            case ManagedServerState.NoPython:
                _hud.SetStatus(zh
                    ? "未检测到 Python 3.10+：请安装 Python 3.11/3.12（务必勾选 Add python.exe to PATH）后点击重试"
                    : "Python 3.10+ not found: install Python 3.11/3.12 (check 'Add to PATH') then click Retry");
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "🌐 下载 Python" : "🌐 Get Python", srv.OpenPythonDownloadPage),
                    (zh ? "🔄 重试" : "🔄 Retry", srv.RequestRestart),
                    (zh ? "📄 日志" : "📄 Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.InstallFailed:
            case ManagedServerState.Failed:
                string err = string.IsNullOrEmpty(srv.Detail) ? "" : $" ({srv.Detail})";
                _hud.SetStatus((zh ? "本地推理服务启动失败" : "Local inference server failed") + err);
                _hud.SetQuickActions(new (string, Action)[]
                {
                    (zh ? "🔄 重试" : "🔄 Retry", srv.RequestRestart),
                    (zh ? "📂 模型目录" : "📂 Models", srv.OpenModelsFolder),
                    (zh ? "📄 查看日志" : "📄 View Log", srv.OpenLogFile),
                });
                break;

            case ManagedServerState.NoServerFiles:
                _hud.SetStatus(zh
                    ? "未找到内置推理服务文件 (server/)，请手动启动推理服务或重新订阅最新工坊版本"
                    : "Bundled server/ files not found; start inference server manually or re-subscribe Workshop");
                _hud.SetQuickActions(null);
                break;

            default:
                _hud.SetQuickActions(null);
                _hud.SetStatus((zh ? "未连接推理服务（自动重连中）" : "inference server not connected (retrying) ") + _cfg.ServerHost + ":" + _client.Port);
                break;
        }
    }

    private void UpdateHeaderModel()
    {
        JsonObject? hello = _client.Hello;
        string modelLabel = string.IsNullOrEmpty(_liveModelFile) ? _liveModelName : Path.GetFileNameWithoutExtension(_liveModelFile);
        int modelVer = _liveModelVersion;
        if (string.IsNullOrEmpty(modelLabel) && hello?["model"] is JsonObject m)
        {
            modelLabel = (string?)m["name"] ?? "";
            if (m["version"] is JsonValue hv && hv.TryGetValue(out int hvi))
            {
                modelVer = hvi;
            }
        }
        string modePrefix = string.Equals(_liveSelectionMode, "manual", StringComparison.OrdinalIgnoreCase)
            ? (Labels.Chinese ? "[手动] " : "[Pin] ")
            : "";
        _hud.SetSparringState(_autoPlay.Enabled && (_autoPlay.MpSparring || _autoPlay.MpHost));
        string autoBadge = !_autoPlay.Enabled
            ? ""
            : _autoPlayMismatchPaused
                ? (Labels.Chinese ? " · 自动暂停(不匹配)" : " · AUTO PAUSED")
                : _autoPlay.SolverSessionMode
                    ? (_autoPlay.CombatOnly
                        ? (CombatSolverBridge.Available ? (Labels.Chinese ? " · 战斗求解器" : " · COMBAT SOLVER") : (Labels.Chinese ? " · 战斗AI(无求解器)" : " · COMBAT AI"))
                        : (CombatSolverBridge.Available ? (Labels.Chinese ? " · 求解器+AI" : " · SOLVER+AI") : (Labels.Chinese ? " · 全自动AI" : " · AI AUTO")))
                    : _autoPlay.CombatOnly
                    ? (Labels.Chinese ? " · 仅战斗自动" : " · COMBAT AUTO")
                    : _autoPlay.MpHost
                        ? (Labels.Chinese ? " · 联机建房托管" : " · MP HOST BOT")
                        : _autoPlay.MpSparring
                            ? (Labels.Chinese ? " · 联机陪练(接邀请)" : " · MP SPARRING")
                            : (Labels.Chinese ? " · 自动运行" : " · AUTO");
        string proto = _client.Connected ? CurrentProtocolTag() : "";
        string portNote = _server != null && _cfg.AutoManageServer && _server.EffectivePort != _cfg.ServerPort
            ? $" · :{_server.EffectivePort}"
            : "";
        if (!string.IsNullOrEmpty(modelLabel))
        {
            string formatted = Labels.FormatModelVersion(modelLabel, modelVer, proto);
            string fullTooltip = Labels.FormatModelVersion(string.IsNullOrEmpty(_liveModelFile) ? modelLabel : _liveModelFile, modelVer, proto);
            _hud.SetModel(modePrefix + formatted + autoBadge + portNote, fullTooltip);
        }
        else if (_autoPlay.Enabled)
        {
            string txt = _autoPlayMismatchPaused
                ? (Labels.Chinese ? "自动暂停(不匹配)" : "AUTO PAUSED")
                : _autoPlay.SolverSessionMode
                    ? (_autoPlay.CombatOnly
                        ? (CombatSolverBridge.Available ? (Labels.Chinese ? "战斗求解器" : "COMBAT SOLVER") : (Labels.Chinese ? "战斗AI(无求解器)" : "COMBAT AI"))
                        : (CombatSolverBridge.Available ? (Labels.Chinese ? "求解器+AI" : "SOLVER+AI") : (Labels.Chinese ? "全自动AI" : "AI AUTO")))
                    : _autoPlay.CombatOnly
                    ? (Labels.Chinese ? "仅战斗自动" : "COMBAT AUTO")
                    : _autoPlay.MpHost
                        ? (Labels.Chinese ? "联机建房托管" : "MP HOST BOT")
                        : _autoPlay.MpSparring
                            ? (Labels.Chinese ? "联机陪练(接邀请)" : "MP SPARRING")
                            : (Labels.Chinese ? "自动运行" : "AUTO");
            _hud.SetModel(txt + portNote, txt + portNote);
        }
        else
        {
            _hud.SetModel("", "");
        }
    }

    private void RenderSolverOwnedHud()
    {
        bool zh = Labels.Chinese;
        CombatSolverBridge.SolverView view = CombatSolverBridge.CaptureView();
        _marks.Clear();
        _ranked.Clear();
        _lastMarked = -2;

        _hud.SetModel(
            _autoPlay.CombatOnly
                ? (zh ? "仅战斗自动 · 求解器战斗中" : "Combat Auto · Solver in combat")
                : (zh ? "全自动 · 求解器战斗中" : "Full Auto · Solver in combat"),
            _autoPlay.CombatOnly
                ? (zh ? "仅战斗自动：当前战斗由 Combat Solver 接管；出战斗后由你操作。" : "Combat-only Auto: Combat Solver drives combat; non-combat stays with you.")
                : (zh ? "全自动：当前战斗由 Combat Solver 接管；出战斗后 AI 自动选牌与局外决策。" : "Full Auto: Combat Solver drives combat; AI handles picks & macro outside combat."));
        _hud.SetWarning(null);
        _hud.SetStatus(CombatSolverBridge.DescribeStatus(view));
        string detail = string.IsNullOrWhiteSpace(view.OverlayDetail) ? _contextLine : view.OverlayDetail.Trim();
        _hud.SetContext(detail + "\n" + CombatSolverBridge.DescribeConfigLine(view));
        _hud.SetMetrics(null, null, null, null, null);

        List<HudRow> rows = new List<HudRow>();
        int maxRows = Math.Max(1, Math.Min(_cfg.TopN, 10));
        for (int i = 0; i < view.PlannedActions.Count && i < maxRows; i++)
        {
            rows.Add(new HudRow { Text = view.PlannedActions[i], Plain = true, Best = i == 0 });
        }
        string footer = zh
            ? "求解器计划动作（瓦皮血量已计入经济目标）"
            : "Solver planned actions (Wuppy HP included in objective)";
        _hud.SetRows(rows, Array.Empty<HudRow>(), "", footer);
    }

    private void Render()
    {
        UpdateHeaderModel();
        UpdateMismatchWarning();
        RenderLearning();
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            return;
        }
        if (_autoPlay.SlSolverOwnsCombat)
        {
            RenderSolverOwnedHud();
            return;
        }
        string kind = Labels.Kind(_shownKind);
        JsonObject? reply = _shownSerial == _serial ? _reply : null;
        string? uxEv = reply?["ux_guard_event"]?.GetValue<string>();
        string? uxReason = reply?["ux_guard_reason"]?.GetValue<string>();
        string uxNote = uxEv switch
        {
            "poison_lethal" => Labels.Chinese ? " · [UXGuard 毒杀收尾]" : " · [UXGuard poison lethal]",
            "reward_reopen" => Labels.Chinese ? " · [UXGuard 防重开]" : " · [UXGuard no-reopen]",
            "pointless_potion_discard" => Labels.Chinese ? " · [UXGuard 防弃药]" : " · [UXGuard keep potion]",
            "trial_double_down" => Labels.Chinese ? " · [UXGuard 拦截审判弃局]" : " · [UXGuard blocked Trial abandon]",
            "dollys_mirror_curse" => Labels.Chinese ? " · [UXGuard 禁复制诅咒]" : " · [UXGuard no Curse copy]",
            "fiddle_gambling_chip" => Labels.Chinese ? " · [UXGuard 提琴禁弃牌]" : " · [UXGuard Fiddle keep hand]",
            "reward_relic_order" or "relic_before_card" =>
                (string.Equals(uxReason, "BOWLER_HAT", StringComparison.OrdinalIgnoreCase)
                 || string.Equals(uxReason, "DRAGON_FRUIT", StringComparison.OrdinalIgnoreCase))
                    ? (Labels.Chinese ? " · [UXGuard 先领遗物再领金币]" : " · [UXGuard claim relic before gold]")
                    : (Labels.Chinese ? " · [UXGuard 先领遗物再选牌]" : " · [UXGuard claim relic before card]"),
            _ => "",
        };
        _hud.SetContext((_shownState == ScanState.Auto
            ? kind + (Labels.Chinese ? " · 自动推进（训练时不询问模型）" : " · auto-advanced (not asked in training)")
            : kind + _contextLine) + uxNote);
        if (reply == null)
        {
            List<HudRow> pending = new List<HudRow>();
            for (int i = 0; i < Math.Min(_shownLabels.Count, _cfg.TopN); i++)
            {
                pending.Add(new HudRow { Text = _shownLabels[i], Prob = 0, DeltaLogit = 0, Pending = true });
            }
            string waitFooter = _modelSwitching
                ? (Labels.Chinese ? "切换模型中…" : "switching model…")
                : (Labels.Chinese ? "推理中…" : "thinking…");
            _hud.SetRows(pending, Array.Empty<HudRow>(), "", waitFooter);
            if (_shownState == ScanState.Auto && !_settings.Visible && _shownAutoIndex >= 0 && _shownAutoIndex < _shownActions.Count)
            {
                MarkOnGameUi(Array.Empty<(HudRow, int, int, int)>());
            }
            return;
        }
        bool inCombat = reply["hp_pred"] != null && reply["hp_pred"]!.GetValueKind() != System.Text.Json.JsonValueKind.Null;
        double? pwin = Num(reply["pwin"]);
        if (pwin.HasValue)
        {
            _runPwin = pwin;
            _topBarWinRate.SetWinRate(_runPwin);
        }
        _hud.SetMetrics(pwin, Num(reply["value"]), inCombat ? Num(reply["hp_pred"]) : null, Num(reply["floors_pred"]),
            Num(reply["infer_ms"]) + _encodeMs);
        JsonArray acts = (JsonArray)reply["actions"]!;
        // Collapse identical actions (e.g. duplicate cards in hand) while STRICTLY preserving the server's
        // single-action policy order (firstOrder) so HUD Top-1, gold highlight, F9 AssistTop, and F10 AutoPlay
        // ALWAYS agree on the exact same action.
        List<(HudRow row, int count, int first, int firstOrder)> merged = new List<(HudRow, int, int, int)>();
        for (int i = 0; i < acts.Count; i++)
        {
            JsonObject a = (JsonObject)acts[i]!;
            int row = (int)a["row"]!;
            string text = row < _shownLabels.Count ? _shownLabels[row] : "#" + row;
            double prob = (double)a["prob"]!, delta = (double)a["delta_logit"]!;
            bool banned = a["banned"]?.GetValue<bool>() == true;
            bool allyOnly = a["ally_only"]?.GetValue<bool>() == true;
            if (allyOnly)
            {
                text += Labels.Chinese ? " [队友·未估]" : " [ally·unranked]";
            }
            int k = merged.FindIndex(m => m.row.Text == text && m.row.Banned == banned && m.row.AllyOnly == allyOnly && Math.Abs(m.row.DeltaLogit - delta) < 1e-5);
            if (k >= 0)
            {
                HudRow r0 = merged[k].row;
                r0.Prob += prob;
                merged[k] = (r0, merged[k].count + 1, merged[k].first, merged[k].firstOrder);
                continue;
            }
            merged.Add((new HudRow { Text = text, Prob = prob, DeltaLogit = delta, Banned = banned, AllyOnly = allyOnly }, 1, row, i));
        }
        merged.Sort((x, y) =>
            x.row.Banned != y.row.Banned ? x.row.Banned.CompareTo(y.row.Banned) :
            x.firstOrder.CompareTo(y.firstOrder));
        List<HudRow> rows = new List<HudRow>();
        List<HudRow> extra = new List<HudRow>();
        bool useTopP = _cfg.TopP < 0.999f;
        double cumProb = 0.0;
        for (int i = 0; i < merged.Count; i++)
        {
            HudRow h = merged[i].row;
            if (merged[i].count > 1)
            {
                h.Text += Labels.Chinese ? $"（同牌{merged[i].count}张）" : $" ({merged[i].count} copies)";
            }
            h.Best = i == 0 && _shownState == ScanState.Ask;
            int first = merged[i].first;
            bool withinTopP = !useTopP || i == 0 || (!h.Banned && cumProb < _cfg.TopP);
            if (rows.Count < _cfg.TopN && withinTopP)
            {
                rows.Add(h);
                if (!h.Banned)
                {
                    cumProb += h.Prob;
                }
            }
            else if (_cfg.ShowCombatExtraRows && _shownKind == DecisionKind.Combat && first < _shownActions.Count
                     && _shownActions[first].Verb is Verb.EndTurn or Verb.UsePotion)
            {
                extra.Add(h);
            }
        }
        string modelFooter = string.IsNullOrEmpty(_liveModelFile)
            ? ""
            : " · " + Labels.FormatModelVersion(_liveModelFile, _liveModelVersion, CurrentProtocolTag());
        string footer = (Labels.Chinese
            ? $"熵 {Num(reply["entropy"]):0.00} (归一 {Num(reply["entropy_norm"]):0.00}) · 合法动作 {acts.Count} · 步 {_step} · 编码 {_encodeMs:0.0} ms"
            : $"entropy {Num(reply["entropy"]):0.00} (norm {Num(reply["entropy_norm"]):0.00}) · {acts.Count} legal · step {_step} · encode {_encodeMs:0.0} ms")
            + modelFooter;
        bool blindHide = _cfg.LearningModeEnabled && _cfg.LearningBlindMode && !_autoPlay.Enabled && _shownState == ScanState.Ask;
        if (blindHide)
        {
            List<HudRow> blindRows = new List<HudRow>
            {
                new HudRow
                {
                    Text = Labels.Chinese ? "◎ 盲练模式：自主决策，出手后揭晓评级与Δ胜率" : "◎ Blind Quiz: act first; grade & ΔP(Win) reveal after",
                    Prob = 0,
                    DeltaLogit = 0,
                    Pending = true,
                },
            };
            _hud.SetRows(blindRows, Array.Empty<HudRow>(), "", footer);
            _marks.Clear();
            _ranked.Clear();
            _lastMarked = -1;
            return;
        }
        _hud.SetRows(rows, extra, "", footer);
        MarkOnGameUi(merged);
    }

    private void RenderLearning()
    {
        if (!_cfg.LearningModeEnabled)
        {
            return;
        }
        if (_shownState is ScanState.NoRun or ScanState.Multiplayer)
        {
            if (_learningRenderedSerial != -2)
            {
                _learningRenderedSerial = -2;
                _learning.SetWaiting();
            }
            return;
        }
        if (_learningRenderedSerial == _serial)
        {
            return;
        }
        JsonObject? reply = _shownSerial == _serial ? _reply : null;
        if (reply == null)
        {
            _learning.SetWaiting();
            return;
        }
        if (_shownDecision == null)
        {
            return;
        }
        JsonObject? ex = _explainSerial == _serial ? _explainReply : null;
        bool deepPending = _explainPending && _explainTargetDecisionSerial == _serial;
        LearningExplanation explanation = LearningCoach.Create(_shownDecision, _shownLabels, reply, ex);
        _learningPrompt = explanation.Prompt;
        if (_learningKimiPromptSerial != _serial)
        {
            _learningKimiPromptSerial = _serial;
            if (!_kimiForDivergence)
            {
                _learningRequest++;
                try { _kimiCts?.Cancel(); _kimiCts?.Dispose(); } catch { }
                _kimiCts = null;
                _learning.SetDecisionChangedResetKimi();
            }
        }
        _learning.SetExplanation(explanation, deepPending);
        _learningRenderedSerial = _serial;
    }

    private void ExportRunReview()
    {
        bool zh = Labels.Chinese;
        RunReviewStats stats = new RunReviewStats(
            _runReviewedSteps,
            _runTopMatches,
            _runBookLines,
            _runKeyDivergences.Count,
            _runBlunders,
            _runDetDeltaPwin);
        string runChar = CurrentRunCharacterId();
        string runTag = string.IsNullOrEmpty(runChar)
            ? $"{_session}-ep{_lastEpisode}"
            : $"{runChar}-{_session}-ep{_lastEpisode}";
        string md = LearningCoach.BuildRunReviewMarkdown(stats, _runKeyDivergences, runTag, zh);
        try
        {
            string outPath = Path.Combine(Log.Dir, $"review-{runTag}.md");
            File.WriteAllText(outPath, md);
            try { DisplayServer.ClipboardSet(md); } catch { }
            Log.Info("exported run review -> " + outPath);
            _learning.SetExportFeedback(zh ? "✓ 已导出+复制" : "✓ Saved+Copied");
        }
        catch (Exception e)
        {
            Log.Warn("export run review failed: " + e.Message);
            try
            {
                DisplayServer.ClipboardSet(md);
                _learning.SetExportFeedback(zh ? "✓ 已复制" : "✓ Copied");
            }
            catch
            {
                _learning.SetExportFeedback(zh ? "导出失败" : "Export failed");
            }
        }
    }

    private async Task ExplainWithKimi(bool? deepOverride, bool reviewDivergence, StepReviewEntry? explicitReview = null)
    {
        string prompt;
        if (reviewDivergence)
        {
            StepReviewEntry? target = explicitReview
                ?? ((_latestStepReview != null && !_latestStepReview.Agreed)
                    ? _latestStepReview
                    : (_runKeyDivergences.Count > 0 ? _runKeyDivergences[^1] : _latestStepReview));
            if (target == null)
            {
                _learning.SetKimiError(Labels.Chinese ? "尚无上一步复盘记录：请先执行一步决策后再复盘。" : "No previous move recorded yet.");
                return;
            }
            prompt = LearningCoach.BuildDivergencePrompt(target);
        }
        else
        {
            if (!_cfg.LearningModeEnabled || string.IsNullOrEmpty(_learningPrompt))
            {
                _learning.SetKimiError(Labels.Chinese ? "请等待当前推荐生成后再请求讲解。" : "Wait for the current recommendation first.");
                return;
            }
            prompt = _learningPrompt;
        }

        if (!KimiClient.HasApiKey(_cfg))
        {
            _learning.SetKimiError(Labels.Chinese ? "未配置 Kimi Token：请按 F11 在学习模式设置中填写（或配置 KIMI_API_KEY / ~/.kimi/config.toml）。" : "No Kimi token: open F11 Learning Mode settings or configure KIMI_API_KEY.");
            return;
        }

        try { _kimiCts?.Cancel(); _kimiCts?.Dispose(); } catch { }
        CancellationTokenSource cts = new CancellationTokenSource();
        _kimiCts = cts;
        _kimiForDivergence = reviewDivergence;
        int request = ++_learningRequest;
        bool deepEffective = deepOverride ?? string.Equals(_cfg.KimiThinkingMode, "deep", StringComparison.OrdinalIgnoreCase);
        _learning.SetKimiBusy(deepEffective);
        try
        {
            string text = await _kimi.ExplainAsync(
                _cfg,
                prompt,
                cts.Token,
                deepOverride: deepOverride,
                onThinkingChars: chars =>
                {
                    Callable.From(() =>
                    {
                        if (request == _learningRequest && !cts.IsCancellationRequested)
                        {
                            _learning.SetKimiStreamProgress(
                                Labels.Chinese ? $"🧠 Kimi 深度推演中（已思考 {chars} 字）…" : $"🧠 Kimi thinking ({chars} chars)…",
                                "");
                        }
                    }).CallDeferred();
                },
                onStreamContent: partial =>
                {
                    Callable.From(() =>
                    {
                        if (request == _learningRequest && !cts.IsCancellationRequested)
                        {
                            _learning.SetKimiStreamProgress(
                                Labels.Chinese ? "⚡ Kimi 正在输出讲解…" : "⚡ Streaming coaching…",
                                partial);
                        }
                    }).CallDeferred();
                }).ConfigureAwait(false);
            Callable.From(() =>
            {
                if (request == _learningRequest && !cts.IsCancellationRequested)
                {
                    _kimiForDivergence = false;
                    _learning.SetKimiResult(text);
                }
            }).CallDeferred();
        }
        catch (OperationCanceledException)
        {
            // Superseded by a newer decision or coaching request.
        }
        catch (Exception e)
        {
            Log.Warn("Kimi explanation failed: " + e.Message);
            string errMsg = (Labels.Chinese ? "Kimi 请求失败：" : "Kimi request failed: ") + e.Message;
            Callable.From(() =>
            {
                if (request == _learningRequest)
                {
                    _kimiForDivergence = false;
                    _learning.SetKimiError(errMsg);
                }
            }).CallDeferred();
        }
    }

    private long _lastMarked = -1;
    private readonly List<(int row, double prob)> _ranked = new List<(int, double)>();
    private double _nextResolve;
    private double _lastSolverHudRefreshMs;

    private void RefreshMarks(double now)
    {
        if (now < _nextResolve || _lastMarked < 0 || _lastMarked != _serial || _ranked.Count == 0)
        {
            return;
        }
        _nextResolve = now + 400;
        _marks.Set(_shownKind, _shownActions, _shownSelKind, _shownPicked, _shownSelection, _ranked, _shownState == ScanState.Auto);
    }

    private void MarkOnGameUi(IReadOnlyList<(HudRow row, int count, int first, int firstOrder)> merged)
    {
        if (_settings.Visible || _lastMarked == _serial)
        {
            return;
        }
        _lastMarked = _serial;
        List<(int row, double prob)> ranked = _ranked;
        ranked.Clear();
        if (_shownState == ScanState.Auto)
        {
            if (_shownAutoIndex >= 0 && _shownAutoIndex < _shownActions.Count)
            {
                ranked.Add((_shownAutoIndex, 1.0));
            }
        }
        else
        {
            int maxMarks = _cfg.HighlightTopK;
            for (int i = 0; i < merged.Count && ranked.Count < maxMarks; i++)
            {
                if (!merged[i].row.Banned && !merged[i].row.AllyOnly)
                {
                    ranked.Add((merged[i].first, merged[i].row.Prob));
                }
            }
            if (ranked.Count == 0)
            {
                for (int i = 0; i < merged.Count && ranked.Count < maxMarks; i++)
                {
                    if (!merged[i].row.Banned)
                    {
                        ranked.Add((merged[i].first, merged[i].row.Prob));
                    }
                }
            }
        }
        _marks.Set(_shownKind, _shownActions, _shownSelKind, _shownPicked, _shownSelection, ranked, _shownState == ScanState.Auto);
    }

    private static double? Num(JsonNode? n) => n == null || n.GetValueKind() == System.Text.Json.JsonValueKind.Null ? null : (double)n;

    private static string ContextLine(Decision d, ScanResult r)
    {
        bool zh = Labels.Chinese;
        RunState? run = d.Episode?.Run;
        string mpBadge = run != null && run.Players.Count > 1
            ? (zh ? $" · 联机{run.Players.Count}P(单人权重)" : $" · {run.Players.Count}P co-op (solo weights)")
            : "";
        string floor = run == null ? "" : (zh ? $" · 第{run.CurrentActIndex + 1}幕 {run.TotalFloor}层" : $" · act {run.CurrentActIndex + 1} floor {run.TotalFloor}");
        if (d.Context is CombatContext cc && cc.State != null)
        {
            var pcs = LocalPlayer.ForDecision(d, out _)?.PlayerCombatState;
            return mpBadge + floor + (zh ? $" · 回合 {cc.State.RoundNumber}" : $" · turn {cc.State.RoundNumber}") + (pcs != null ? (zh ? $" · 能量 {pcs.Energy}" : $" · energy {pcs.Energy}") : "");
        }
        if (d.Context is CardSelectContext sc)
        {
            return mpBadge + floor + (zh ? $" · 已选 {sc.Picked.Count}/{sc.MaxSelect}" : $" · picked {sc.Picked.Count}/{sc.MaxSelect}");
        }
        return mpBadge + floor;
    }

    private static string BusyText(string note) => note switch
    {
        "EnemySide" => "敌方回合",
        "ExecutorRunning" or "QueueNotEmpty" or "busy" => "动作执行中",
        "EndingPlayerTurn" => "回合结束中",
        "ReadyToEndTurn" => "等待队友结束回合",
        "Dead" => "已阵亡 · 等待队友",
        "NotInExtraTurn" => "等待队友额外回合",
        "waiting map votes" => "等待队友投票路线",
        "waiting event votes" => "等待队友投票事件",
        "waiting treasure votes" => "等待队友选宝箱遗物",
        "waiting next act" => "等待队友进入下一幕",
        "connecting" => "联机同步中",
        "room change" => "切换房间",
        "popup" => "弹窗",
        "paused" => "已暂停",
        "overlay" => "界面打开中",
        "event loading" => "事件加载中",
        "shop loading" => "商店加载中",
        "rest" => "火堆动画中",
        "card select" => "选牌准备中",
        "card reward" => "卡牌奖励准备中",
        "crystal sphere" => "水晶球动画中",
        "selection screen opening" => "选择界面打开中",
        "reviving" => "复活中",
        "game over" => "对局结束",
        _ => note,
    };
}
