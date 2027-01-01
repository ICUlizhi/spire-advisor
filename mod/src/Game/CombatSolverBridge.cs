using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Game;

public static class CombatSolverBridge
{
    private static bool _resolved;
    private static MethodInfo? _setFullAuto;
    private static MethodInfo? _captureTelemetry;
    private static Type? _delegationOptionsType;
    private static MethodInfo? _beginDelegation;
    private static MethodInfo? _endDelegation;
    private static MethodInfo? _captureBridgeSnapshot;
    private static MethodInfo? _getCurrentResultForBugReport;
    private static bool _resBridgeLogged;
    private static string? _resolveError;
    private static MethodInfo? _getSolverSettingsCurrent;
    private static MethodInfo? _applyInMemoryOverride;
    private static MethodInfo? _cloneSolverSettingsData;
    private static Dictionary<string, int>? _savedPotionOverridesBeforeSession;
    private static bool _hasSavedPotionOverridesState;
    private static string? _appliedPotionOverrideSig;
    private static MethodInfo? _defaultPotionStrategicCost;

    public static bool Available
    {
        get
        {
            EnsureResolved();
            return _setFullAuto != null && _captureTelemetry != null;
        }
    }

    public static bool UnifiedApiAvailable
    {
        get
        {
            EnsureResolved();
            return _beginDelegation != null && _endDelegation != null && _captureBridgeSnapshot != null && _delegationOptionsType != null;
        }
    }

    public sealed class SolverView
    {
        public bool Valid;
        public bool UsesUnifiedApi;
        public bool CombatActive;
        public bool IsPlayerTurn;
        public bool IsSearching;
        public bool IsDeploying;
        public bool FullAutoEnabled;
        public bool AutomaticSearchPaused;
        public string StatusCode = "";
        public string? LastStopReason = "";
        public int? ProjectedBattleHpLost;
        public int TurnNumber;
        public readonly List<string> PlannedActions = new List<string>();
        public bool OverlayVisible;
        public string OverlayBadge = "";
        public string OverlayContext = "";
        public string OverlayDetail = "";
        public bool CanSolveNow;
        public string CanSolveRejection = "";
        public int EffectiveSolveSeconds;
        public int EffectiveDop;
        public string PotionPolicyName = "";
        public string DeploymentFastModeName = "";
        public double? DeploymentDelaySeconds;
        public bool? StopOnWorseRecalculation;
        public bool? StopOnDeathTurn;
        public bool? StopOnCombatEnd;
        public bool DelegationActive;
        public bool ResValid;
        public bool ResOnlyDeathRoutesFound;
        public bool ResIsDefeatProven;
        public bool ResIsPreliminary;
        public bool ResWasReused;
        public int ResStartTurnNumber = -1;
        public int ResReusedFromTurn = -1;
        public int ResProjectedHpLost = -1;
        public int ResProjectedPotionCount = -1;
        public bool ResSnapPlayerDead;
        public bool ResSnapAllEnemiesDead;
        public int ResSnapPlayerHp = -1;
        public int ResSnapTurn = -1;
        public bool? ResSurvives;
    }

    private static void EnsureResolved()
    {
        if (_resolved)
        {
            return;
        }
        _resolved = true;
        try
        {
            Assembly? assembly = AppDomain.CurrentDomain.GetAssemblies()
                .FirstOrDefault(a => string.Equals(a.GetName().Name, "CombatSolver", StringComparison.Ordinal));
            if (assembly == null)
            {
                return;
            }
            Type? controller = assembly.GetType("CombatSolver.SolverController");
            Type? liveApi = assembly.GetType("CombatSolver.Api.LiveAutoPilotApi");
            _setFullAuto = controller?.GetMethod("SetFullAuto", BindingFlags.Public | BindingFlags.Static);
            _captureTelemetry = liveApi?.GetMethod("CaptureTelemetry", BindingFlags.Public | BindingFlags.Static);

            Type? bridgeApi = assembly.GetType("CombatSolver.Api.SolverBridgeApi");
            if (bridgeApi != null)
            {
                _beginDelegation = bridgeApi.GetMethod("BeginDelegation", BindingFlags.Public | BindingFlags.Static);
                _endDelegation = bridgeApi.GetMethod("EndDelegation", BindingFlags.Public | BindingFlags.Static);
                _captureBridgeSnapshot = bridgeApi.GetMethod("CaptureSnapshot", BindingFlags.Public | BindingFlags.Static);
                _delegationOptionsType = assembly.GetType("CombatSolver.Api.SolverDelegationOptions");
            }
            Type? settingsType = assembly.GetType("CombatSolver.SolverSettings");
            _getSolverSettingsCurrent = settingsType?.GetMethod("get_Current", BindingFlags.Public | BindingFlags.Static);
            _applyInMemoryOverride = settingsType?.GetMethod("ApplyInMemoryOverride", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
            Type? settingsDataType = settingsType?.GetMethod("get_Current", BindingFlags.Public | BindingFlags.Static)?.ReturnType;
            _cloneSolverSettingsData = settingsDataType?.GetMethod("<Clone>$", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
            Type? valuationType = assembly.GetType("CombatSolver.PotionValuationRegistry");
            _defaultPotionStrategicCost = valuationType?.GetMethod("DefaultStrategicHpCost", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
            Type? scType = assembly.GetType("CombatSolver.SolverController");
            _getCurrentResultForBugReport = scType?.GetMethod("get_CurrentResultForBugReport", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
        }
        catch (Exception e)
        {
            _resolveError = e.Message;
            Log.Warn("CombatSolver bridge resolve failed: " + e.Message);
        }
    }

    public static bool IsMultiplayerSession
    {
        get
        {
            try
            {
                RunState? run = RunManager.Instance?.DebugOnlyGetState();
                if (run != null && run.Players.Count > 1)
                {
                    return true;
                }
                if (RunManager.Instance?.NetService?.Type.IsMultiplayer() ?? false)
                {
                    return true;
                }
                CombatState? state = CombatManager.Instance?.DebugOnlyGetState();
                return state != null && state.Players.Count != 1;
            }
            catch
            {
                return false;
            }
        }
    }

    public static bool IsSelectionPromptOpen()
    {
        try
        {
            return SelectionCapture.Top() != null;
        }
        catch
        {
            return false;
        }
    }

    public static bool IsReadyToEngage()
    {
        try
        {
            CombatState? state = CombatManager.Instance?.DebugOnlyGetState();
            return state != null
                && CombatManager.Instance?.IsInProgress == true
                && !CombatManager.Instance.PlayerActionsDisabled
                && state.Players.Count == 1
                && state.CurrentSide == CombatSide.Player
                && state.Players[0].PlayerCombatState is { } pcs
                && string.Equals(pcs.Phase.ToString(), "Play", StringComparison.Ordinal);
        }
        catch
        {
            return false;
        }
    }

    public static bool IsFullAutoEnabled
    {
        get
        {
            EnsureResolved();
            if (_captureTelemetry == null)
            {
                return false;
            }
            try
            {
                object? snapshot = _captureTelemetry.Invoke(null, null);
                return snapshot != null && (bool?)snapshot.GetType().GetProperty("FullAutoEnabled")?.GetValue(snapshot) == true;
            }
            catch
            {
                return false;
            }
        }
    }

    public static bool TrySetFullAuto(bool enabled)
    {
        EnsureResolved();
        if (_setFullAuto == null)
        {
            return false;
        }
        try
        {
            object? state = CombatManager.Instance?.DebugOnlyGetState();
            _setFullAuto.Invoke(null, new object?[] { NGame.Instance, state, enabled });
            return true;
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver SetFullAuto failed: " + e.GetBaseException().Message);
            return false;
        }
    }

    private static object? ReadProp(object? obj, string name)
        => obj == null ? null : obj.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance)?.GetValue(obj);

    private static bool ReadBool(object? obj, string name)
        => ReadProp(obj, name) is bool b && b;

    private static int ReadInt(object? obj, string name, int fallback = 0)
        => ReadProp(obj, name) is int v ? v : fallback;

    private static void SetProp(object target, string name, object? value)
        => target.GetType().GetProperty(name, BindingFlags.Public | BindingFlags.Instance)?.SetValue(target, value);

    public static bool BeginDelegation(int normalSeconds, int eliteSeconds, int bossSeconds, int fallbackSeconds, int dopOrZero, int potionCostCapHp = 0, int preElitePotionHoldCostHp = 0, float preElitePotionHoldMinHpRatio = 0.65f)
    {
        EnsureResolved();
        if (!UnifiedApiAvailable || _delegationOptionsType == null || _beginDelegation == null)
        {
            return false;
        }
        try
        {
            object options = Activator.CreateInstance(_delegationOptionsType)!;
            SetProp(options, "NormalMaxCombatSolveSeconds", normalSeconds);
            SetProp(options, "EliteMaxCombatSolveSeconds", eliteSeconds);
            SetProp(options, "BossMaxCombatSolveSeconds", bossSeconds);
            SetProp(options, "MaxCombatSolveSeconds", fallbackSeconds);
            SetProp(options, "MaxDegreeOfParallelism", dopOrZero > 0 ? (int?)dopOrZero : null);
            SetProp(options, "FastDeployment", true);
            SetProp(options, "InterActionDelaySeconds", (double)0.05);
            object? ok = _beginDelegation.Invoke(null, new[] { options });
            bool okBool = ok is bool b && b;
            if (okBool)
            {
                ApplySessionPotionCostCap(potionCostCapHp, preElitePotionHoldCostHp, preElitePotionHoldMinHpRatio);
            }
            return okBool;
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver BeginDelegation failed: " + e.GetBaseException().Message);
            return false;
        }
    }

    private static bool IsForcedNextEliteHoldContext(RunState? rs, float minHpRatio, int curHp, int maxHp)
    {
        try
        {
            if (rs == null || maxHp <= 0) return false;
            if ((double)curHp / maxHp + 1e-9 < minHpRatio) return false;
            if (rs.CurrentRoom == null || rs.CurrentRoom.RoomType != RoomType.Monster) return false;
            ActMap map = rs.Map;
            IReadOnlyList<MapCoord> visited = rs.VisitedMapCoords;
            if (map == null || visited == null || visited.Count == 0) return false;
            MapCoord last = visited[visited.Count - 1];
            List<MapPoint> nextPoints = new List<MapPoint>();
            if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord)
            {
                nextPoints.Add(map.SecondBossMapPoint);
            }
            else if (last.row == map.GetRowCount() - 1)
            {
                nextPoints.Add(map.BossMapPoint);
            }
            else
            {
                MapPoint? point = map.GetPoint(last);
                if (point == null)
                {
                    nextPoints.Add(map.StartingMapPoint);
                }
                else
                {
                    foreach (MapPoint np in MapTravel.GetTravelablePointsFrom(rs, point))
                    {
                        nextPoints.Add(np);
                    }
                }
            }
            if (nextPoints.Count == 0) return false;
            foreach (MapPoint np in nextPoints)
            {
                if (np == null || np.PointType != MapPointType.Elite) return false;
            }
            return true;
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver pre-elite potion hold context check failed (defaulting off): " + e.GetBaseException().Message);
            return false;
        }
    }

    private static void ApplySessionPotionCostCap(int capHp, int holdCostHp, float holdMinHpRatio)
    {
        if (_getSolverSettingsCurrent == null || _applyInMemoryOverride == null || _cloneSolverSettingsData == null || _defaultPotionStrategicCost == null)
        {
            Log.Warn($"CombatSolver potion cost cap override skipped: reflection handle missing (getCur={_getSolverSettingsCurrent != null}, applyMem={_applyInMemoryOverride != null}, clone={_cloneSolverSettingsData != null}, defCost={_defaultPotionStrategicCost != null})");
            return;
        }
        try
        {
            if (capHp <= 0 && holdCostHp <= 0)
            {
                RestoreSessionPotionCostCap();
                return;
            }
            if (!_hasSavedPotionOverridesState)
            {
                object? before = _getSolverSettingsCurrent.Invoke(null, null);
                var beforeDict = ReadProp(before, "PotionHpThresholdOverrides") as Dictionary<string, int>;
                _savedPotionOverridesBeforeSession = beforeDict != null
                    ? new Dictionary<string, int>(beforeDict)
                    : null;
                _hasSavedPotionOverridesState = true;
            }

            RunState? rs = RunManager.Instance?.DebugOnlyGetState();
            int maxHp = rs != null && rs.Players.Count > 0 ? rs.Players[0].Creature.MaxHp : 70;
            if (maxHp <= 0) maxHp = 70;
            int curHp = rs != null && rs.Players.Count > 0 ? rs.Players[0].Creature.CurrentHp : maxHp;
            float hpRatio = maxHp > 0 ? (float)curHp / maxHp : 0f;
            bool preEliteHold = holdCostHp > 0 && IsForcedNextEliteHoldContext(rs, holdMinHpRatio, curHp, maxHp);

            if (capHp <= 0 && !preEliteHold)
            {
                RestoreSessionPotionCostCap();
                return;
            }

            string sig = preEliteHold ? $"hold:{holdCostHp}:{maxHp}" : $"cap:{capHp}:{maxHp}";
            if (_appliedPotionOverrideSig == sig)
            {
                return;
            }

            object? cur = _getSolverSettingsCurrent.Invoke(null, null);
            if (cur == null)
            {
                Log.Warn("CombatSolver potion cost cap override skipped: SolverSettings.Current is null");
                return;
            }
            object clone = _cloneSolverSettingsData.Invoke(cur, null) ?? cur;
            var dict = _savedPotionOverridesBeforeSession != null
                ? new Dictionary<string, int>(_savedPotionOverridesBeforeSession)
                : new Dictionary<string, int>();

            int loweredCount = 0;
            int raisedCount = 0;
            foreach (AbstractModel m in ModelDb.All)
            {
                if (m is PotionModel pm && pm.Id != null && !string.IsNullOrEmpty(pm.Id.Entry))
                {
                    object? raw = _defaultPotionStrategicCost.Invoke(null, new object?[] { pm, false, maxHp });
                    int nativeCost = raw is int ic ? ic : 0;
                    if (preEliteHold)
                    {
                        if (nativeCost > 0 && nativeCost < holdCostHp)
                        {
                            dict[pm.Id.Entry] = holdCostHp;
                            raisedCount++;
                        }
                    }
                    else if (capHp > 0 && nativeCost > capHp)
                    {
                        dict[pm.Id.Entry] = capHp;
                        loweredCount++;
                    }
                }
            }

            SetProp(clone, "PotionHpThresholdOverrides", dict);
            _applyInMemoryOverride.Invoke(null, new object?[] { clone });
            _appliedPotionOverrideSig = sig;

            object? after = _getSolverSettingsCurrent.Invoke(null, null);
            var afterDict = ReadProp(after, "PotionHpThresholdOverrides") as Dictionary<string, int>;
            int verified = 0;
            if (afterDict != null)
            {
                foreach (var kv in dict)
                {
                    if (afterDict.TryGetValue(kv.Key, out int v) && v == kv.Value) verified++;
                }
            }
            string NativeStr(string entry)
            {
                foreach (AbstractModel m in ModelDb.All)
                {
                    if (m is PotionModel pm && pm.Id != null && string.Equals(pm.Id.Entry, entry, StringComparison.Ordinal))
                    {
                        object? raw = _defaultPotionStrategicCost.Invoke(null, new object?[] { pm, false, maxHp });
                        return raw is int ic ? ic.ToString() : "?";
                    }
                }
                return "?";
            }
            string swiftAfter = afterDict != null && afterDict.TryGetValue("SWIFT_POTION", out int sv) ? sv.ToString() : "native";
            if (preEliteHold)
            {
                string dropletAfter = afterDict != null && afterDict.TryGetValue("DROPLET_OF_PRECOGNITION", out int dv) ? dv.ToString() : "native";
                Log.Info($"autoplay CombatSolver pre-elite potion hold override applied: next=all-Elite hp={curHp}/{maxHp} ({hpRatio:0.00}) holdFloorHp={holdCostHp} raised={raisedCount} potions (never below native, SWIFT {NativeStr("SWIFT_POTION")}->{swiftAfter}, DROPLET {NativeStr("DROPLET_OF_PRECOGNITION")}->{dropletAfter}, verified={verified}/{dict.Count}, in-memory only)");
            }
            else
            {
                string poisonAfter = afterDict != null && afterDict.TryGetValue("POISON_POTION", out int pv) ? pv.ToString() : "native";
                Log.Info($"autoplay CombatSolver potion cost cap session override applied: capHp={capHp} lowered={loweredCount} potions (SWIFT {NativeStr("SWIFT_POTION")}->{swiftAfter}, POISON {NativeStr("POISON_POTION")}->{poisonAfter}, never raised any, verified={verified}/{dict.Count}, in-memory only)");
            }
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver potion cost cap session override failed (non-fatal, using native potion policy): " + e.GetBaseException().Message);
        }
    }

    private static void RestoreSessionPotionCostCap()
    {
        if (!_hasSavedPotionOverridesState)
        {
            return;
        }
        _hasSavedPotionOverridesState = false;
        _appliedPotionOverrideSig = null;
        try
        {
            if (_getSolverSettingsCurrent == null || _applyInMemoryOverride == null || _cloneSolverSettingsData == null)
            {
                return;
            }
            object? cur = _getSolverSettingsCurrent.Invoke(null, null);
            if (cur == null)
            {
                return;
            }
            object clone = _cloneSolverSettingsData.Invoke(cur, null) ?? cur;
            var savedCopy = _savedPotionOverridesBeforeSession != null
                ? new Dictionary<string, int>(_savedPotionOverridesBeforeSession)
                : null;
            SetProp(clone, "PotionHpThresholdOverrides", savedCopy);
            _applyInMemoryOverride.Invoke(null, new object?[] { clone });
            _savedPotionOverridesBeforeSession = null;
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver potion cost cap session restore failed (in-memory only, disk settings unaffected): " + e.GetBaseException().Message);
        }
    }

    public static void EndDelegation()
    {
        EnsureResolved();
        try
        {
            if (_endDelegation != null)
            {
                _endDelegation.Invoke(null, null);
            }
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver EndDelegation failed: " + e.GetBaseException().Message);
        }
        finally
        {
            RestoreSessionPotionCostCap();
        }
    }

    public static SolverView CaptureView()
    {
        EnsureResolved();
        SolverView view = new SolverView();
        try
        {
            if (UnifiedApiAvailable && _captureBridgeSnapshot != null)
            {
                object? s = _captureBridgeSnapshot.Invoke(null, null);
                if (s != null)
                {
                    view.Valid = true;
                    view.UsesUnifiedApi = true;
                    view.CombatActive = ReadBool(s, "CombatActive");
                    view.IsPlayerTurn = ReadBool(s, "IsPlayerTurn");
                    view.IsSearching = ReadBool(s, "IsSearching");
                    view.IsDeploying = ReadBool(s, "IsDeploying");
                    view.FullAutoEnabled = ReadBool(s, "FullAutoEnabled");
                    view.AutomaticSearchPaused = ReadBool(s, "AutomaticSearchPaused");
                    view.StatusCode = ReadProp(s, "StatusCode") as string ?? "";
                    view.LastStopReason = ReadProp(s, "LastStopReason") as string;
                    view.ProjectedBattleHpLost = ReadProp(s, "ProjectedBattleHpLost") as int?;
                    view.TurnNumber = ReadInt(s, "TurnNumber");
                    if (ReadProp(s, "PlannedActionSummaries") is IEnumerable plan)
                    {
                        foreach (object? item in plan)
                        {
                            if (item is string text && !string.IsNullOrWhiteSpace(text))
                            {
                                view.PlannedActions.Add(text);
                            }
                        }
                    }
                    view.OverlayVisible = ReadBool(s, "OverlayVisible");
                    view.OverlayBadge = ReadProp(s, "OverlayBadgeText") as string ?? "";
                    view.OverlayContext = ReadProp(s, "OverlayContextText") as string ?? "";
                    view.OverlayDetail = ReadProp(s, "OverlayDetailText") as string ?? "";
                    view.CanSolveNow = ReadBool(s, "CanSolveNow");
                    view.CanSolveRejection = ReadProp(s, "CanSolveRejection") as string ?? "";
                    view.EffectiveSolveSeconds = ReadInt(s, "EffectiveSolveSeconds");
                    view.EffectiveDop = ReadInt(s, "EffectiveDop");
                    view.PotionPolicyName = ReadProp(s, "PotionPolicyName") as string ?? "";
                    view.DeploymentFastModeName = ReadProp(s, "DeploymentFastModeName") as string ?? "";
                    view.DeploymentDelaySeconds = ReadProp(s, "DeploymentDelaySeconds") is double dd ? dd : (double?)null;
                    view.StopOnWorseRecalculation = ReadProp(s, "StopOnWorseRecalculation") as bool?;
                    view.StopOnDeathTurn = ReadProp(s, "StopOnDeathTurn") as bool?;
                    view.StopOnCombatEnd = ReadProp(s, "StopOnCombatEnd") as bool?;
                    view.DelegationActive = ReadBool(s, "DelegationActive");
                    PopulateSolverResultInfo(view);
                    return view;
                }
            }

            if (_captureTelemetry != null)
            {
                object? t = _captureTelemetry.Invoke(null, null);
                if (t != null)
                {
                    view.Valid = true;
                    view.CombatActive = ReadBool(t, "CombatActive");
                    view.IsPlayerTurn = ReadBool(t, "IsPlayerTurn");
                    view.IsSearching = ReadBool(t, "IsSearching");
                    view.IsDeploying = ReadBool(t, "IsDeploying");
                    view.FullAutoEnabled = ReadBool(t, "FullAutoEnabled");
                    view.StatusCode = ReadProp(t, "StatusCode") as string ?? "";
                    view.AutomaticSearchPaused = view.StatusCode == "paused";
                    view.LastStopReason = ReadProp(t, "LastStopReason") as string;
                    view.ProjectedBattleHpLost = ReadProp(t, "ProjectedBattleHpLost") as int?;
                    view.TurnNumber = ReadInt(t, "TurnNumber");
                    if (ReadProp(t, "PlannedActionSummaries") is IEnumerable plan)
                    {
                        foreach (object? item in plan)
                        {
                            if (item is string text && !string.IsNullOrWhiteSpace(text))
                            {
                                view.PlannedActions.Add(text);
                            }
                        }
                    }
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("CombatSolver CaptureView failed: " + e.GetBaseException().Message);
        }
        PopulateSolverResultInfo(view);
        return view;
    }

    private static void PopulateSolverResultInfo(SolverView view)
    {
        if (_getCurrentResultForBugReport == null || CombatManager.Instance?.IsInProgress != true)
        {
            return;
        }
        try
        {
            object? res = _getCurrentResultForBugReport.Invoke(null, null);
            if (res == null)
            {
                return;
            }
            view.ResValid = true;
            view.ResOnlyDeathRoutesFound = ReadBool(res, "OnlyDeathRoutesFound");
            view.ResIsDefeatProven = ReadBool(res, "IsDefeatProven");
            view.ResIsPreliminary = ReadBool(res, "IsPreliminary");
            view.ResWasReused = ReadBool(res, "WasReused");
            view.ResStartTurnNumber = ReadInt(res, "StartTurnNumber", -1);
            view.ResReusedFromTurn = ReadProp(res, "ReusedFromTurn") is int rf ? rf : -1;
            view.ResProjectedHpLost = ReadInt(res, "ProjectedBattleHpLost", -1);
            view.ResProjectedPotionCount = ReadInt(res, "ProjectedBattlePotionCount", -1);
            object? snap = ReadProp(res, "Snapshot");
            view.ResSnapPlayerDead = ReadBool(snap, "PlayerDead");
            view.ResSnapAllEnemiesDead = ReadBool(snap, "AllEnemiesDead");
            view.ResSnapPlayerHp = ReadInt(snap, "PlayerHp", -1);
            view.ResSnapTurn = ReadInt(snap, "Turn", -1);
            view.ResSurvives = ReadProp(ReadProp(res, "ComparisonQuality"), "Survives") as bool?;
            if (!_resBridgeLogged)
            {
                _resBridgeLogged = true;
                Log.Info($"CombatSolver SolverResult bridge bound (read-only): startTurn={view.ResStartTurnNumber} snapTurn={view.ResSnapTurn} onlyDeath={view.ResOnlyDeathRoutesFound} snapPlayerDead={view.ResSnapPlayerDead} allEnemiesDead={view.ResSnapAllEnemiesDead} projLoss={view.ResProjectedHpLost} survives={view.ResSurvives}");
            }
        }
        catch (Exception e)
        {
            if (!_resBridgeLogged)
            {
                _resBridgeLogged = true;
                Log.Warn("CombatSolver SolverResult read failed: " + e.GetBaseException().Message);
            }
        }
    }

    private static string StopReasonLabel(string? reason, bool zh)
    {
        return reason switch
        {
            "worse_recalculation" => zh ? "重算战损增加" : "worse recalculation",
            "death_turn" => zh ? "到达预测死回合" : "death turn",
            "consecutive_drift_replans" => zh ? "连续漂移重算" : "drift replans",
            "combat_end_turn" => zh ? "本回合结束战斗" : "combat end",
            _ => "",
        };
    }

    public static string DescribeStatus(SolverView view)
    {
        bool zh = Labels.Chinese;
        if (!view.Valid)
        {
            return _resolveError != null
                ? (zh ? "战斗求解器 · 连接异常: " : "Combat Solver · bridge error: ") + _resolveError
                : (zh ? "战斗求解器 · 等待状态" : "Combat Solver · waiting");
        }
        if (!view.CombatActive)
        {
            return zh ? "战斗求解器 · 待命" : "Combat Solver · idle";
        }

        string badge = view.OverlayBadge.Trim();
        string turnText = view.OverlayContext.Trim();
        if (string.IsNullOrEmpty(turnText) || turnText.Length > 24)
        {
            turnText = zh ? $"第 {view.TurnNumber} 回合" : $"turn {view.TurnNumber}";
        }

        string headline;
        if (view.IsSearching)
        {
            headline = string.IsNullOrEmpty(badge) || badge == "求解器消息"
                ? (zh ? "后台计算中" : "Searching")
                : badge;
        }
        else if (view.IsDeploying)
        {
            headline = string.IsNullOrEmpty(badge) ? (zh ? "正在执行路线" : "Deploying route") : badge;
        }
        else if (view.FullAutoEnabled && !view.AutomaticSearchPaused && view.StatusCode != "paused")
        {
            headline = string.IsNullOrEmpty(badge) || badge == "求解器消息"
                ? (zh ? "自动执行中" : "FullAuto running")
                : badge;
        }
        else
        {
            headline = string.IsNullOrEmpty(badge)
                ? (zh ? "已暂停执行" : "Paused")
                : badge;
        }

        string status = (zh ? "求解器 · " : "Solver · ") + headline + " · " + turnText;
        if (view.ProjectedBattleHpLost is int loss && !view.IsSearching)
        {
            status += zh ? $" · 预计战损 {loss} HP" : $" · est. loss {loss} HP";
        }
        if (!view.FullAutoEnabled && !view.IsSearching && !view.IsDeploying)
        {
            string stopLabel = StopReasonLabel(view.LastStopReason, zh);
            if (!string.IsNullOrEmpty(stopLabel))
            {
                status += (zh ? " · " : " · ") + stopLabel;
            }
        }
        return status;
    }

    public static string DescribeStatus()
        => DescribeStatus(CaptureView());

    public static string DescribeConfigLine(SolverView view)
    {
        bool zh = Labels.Chinese;
        if (!view.UsesUnifiedApi || view.EffectiveSolveSeconds <= 0)
        {
            return zh ? "求解器配置：沿用当前本地设置（重启加载新版求解器后逐项同步显示）"
                      : "Solver config: using local settings (restart for unified config sync)";
        }
        string delay = view.DeploymentDelaySeconds.HasValue
            ? view.DeploymentDelaySeconds.Value.ToString("0.##")
            : "0";
        string baseLine = zh
            ? $"当前战斗预算 {view.EffectiveSolveSeconds}s · 并行 {view.EffectiveDop} · 药水 {view.PotionPolicyName} · 出牌 {view.DeploymentFastModeName} ({delay}s)"
            : $"budget {view.EffectiveSolveSeconds}s · DOP {view.EffectiveDop} · potions {view.PotionPolicyName} · speed {view.DeploymentFastModeName} ({delay}s)";
        string delegationNote = view.DelegationActive
            ? (zh ? "（会话内存覆盖，退出还原）" : " (session memory override)")
            : "";
        return baseLine + delegationNote;
    }
}
