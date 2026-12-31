using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Ftue;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Screens.DailyRun;
using MegaCrit.Sts2.Core.Nodes.Screens.MainMenu;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireHost.Driver;

namespace SpireAdvisor.Game;

public sealed partial class AutoPlay
{
    public bool DailyPolicyEnabled { get; set; } = true;
    public float DailyBadgeWeight { get; set; } = 1.0f;
    public int DailyAscension { get; set; } = 0;

    private RunState? _dailyRunTimeTrackedRun;
    private double _dailyRunFirstSeenMs;

    private bool IsDailyPolicyRun(RunState? run)
    {
        return DailyPolicyEnabled
            && run != null
            && run.GameMode == GameMode.Daily
            && run.Players.Count == 1;
    }

    private DailyBadgeSnapshot BuildDailyBadgeSnapshot(RunState run, Player p, double modelPwin)
    {
        double nowMs = Time.GetTicksMsec();
        if (!ReferenceEquals(_dailyRunTimeTrackedRun, run) || _dailyRunFirstSeenMs <= 0)
        {
            _dailyRunTimeTrackedRun = run;
            _dailyRunFirstSeenMs = nowMs;
        }
        double elapsedWallSec = Math.Max(0.0, (nowMs - _dailyRunFirstSeenMs) / 1000.0);

        int maxHp = Math.Max(1, p.Creature.MaxHp);
        int curHp = p.Creature.CurrentHp;
        int startingHp = p.Character != null && p.Character.StartingHp > 0 ? p.Character.StartingHp : maxHp;
        int deckCount = p.Deck.Cards.Count;

        int unknownCount = 0;
        int totalRoomsFlat = 0;
        int eliteRoomsFlat = 0;
        RoomType lastRoomType = RoomType.Unassigned;
        int shopGoldSpent = 0;
        int restSiteRoomCount = 0;
        int restSitesMissingHeal = 0;
        int restSitesWithHealChoice = 0;
        int flawlessBossesIfWon = 0;
        int lastRoomFlawlessContribution = 0;
        bool lastRoomIsBoss = false;
        int totalMapPoints = 0;

        ulong selfNetId = p.NetId;
        foreach (var act in run.MapPointHistory)
        {
            foreach (var e in act)
            {
                totalMapPoints++;
                if (e.MapPointType == MapPointType.Unknown) unknownCount++;

                foreach (var r in e.Rooms)
                {
                    RoomType rt = r.RoomType;
                    totalRoomsFlat++;
                    lastRoomType = rt;
                    if (rt == RoomType.Elite) eliteRoomsFlat++;

                    lastRoomIsBoss = rt == RoomType.Boss;
                    lastRoomFlawlessContribution = 0;

                    if (rt == RoomType.RestSite) restSiteRoomCount++;

                    foreach (var ps in e.PlayerStats)
                    {
                        if (ps.PlayerId != selfNetId) continue;
                        if (rt == RoomType.Shop)
                        {
                            shopGoldSpent += ps.GoldSpent;
                        }
                        else if (rt == RoomType.RestSite)
                        {
                            bool healed = ps.RestSiteChoices != null && ps.RestSiteChoices.Contains("HEAL");
                            if (healed) restSitesWithHealChoice++;
                            else restSitesMissingHeal++;
                        }
                        else if (rt == RoomType.Boss && ps.DamageTaken <= 0)
                        {
                            flawlessBossesIfWon++;
                            lastRoomFlawlessContribution++;
                        }
                    }
                }
            }
        }

        int eliteKills = eliteRoomsFlat - (totalRoomsFlat > 0 && lastRoomType == RoomType.Elite ? 1 : 0);
        eliteKills = Math.Max(0, eliteKills);
        int flawlessBossesIfLost = lastRoomIsBoss
            ? Math.Max(0, flawlessBossesIfWon - lastRoomFlawlessContribution)
            : flawlessBossesIfWon;

        var nbCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        int curseCount = 0;
        foreach (CardModel c in p.Deck.Cards)
        {
            if (c == null) continue;
            if (c.Type == CardType.Curse) curseCount++;
            if (c.Rarity != CardRarity.Basic)
            {
                string cid = c.Id != null ? c.Id.Entry : "";
                if (!string.IsNullOrEmpty(cid))
                {
                    nbCounts.TryGetValue(cid, out int n);
                    nbCounts[cid] = n + 1;
                }
            }
        }

        bool hasSnecko = false;
        bool hasFakeSnecko = false;
        foreach (RelicModel r in p.Relics)
        {
            string rid = r?.Id != null ? r.Id.Entry.ToUpperInvariant() : "";
            if (rid.Contains("FAKE_SNECKO_EYE", StringComparison.Ordinal)) hasFakeSnecko = true;
            else if (rid.Contains("SNECKO_EYE", StringComparison.Ordinal)) hasSnecko = true;
        }

        var modIds = new List<string>();
        if (run.Modifiers != null)
        {
            foreach (ModifierModel m in run.Modifiers)
            {
                string entry = m?.Id != null ? (m.Id.Entry ?? "") : "";
                int dot = entry.LastIndexOf('.');
                if (dot >= 0 && dot + 1 < entry.Length) entry = entry.Substring(dot + 1);
                if (entry.Length > 0) modIds.Add(entry.ToUpperInvariant());
            }
        }

        double hpR = curHp / (double)maxHp;
        double heuristicPwin = Math.Clamp(0.12 + 0.78 * hpR, 0.08, 0.92);
        double pwin = modelPwin > 0.0 && modelPwin < 1.0 ? modelPwin : heuristicPwin;

        int remainingPoints = Math.Max(0, 48 - totalMapPoints);
        bool hoarder = modIds.Contains("HOARDER", StringComparer.OrdinalIgnoreCase);
        double growthPerPoint = hoarder ? 0.85 : 0.38;
        int projectedDeckEnd = deckCount + (int)Math.Round(remainingPoints * growthPerPoint, MidpointRounding.AwayFromZero);

        double projectedWinTime;
        if (totalMapPoints < 12 || elapsedWallSec < 60)
        {
            projectedWinTime = 1500.0;
        }
        else
        {
            projectedWinTime = Math.Clamp(elapsedWallSec * (48.0 / totalMapPoints), 300.0, 6000.0);
        }

        return new DailyBadgeSnapshot
        {
            CurHp = curHp,
            MaxHp = maxHp,
            StartingHp = startingHp,
            Gold = p.Gold,
            DeckCount = deckCount,
            RelicCount = p.Relics.Count,
            UnknownCount = unknownCount,
            EliteKills = eliteKills,
            FlawlessBossesIfWon = flawlessBossesIfWon,
            FlawlessBossesIfLost = flawlessBossesIfLost,
            ShopGoldSpent = shopGoldSpent,
            RestSiteRoomCount = restSiteRoomCount,
            RestSitesMissingHeal = restSitesMissingHeal,
            RestSitesWithHealChoice = restSitesWithHealChoice,
            CccComboUnlocked = p.ExtraFields != null && p.ExtraFields.CccomboBadgeUnlocked,
            HasSneckoEye = hasSnecko,
            HasFakeSneckoEye = hasFakeSnecko,
            CurseCount = curseCount,
            ProjectedDeckCountAtEnd = projectedDeckEnd,
            ProjectedWinTimeSeconds = projectedWinTime,
            PwinEstimate = pwin,
            ModifierIds = modIds.ToArray(),
            NonBasicIdCounts = nbCounts,
        };
    }

    private static double ReplyProbOf(JsonNode? item)
    {
        if (item?["prob"] is JsonValue pv && pv.TryGetValue(out double p)) return p;
        return 0.05;
    }

    private static bool ReplyRowBanned(JsonNode? item)
    {
        if (item?["banned"] is JsonValue bv && bv.TryGetValue(out bool b)) return b;
        return false;
    }

    private void ApplyDailyChallengePolicy(Decision d, JsonObject reply, ref int targetRow, RunState run)
    {
        try
        {
            if (!IsDailyPolicyRun(run)) return;
            if (d.Kind != DecisionKind.Map && d.Kind != DecisionKind.Rest
                && d.Kind != DecisionKind.CardReward && d.Kind != DecisionKind.Shop
                && d.Kind != DecisionKind.CardSelect)
            {
                return;
            }
            if (reply["actions"] is not JsonArray arr || arr.Count == 0) return;
            if (targetRow < 0 || targetRow >= d.Actions.Count) return;

            Player p = run.Players[0];
            double modelPwin = -1.0;
            if (reply["pwin"] is JsonValue pwv && pwv.TryGetValue(out double pw) && pw > 0.0 && pw < 1.0)
            {
                modelPwin = pw;
            }
            DailyBadgeSnapshot snap = BuildDailyBadgeSnapshot(run, p, modelPwin);
            var badges = DailyChallengeCore.EvaluateBadges(snap, true);
            int nonWinLocked = badges.Count(b => !b.RequiresWin && b.Obtained);
            int winCondMet = badges.Count(b => b.RequiresWin && b.Obtained);
            int floorReached = 0;
            foreach (var act in run.MapPointHistory) floorReached += act.Count;
            string ctxStr = $"floor={floorReached} hp={snap.CurHp}/{snap.MaxHp} nonWinBadge={nonWinLocked}/7 winCondMet={winCondMet}/12";

            int bestRow = -1;
            double bestScore = double.NegativeInfinity;
            double origScore = 0.0;
            string bestNote = "";
            float bw = DailyBadgeWeight;

            if (d.Kind == DecisionKind.Map)
            {
                foreach (JsonNode? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || ReplyRowBanned(item)) continue;
                    LegalAction la = d.Actions[r];
                    if (la.Verb != Verb.Travel || la.Source.MapPoint == null) continue;

                    var mi = new DailyChallengeCore.MapCandidateInput
                    {
                        RoomKind = la.Source.MapPoint.PointType.ToString(),
                        HpRatio = snap.MaxHp > 0 ? snap.CurHp / (double)snap.MaxHp : 1.0,
                        CurHp = snap.CurHp,
                        MaxHp = snap.MaxHp,
                        Gold = snap.Gold,
                        EliteKills = snap.EliteKills,
                        UnknownCount = snap.UnknownCount,
                        RelicCount = snap.RelicCount,
                        ActIndex = run.CurrentActIndex,
                        ModNightTerrors = snap.HasModifier("NIGHT_TERRORS"),
                        ModMurderous = snap.HasModifier("MURDEROUS"),
                        ModDeadlyEvents = snap.HasModifier("DEADLY_EVENTS"),
                        ModFlight = snap.HasModifier("FLIGHT"),
                        PwinModel = modelPwin,
                        BadgeWeight = bw,
                        ModelProb = ReplyProbOf(item),
                    };
                    var u = DailyChallengeCore.ScoreMapCandidate(mi);
                    if (r == targetRow) origScore = u.TotalNats;
                    if (u.TotalNats > bestScore) { bestScore = u.TotalNats; bestRow = r; bestNote = u.Note; }
                }
            }
            else if (d.Kind == DecisionKind.Rest)
            {
                foreach (JsonNode? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || ReplyRowBanned(item)) continue;
                    LegalAction la = d.Actions[r];
                    if (la.Source.Kind != RefKind.RestOption || la.Source.RestOption == null) continue;
                    string optId = la.Source.RestOption.OptionId ?? "";
                    var u = DailyChallengeCore.ScoreRestOption(optId, snap, bw, ReplyProbOf(item), p.Deck.UpgradableCardCount);
                    if (r == targetRow) origScore = u.TotalNats;
                    if (u.TotalNats > bestScore) { bestScore = u.TotalNats; bestRow = r; bestNote = u.Note; }
                }
            }
            else if (d.Kind == DecisionKind.CardReward)
            {
                foreach (JsonNode? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || ReplyRowBanned(item)) continue;
                    LegalAction la = d.Actions[r];
                    double prob = ReplyProbOf(item);
                    double prior = Math.Log(Math.Clamp(prob, 0.01, 1.0));
                    double score;
                    string note;
                    if (la.Source.Kind == RefKind.Card && la.Source.Card != null)
                    {
                        CardModel c = la.Source.Card;
                        string cid = c.Id != null ? c.Id.Entry : "";
                        bool isBasic = c.Rarity == CardRarity.Basic;
                        bool isCurse = c.Type == CardType.Curse;
                        double bNats = DailyChallengeCore.ScoreCardAddOrSkipBadgeNats(snap, cid, isBasic, isCurse, false, bw);
                        score = prior + bNats;
                        note = $"take {Labels.Of(d, r)} bNats={bNats:0.##}";
                    }
                    else if (la.Verb == Verb.Skip
                        || (la.Source.Kind == RefKind.CardRewardAlt && la.Source.CardRewardAlt != null && la.Source.CardRewardAlt.OptionId == "Skip"))
                    {
                        double bNats = DailyChallengeCore.ScoreCardAddOrSkipBadgeNats(snap, null, true, false, true, bw);
                        score = prior + bNats;
                        note = "skip card reward";
                    }
                    else
                    {
                        score = prior;
                        note = "other card reward alt";
                    }
                    if (r == targetRow) origScore = score;
                    if (score > bestScore) { bestScore = score; bestRow = r; bestNote = note; }
                }
            }
            else if (d.Kind == DecisionKind.Shop)
            {
                foreach (JsonNode? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || ReplyRowBanned(item)) continue;
                    LegalAction la = d.Actions[r];
                    var si = new DailyChallengeCore.ShopCandidateInput
                    {
                        EntryKind = "None",
                        ModelProb = ReplyProbOf(item),
                        BadgeWeight = bw,
                    };
                    if (la.Verb == Verb.Proceed)
                    {
                        si.EntryKind = "Proceed";
                    }
                    else if (la.Source.Kind == RefKind.ShopEntry && la.Source.ShopEntry != null)
                    {
                        MerchantEntry e = la.Source.ShopEntry;
                        si.Cost = Math.Max(0, e.Cost);
                        bool baseOk = e.EnoughGold && e.IsStocked;
                        if (e is MerchantCardRemovalEntry mcre)
                        {
                            si.EntryKind = "Removal";
                            si.AffordableAndStocked = baseOk && !mcre.Used;
                        }
                        else if (e is MerchantCardEntry mce)
                        {
                            si.EntryKind = "Card";
                            CardModel? c = mce.CreationResult != null ? mce.CreationResult.Card : null;
                            si.CardId = c?.Id != null ? c.Id.Entry : "";
                            si.IsBasicRarity = c != null && c.Rarity == CardRarity.Basic;
                            si.IsCurse = c != null && c.Type == CardType.Curse;
                            si.AffordableAndStocked = baseOk;
                        }
                        else if (e is MerchantRelicEntry mre)
                        {
                            si.EntryKind = "Relic";
                            si.RelicEntryId = mre.Model?.Id != null ? mre.Model.Id.Entry : "";
                            si.AffordableAndStocked = baseOk;
                        }
                        else if (e is MerchantPotionEntry mpe)
                        {
                            si.EntryKind = "Potion";
                            si.AffordableAndStocked = baseOk;
                        }
                        else
                        {
                            si.EntryKind = "Other";
                            si.AffordableAndStocked = baseOk;
                        }
                    }
                    var u = DailyChallengeCore.ScoreShopCandidate(snap, si);
                    if (r == targetRow) origScore = u.TotalNats;
                    if (u.TotalNats > bestScore) { bestScore = u.TotalNats; bestRow = r; bestNote = u.Note; }
                }
            }
            else if (d.Kind == DecisionKind.CardSelect)
            {
                if (d.Context is not CardSelectContext csc || csc.Kind != CardSelectKind.DeckRemoval || csc.Picked.Count > 0)
                {
                    return;
                }
                foreach (JsonNode? item in arr)
                {
                    if (item?["row"] is not JsonValue rv || !rv.TryGetValue(out int r)
                        || r < 0 || r >= d.Actions.Count || ReplyRowBanned(item)) continue;
                    LegalAction la = d.Actions[r];
                    if (la.Verb != Verb.SelectCard || la.Source.Kind != RefKind.Card || la.Source.Card == null) continue;
                    CardModel c = la.Source.Card;
                    string cid = c.Id != null ? c.Id.Entry : "";
                    bool isCurse = c.Type == CardType.Curse;
                    bool isBasicStrike = c.Type == CardType.Attack && c.Rarity == CardRarity.Basic;
                    bool isBasicDefend = c.Type == CardType.Skill && c.Rarity == CardRarity.Basic;
                    bool isNonBasicDup = false;
                    if (!isBasicStrike && !isBasicDefend && c.Rarity != CardRarity.Basic
                        && snap.NonBasicIdCounts.TryGetValue(cid, out int cnt) && cnt >= 2)
                    {
                        isNonBasicDup = true;
                    }
                    bool exhausted = false;
                    int srcIdx = la.Source.Index;
                    if (srcIdx >= 0 && srcIdx < csc.OptionPicked.Length)
                    {
                        int total = csc.OptionCounts != null && srcIdx < csc.OptionCounts.Count ? csc.OptionCounts[srcIdx] : 1;
                        exhausted = csc.OptionPicked[srcIdx] >= total;
                    }
                    double bonus = DailyChallengeCore.ScoreRemovalSelectBadgeNats(isCurse, isBasicStrike, isBasicDefend, isNonBasicDup, exhausted);
                    double score = Math.Log(Math.Clamp(ReplyProbOf(item), 0.01, 1.0)) + bonus;
                    if (r == targetRow) origScore = score;
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestRow = r;
                        bestNote = $"removeSelect curse={isCurse} strike={isBasicStrike} dup={isNonBasicDup}";
                    }
                }
            }

            if (bestRow >= 0 && bestRow != targetRow)
            {
                double diff = bestScore - origScore;
                if (d.Kind == DecisionKind.CardReward && diff < 0.35)
                {
                    return;
                }
                string msg = string.Format(CultureInfo.InvariantCulture,
                    "autoplay daily policy ({0}, {1}): replacing row {2} ({3}, score={4:0.##}) with row {5} ({6}, score={7:0.##}, gain={8:0.##} nats) [{9}]",
                    d.Kind, ctxStr, targetRow, Labels.Of(d, targetRow), origScore,
                    bestRow, Labels.Of(d, bestRow), bestScore, diff, bestNote);
                LogPolicyGuardOnce(d, targetRow, bestRow, msg);
                targetRow = bestRow;
            }
        }
        catch (Exception e)
        {
            Log.Warn("daily policy guard error (keeping original choice): " + e.Message);
        }
    }

    private async Task<bool> TryLaunchDailyFromSubmenuAsync(NMainMenu mm, NSingleplayerSubmenu? spSubmenu, string? targetChar)
    {
        NButton? dailyBtn = spSubmenu?._dailyButton
            ?? spSubmenu?.GetNodeOrNull<NButton>("%DailyButton")
            ?? mm.GetNodeOrNull<Control>("Submenus/SingleplayerSubmenu")?.GetNodeOrNull<NButton>("%DailyButton");
        if (dailyBtn == null || !GodotObject.IsInstanceValid(dailyBtn) || !dailyBtn.Visible || !dailyBtn.IsEnabled)
        {
            Log.Warn("autoplay: Daily mode button is locked or unavailable on SingleplayerSubmenu; falling back to Standard mode");
            return false;
        }

        dailyBtn.ForceClick();
        NDailyRunScreen? dailyScreen = null;
        bool dailyOpened = await WaitUntil(() =>
        {
            if (!GodotObject.IsInstanceValid(mm)) return true;
            dailyScreen = FindDailyRunScreen(mm);
            return dailyScreen != null && GodotObject.IsInstanceValid(dailyScreen) && dailyScreen.Visible;
        }, 20);
        if (!dailyOpened || !Enabled || CombatOnly || !AutoRestart || dailyScreen == null || !GodotObject.IsInstanceValid(dailyScreen))
        {
            Log.Warn($"autoplay: Daily screen did not open (opened={dailyOpened}); falling back to Standard mode");
            return false;
        }

        bool ok = await LaunchDailyRunScreenAsync(dailyScreen, targetChar);
        if (!ok)
        {
            Log.Warn("autoplay: Daily run launch did not confirm; falling back if still in menu");
        }
        return ok;
    }

    private static NDailyRunScreen? FindDailyRunScreen(NMainMenu mm)
    {
        if (mm.SubmenuStack?.Peek() is NDailyRunScreen top && GodotObject.IsInstanceValid(top))
        {
            return top;
        }
        Node? submenus = mm.GetNodeOrNull("Submenus");
        if (submenus != null && GodotObject.IsInstanceValid(submenus))
        {
            NDailyRunScreen? found = Assist.FindAll<NDailyRunScreen>(submenus)
                .FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
            if (found != null) return found;
        }
        return Assist.FindAll<NDailyRunScreen>(mm).FirstOrDefault(s => GodotObject.IsInstanceValid(s) && s.Visible);
    }

    private async Task<bool> LaunchDailyRunScreenAsync(NDailyRunScreen screen, string? targetChar)
    {
        if (screen == null || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }

        NConfirmButton? embark = screen._embarkButton ?? screen.GetNodeOrNull<NConfirmButton>("%ConfirmButton");
        bool ready = await WaitUntil(() =>
        {
            if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen)) return true;
            if (NModalContainer.Instance?.OpenModal is NFtue)
            {
                Assist.TryDismissFtueModal();
            }
            embark = screen._embarkButton ?? screen.GetNodeOrNull<NConfirmButton>("%ConfirmButton");
            return screen._lobby != null
                && embark != null && GodotObject.IsInstanceValid(embark)
                && embark.IsEnabled && embark.Visible;
        }, 30);
        if (!ready || !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            Log.Warn($"autoplay: daily screen embark not ready (ready={ready})");
            return false;
        }

        if (!string.IsNullOrWhiteSpace(targetChar) && !string.Equals(targetChar, "AUTO", StringComparison.OrdinalIgnoreCase))
        {
            try
            {
                CharacterModel? cm = ModelDb.All
                    .OfType<CharacterModel>()
                    .FirstOrDefault(c => c.Id != null && string.Equals(c.Id.Entry, targetChar, StringComparison.OrdinalIgnoreCase));
                if (cm != null && screen._lobby != null)
                {
                    string beforeChar = screen._lobby.LocalPlayer.character?.Id?.Entry ?? "";
                    if (!string.Equals(beforeChar, targetChar, StringComparison.OrdinalIgnoreCase))
                    {
                        screen._lobby.SetLocalCharacter(cm, false);
                        await Assist.Frames(6);
                        string afterChar = screen._lobby.LocalPlayer.character?.Id?.Entry ?? "";
                        if (!string.Equals(afterChar, targetChar, StringComparison.OrdinalIgnoreCase))
                        {
                            Log.Warn($"autoplay: daily target character '{targetChar}' not applied (lobby has '{afterChar}', may be locked); keeping lobby character");
                        }
                        else
                        {
                            Log.Info($"autoplay: daily lobby character set to {afterChar}");
                        }
                    }
                }
            }
            catch (Exception e)
            {
                Log.Warn("autoplay: daily character select failed (keeping lobby character): " + e.Message);
            }
        }

        try
        {
            if (screen._lobby != null)
            {
                int wantAsc = DailyAscension >= 0 ? DailyAscension : (Ascension >= 0 ? Ascension : 0);
                int targetAsc = Math.Clamp(wantAsc, 0, Math.Max(0, screen._lobby.MaxAscension));
                if (screen._lobby.Ascension != targetAsc)
                {
                    screen._lobby.SyncAscensionChange(targetAsc);
                    await Assist.Frames(4);
                }
                Log.Info($"autoplay: daily lobby ascension={screen._lobby.Ascension} (note: Daily leaderboard score has no ascension multiplier)");
            }
        }
        catch (Exception e)
        {
            Log.Warn("autoplay: daily ascension sync failed: " + e.Message);
        }

        if (!Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen))
        {
            return false;
        }
        embark = screen._embarkButton ?? screen.GetNodeOrNull<NConfirmButton>("%ConfirmButton");
        if (embark == null || !GodotObject.IsInstanceValid(embark))
        {
            return false;
        }
        bool btnReady = await WaitUntil(() =>
            !GodotObject.IsInstanceValid(embark) || (embark.IsEnabled && embark.IsVisibleInTree()), 10);
        if (!btnReady || !Enabled || CombatOnly || !AutoRestart || !GodotObject.IsInstanceValid(screen)
            || !GodotObject.IsInstanceValid(embark) || !embark.IsEnabled)
        {
            Log.Warn("autoplay: daily embark button disabled before click");
            return false;
        }

        embark.ForceClick();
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

        RunState? started = RunManager.Instance.DebugOnlyGetState();
        if (RunManager.Instance.IsInProgress && started != null)
        {
            _menuFailCount = 0;
            Log.Info($"autoplay: daily run launched confirmed gameMode={started.GameMode} char={started.Players[0].Character?.Id.Entry}");
            return started.GameMode == GameMode.Daily;
        }
        return false;
    }
}
