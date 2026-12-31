using System;
using System.Collections.Generic;
using System.Globalization;

namespace SpireAdvisor.Game;

public sealed class DailyBadgeSnapshot
{
    public int CurHp { get; set; }
    public int MaxHp { get; set; }
    public int StartingHp { get; set; }
    public int Gold { get; set; }
    public int DeckCount { get; set; }
    public int RelicCount { get; set; }
    public int UnknownCount { get; set; }
    public int EliteKills { get; set; }
    public int FlawlessBossesIfWon { get; set; }
    public int FlawlessBossesIfLost { get; set; }
    public int ShopGoldSpent { get; set; }
    public int RestSiteRoomCount { get; set; }
    public int RestSitesMissingHeal { get; set; }
    public int RestSitesWithHealChoice { get; set; }
    public bool CccComboUnlocked { get; set; }
    public bool HasSneckoEye { get; set; }
    public bool HasFakeSneckoEye { get; set; }
    public int CurseCount { get; set; }
    public int ProjectedDeckCountAtEnd { get; set; } = -1;
    public double ProjectedWinTimeSeconds { get; set; } = 1200.0;
    public double PwinEstimate { get; set; } = 0.5;
    public string[] ModifierIds { get; set; } = Array.Empty<string>();
    public Dictionary<string, int> NonBasicIdCounts { get; set; } = new Dictionary<string, int>();

    public int EffectiveProjectedDeckCount => ProjectedDeckCountAtEnd >= 0 ? ProjectedDeckCountAtEnd : DeckCount;

    public bool HasModifier(string entry)
    {
        if (ModifierIds == null) return false;
        for (int i = 0; i < ModifierIds.Length; i++)
        {
            if (string.Equals(ModifierIds[i], entry, StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }

    public DailyBadgeSnapshot Clone()
    {
        var nb = new Dictionary<string, int>(StringComparer.Ordinal);
        if (NonBasicIdCounts != null)
        {
            foreach (var kv in NonBasicIdCounts) nb[kv.Key] = kv.Value;
        }
        return new DailyBadgeSnapshot
        {
            CurHp = CurHp,
            MaxHp = MaxHp,
            StartingHp = StartingHp,
            Gold = Gold,
            DeckCount = DeckCount,
            RelicCount = RelicCount,
            UnknownCount = UnknownCount,
            EliteKills = EliteKills,
            FlawlessBossesIfWon = FlawlessBossesIfWon,
            FlawlessBossesIfLost = FlawlessBossesIfLost,
            ShopGoldSpent = ShopGoldSpent,
            RestSiteRoomCount = RestSiteRoomCount,
            RestSitesMissingHeal = RestSitesMissingHeal,
            RestSitesWithHealChoice = RestSitesWithHealChoice,
            CccComboUnlocked = CccComboUnlocked,
            HasSneckoEye = HasSneckoEye,
            HasFakeSneckoEye = HasFakeSneckoEye,
            CurseCount = CurseCount,
            ProjectedDeckCountAtEnd = EffectiveProjectedDeckCount,
            ProjectedWinTimeSeconds = ProjectedWinTimeSeconds,
            PwinEstimate = PwinEstimate,
            ModifierIds = ModifierIds != null ? (string[])ModifierIds.Clone() : Array.Empty<string>(),
            NonBasicIdCounts = nb,
        };
    }
}

public sealed class DailyBadgeResult
{
    public string Id { get; set; } = "";
    public bool RequiresWin { get; set; }
    public bool Obtained { get; set; }
    public double Progress { get; set; }
    public string Detail { get; set; } = "";
}

public static class DailyChallengeCore
{
    public const int SoloBadgeCount = 19;

    public static readonly string[] SoloBadgeIds =
    {
        "CCCCOMBO", "CURSES", "DOUBLE_SNECKO", "ELITE", "FAMISHED", "GLUTTON",
        "HIGHLANDER", "HONED", "BIG_DECK", "ILIKESHINY", "KACHING", "MONEY_MONEY",
        "MYSTERY_MACHINE", "PERFECT", "RESTFUL", "RESTLESS", "SPEEDY", "TABLET", "TINY_DECK",
    };

    public static bool IsWinRequiredBadge(string id)
    {
        switch (id)
        {
            case "CURSES":
            case "FAMISHED":
            case "GLUTTON":
            case "HIGHLANDER":
            case "HONED":
            case "BIG_DECK":
            case "MONEY_MONEY":
            case "RESTFUL":
            case "RESTLESS":
            case "SPEEDY":
            case "TABLET":
            case "TINY_DECK":
                return true;
            default:
                return false;
        }
    }

    public static int EncodeDailyScore(bool won, int floorReached, int badgesCount, long timeSec)
    {
        int vCode = won ? 2 : 1;
        int f = Math.Clamp(floorReached, 0, 99);
        int b = Math.Clamp(badgesCount, 0, 99);
        long t = Math.Clamp(timeSec, 0L, 9999L);
        return (int)(vCode * 100_000_000L + f * 1_000_000L + b * 10_000L + (9999L - t));
    }

    public static bool TryDecodeDailyScore(int encodedScore, out int victory, out int floors, out int badges, out int runTime)
    {
        victory = encodedScore / 100_000_000;
        floors = encodedScore / 1_000_000 % 100;
        badges = encodedScore / 10_000 % 100;
        runTime = 9999 - (encodedScore % 10_000);
        bool valid = (uint)(victory - 1) <= 2u
            && floors >= 0 && floors <= 99
            && badges >= 0 && badges <= 99
            && runTime >= 0 && runTime <= 9999;
        return valid;
    }

    public static double Clamp01(double v) => v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v);

    private static double Sigmoid(double x)
    {
        if (x >= 40.0) return 1.0;
        if (x <= -40.0) return 0.0;
        return 1.0 / (1.0 + Math.Exp(-x));
    }

    private static int NonBasicDuplicateExtra(DailyBadgeSnapshot s)
    {
        if (s.NonBasicIdCounts == null) return 0;
        int extra = 0;
        foreach (var kv in s.NonBasicIdCounts)
        {
            if (kv.Value > 1) extra += kv.Value - 1;
        }
        return extra;
    }

    private static int MaxNonBasicCopies(DailyBadgeSnapshot s)
    {
        if (s.NonBasicIdCounts == null || s.NonBasicIdCounts.Count == 0) return 0;
        int m = 0;
        foreach (var kv in s.NonBasicIdCounts)
        {
            if (kv.Value > m) m = kv.Value;
        }
        return m;
    }

    public static List<DailyBadgeResult> EvaluateBadges(DailyBadgeSnapshot s, bool won)
    {
        var list = new List<DailyBadgeResult>(SoloBadgeCount);
        int maxSame = MaxNonBasicCopies(s);
        int dupExtra = NonBasicDuplicateExtra(s);
        int famThreshold = (s.StartingHp + 1) / 2;
        int maxGain = s.MaxHp - s.StartingHp;
        double speedyTime = s.ProjectedWinTimeSeconds >= 0 ? s.ProjectedWinTimeSeconds : 1200.0;

        void Add(string id, bool condOk, double progress, string detail)
        {
            bool reqWin = IsWinRequiredBadge(id);
            bool obtained = (reqWin ? won : true) && condOk;
            list.Add(new DailyBadgeResult
            {
                Id = id,
                RequiresWin = reqWin,
                Obtained = obtained,
                Progress = Clamp01(progress),
                Detail = detail,
            });
        }

        foreach (string id in SoloBadgeIds)
        {
            switch (id)
            {
                case "CCCCOMBO":
                    Add(id, s.CccComboUnlocked, s.CccComboUnlocked ? 1.0 : 0.0, s.CccComboUnlocked ? "20/turn done" : "play 20 cards in a turn");
                    break;
                case "CURSES":
                    Add(id, s.CurseCount >= 5, s.CurseCount / 5.0, $"{s.CurseCount}/5 curses");
                    break;
                case "DOUBLE_SNECKO":
                    double dsP = (s.HasSneckoEye ? 0.5 : 0.0) + (s.HasFakeSneckoEye ? 0.5 : 0.0);
                    Add(id, s.HasSneckoEye && s.HasFakeSneckoEye, dsP, (s.HasSneckoEye ? "1" : "0") + "+" + (s.HasFakeSneckoEye ? "1" : "0") + " snecko eyes");
                    break;
                case "ELITE":
                    Add(id, s.EliteKills >= 3, s.EliteKills / 3.0, $"{s.EliteKills}/3 elites");
                    break;
                case "FAMISHED":
                    Add(id, s.MaxHp < famThreshold, s.MaxHp < famThreshold ? 1.0 : Math.Max(0.0, 1.0 - (s.MaxHp - famThreshold) / 30.0), $"maxHp {s.MaxHp} vs <{famThreshold}");
                    break;
                case "GLUTTON":
                    Add(id, maxGain >= 15, maxGain / 15.0, $"+{maxGain}/+15 maxHp");
                    break;
                case "HIGHLANDER":
                    Add(id, dupExtra == 0, dupExtra == 0 ? 1.0 : 1.0 / (1.0 + dupExtra), dupExtra == 0 ? "no non-starter dup" : $"{dupExtra} extra dup");
                    break;
                case "HONED":
                    Add(id, maxSame >= 5, maxSame / 5.0, $"{maxSame}/5 same non-starter");
                    break;
                case "BIG_DECK":
                    Add(id, s.DeckCount >= 40, s.DeckCount / 40.0, $"{s.DeckCount}/40 cards");
                    break;
                case "ILIKESHINY":
                    Add(id, s.RelicCount >= 25, s.RelicCount / 25.0, $"{s.RelicCount}/25 relics");
                    break;
                case "KACHING":
                    Add(id, s.ShopGoldSpent >= 1000, s.ShopGoldSpent / 1000.0, $"{s.ShopGoldSpent}/1000 shop gold spent");
                    break;
                case "MONEY_MONEY":
                    Add(id, s.Gold >= 200, s.Gold / 200.0, $"{s.Gold}/200 gold");
                    break;
                case "MYSTERY_MACHINE":
                    Add(id, s.UnknownCount >= 15, s.UnknownCount / 15.0, $"{s.UnknownCount}/15 ? rooms");
                    break;
                case "PERFECT":
                    int fl = won ? s.FlawlessBossesIfWon : s.FlawlessBossesIfLost;
                    Add(id, fl >= 1, fl >= 1 ? 1.0 : 0.0, $"{fl} flawless boss");
                    break;
                case "RESTFUL":
                    Add(id, s.RestSiteRoomCount > 0 && s.RestSitesMissingHeal == 0,
                        s.RestSiteRoomCount == 0 ? 0.2 : (s.RestSitesMissingHeal == 0 ? 1.0 : 0.0),
                        $"rests {s.RestSiteRoomCount}, non-HEAL {s.RestSitesMissingHeal}");
                    break;
                case "RESTLESS":
                    Add(id, s.RestSiteRoomCount > 0 && s.RestSitesWithHealChoice == 0,
                        s.RestSiteRoomCount == 0 ? 0.2 : (s.RestSitesWithHealChoice == 0 ? 1.0 : 0.0),
                        $"rests {s.RestSiteRoomCount}, HEAL used {s.RestSitesWithHealChoice}");
                    break;
                case "SPEEDY":
                    Add(id, speedyTime <= 3000.0, speedyTime <= 3000.0 ? 1.0 : Math.Max(0.0, 1.0 - (speedyTime - 3000.0) / 600.0), $"winTime ~{speedyTime:0}s vs <=3000s");
                    break;
                case "TABLET":
                    Add(id, s.MaxHp == 1, s.MaxHp == 1 ? 1.0 : 0.0, $"maxHp {s.MaxHp} vs 1");
                    break;
                case "TINY_DECK":
                    Add(id, s.DeckCount <= 20, s.DeckCount <= 20 ? 1.0 : Math.Max(0.0, 1.0 - (s.DeckCount - 20) / 15.0), $"{s.DeckCount}/<=20 cards");
                    break;
                default:
                    Add(id, false, 0.0, "");
                    break;
            }
        }
        return list;
    }

    public static int CountObtainedBadges(DailyBadgeSnapshot s, bool won)
    {
        var list = EvaluateBadges(s, won);
        int c = 0;
        for (int i = 0; i < list.Count; i++)
        {
            if (list[i].Obtained) c++;
        }
        return c;
    }

    private static double CurveCount01(double x, double power)
    {
        x = Clamp01(x);
        return x >= 1.0 ? 1.0 : Math.Pow(x, power) * 0.97;
    }

    private static double PiecewiseCountProb(int count, double[] table)
    {
        if (count < 0) count = 0;
        if (count >= table.Length) return table[table.Length - 1];
        return table[count];
    }

    public static Dictionary<string, double> EstimateBadgeProbAtEnd(DailyBadgeSnapshot s, double pWin, double estWinTimeSec)
    {
        pWin = Clamp01(pWin);
        var res = new Dictionary<string, double>(SoloBadgeCount, StringComparer.Ordinal);

        res["CCCCOMBO"] = s.CccComboUnlocked ? 0.99 : 0.01;
        res["CURSES"] = pWin * CurveCount01(s.CurseCount / 5.0, 1.4);
        double dsP = s.HasSneckoEye && s.HasFakeSneckoEye ? 0.99 : (s.HasSneckoEye || s.HasFakeSneckoEye ? 0.22 : 0.02);
        res["DOUBLE_SNECKO"] = dsP;
        res["ELITE"] = s.EliteKills >= 3 ? 0.99 : CurveCount01(s.EliteKills / 3.0, 1.25);
        int famTh = (s.StartingHp + 1) / 2;
        double famP = s.MaxHp < famTh ? 0.97 : Math.Max(0.0, 0.25 - (s.MaxHp - famTh) * 0.015);
        res["FAMISHED"] = pWin * famP;
        res["GLUTTON"] = pWin * CurveCount01((s.MaxHp - s.StartingHp) / 15.0, 1.2);
        int dupExtra = NonBasicDuplicateExtra(s);
        double hlBase = dupExtra == 0 ? 0.85 : (dupExtra == 1 ? 0.38 : (dupExtra == 2 ? 0.16 : (dupExtra == 3 ? 0.06 : 0.01)));
        if (s.HasModifier("HOARDER")) hlBase = Math.Min(hlBase, dupExtra == 0 ? 0.15 : 0.02);
        res["HIGHLANDER"] = pWin * hlBase;
        int maxSame = MaxNonBasicCopies(s);
        double[] honedTable = { 0.01, 0.03, 0.09, 0.24, 0.58, 0.97 };
        double honedBase = PiecewiseCountProb(maxSame, honedTable);
        if (s.HasModifier("HOARDER") && maxSame < 5) honedBase = Math.Min(0.92, honedBase + 0.12);
        res["HONED"] = pWin * honedBase;
        int projDeck = s.EffectiveProjectedDeckCount;
        double bigP = projDeck >= 40 ? 0.97 : Sigmoid((projDeck - 40.0) / 3.0) * 0.94;
        res["BIG_DECK"] = pWin * bigP;
        res["ILIKESHINY"] = s.RelicCount >= 25 ? 0.99 : CurveCount01(s.RelicCount / 25.0, 1.35);
        res["KACHING"] = s.ShopGoldSpent >= 1000 ? 0.99 : CurveCount01(s.ShopGoldSpent / 1000.0, 1.2);
        double mmP = s.Gold >= 200 ? 0.97 : Math.Pow(Clamp01(s.Gold / 200.0), 2.0) * 0.95;
        res["MONEY_MONEY"] = pWin * mmP;
        res["MYSTERY_MACHINE"] = s.UnknownCount >= 15 ? 0.99 : CurveCount01(s.UnknownCount / 15.0, 1.25);
        int flNow = Math.Max(s.FlawlessBossesIfWon, s.FlawlessBossesIfLost);
        res["PERFECT"] = flNow >= 1 ? 0.99 : 0.10;
        res["RESTFUL"] = s.RestSitesMissingHeal > 0 ? 0.0 : pWin * (s.RestSiteRoomCount > 0 ? 0.45 : 0.20);
        res["RESTLESS"] = s.RestSitesWithHealChoice > 0 ? 0.0 : pWin * (s.RestSiteRoomCount > 0 ? 0.35 : 0.15);
        double spP = estWinTimeSec <= 2850.0 ? 0.97 : (estWinTimeSec <= 3000.0 ? 0.75 : Math.Max(0.02, 0.75 - (estWinTimeSec - 3000.0) / 600.0));
        res["SPEEDY"] = pWin * spP;
        res["TABLET"] = pWin * (s.MaxHp == 1 ? 0.97 : 0.0);
        double tinyP = projDeck <= 20 ? 0.97 : Sigmoid((20.5 - projDeck) / 1.8) * 0.94;
        if (s.HasModifier("HOARDER")) tinyP = Math.Min(tinyP, 0.02);
        res["TINY_DECK"] = pWin * tinyP;

        return res;
    }

    public static double ExpectedTotalBadges(DailyBadgeSnapshot s, double pWin, double estWinTimeSec)
    {
        var probs = EstimateBadgeProbAtEnd(s, pWin, estWinTimeSec);
        double sum = 0.0;
        foreach (var kv in probs) sum += kv.Value;
        return sum;
    }

    public static double ExpectedBadgesDelta(DailyBadgeSnapshot before, DailyBadgeSnapshot after, double pWin, double estWinTimeSec)
    {
        return ExpectedTotalBadges(after, pWin, estWinTimeSec) - ExpectedTotalBadges(before, pWin, estWinTimeSec);
    }

    public static void ApplyCardAdd(DailyBadgeSnapshot s, string cardId, bool isBasicRarity, bool isCurse, int copies)
    {
        if (copies <= 0) return;
        s.DeckCount += copies;
        s.ProjectedDeckCountAtEnd = s.EffectiveProjectedDeckCount + copies;
        if (!isBasicRarity && !string.IsNullOrEmpty(cardId))
        {
            if (s.NonBasicIdCounts == null) s.NonBasicIdCounts = new Dictionary<string, int>(StringComparer.Ordinal);
            s.NonBasicIdCounts.TryGetValue(cardId, out int cur);
            s.NonBasicIdCounts[cardId] = cur + copies;
        }
        if (isCurse) s.CurseCount += copies;
    }

    public static void ApplyCardRemove(DailyBadgeSnapshot s, string cardId, bool isBasicRarity, bool isCurse)
    {
        if (s.DeckCount > 0) s.DeckCount -= 1;
        s.ProjectedDeckCountAtEnd = Math.Max(0, s.EffectiveProjectedDeckCount - 1);
        if (!isBasicRarity && s.NonBasicIdCounts != null && !string.IsNullOrEmpty(cardId)
            && s.NonBasicIdCounts.TryGetValue(cardId, out int cur) && cur > 0)
        {
            if (cur == 1) s.NonBasicIdCounts.Remove(cardId);
            else s.NonBasicIdCounts[cardId] = cur - 1;
        }
        if (isCurse && s.CurseCount > 0) s.CurseCount -= 1;
    }

    public sealed class MapCandidateInput
    {
        public string RoomKind { get; set; } = "Monster";
        public double HpRatio { get; set; } = 1.0;
        public int CurHp { get; set; }
        public int MaxHp { get; set; } = 70;
        public int Gold { get; set; }
        public int EliteKills { get; set; }
        public int UnknownCount { get; set; }
        public int RelicCount { get; set; }
        public int ActIndex { get; set; }
        public bool ModNightTerrors { get; set; }
        public bool ModMurderous { get; set; }
        public bool ModDeadlyEvents { get; set; }
        public bool ModFlight { get; set; }
        public double PwinModel { get; set; } = -1.0;
        public double BadgeWeight { get; set; } = 1.0;
        public double ModelProb { get; set; } = 0.25;
    }

    public sealed class UtilityBreakdown
    {
        public double TotalNats { get; set; }
        public double PriorNats { get; set; }
        public double SurvivalNats { get; set; }
        public double BadgeNats { get; set; }
        public double ExpectedBadgeDelta { get; set; }
        public string Note { get; set; } = "";
    }

    public static UtilityBreakdown ScoreMapCandidate(MapCandidateInput m)
    {
        string pt = m.RoomKind ?? "Monster";
        double hpR = Math.Max(0.05, Clamp01(m.HpRatio));
        double actMul = 1.0 + 0.12 * Math.Clamp(m.ActIndex, 0, 3);
        double lossFrac;
        switch (pt)
        {
            case "Elite": lossFrac = 0.20 * (m.ModMurderous ? 1.25 : 1.0) * actMul; break;
            case "Monster": lossFrac = 0.085 * (m.ModMurderous ? 1.2 : 1.0) * actMul; break;
            case "Boss": lossFrac = 0.23 * actMul; break;
            case "Unknown": lossFrac = (m.ModDeadlyEvents ? 0.13 : 0.075) * (m.ModMurderous ? 1.15 : 1.0) * actMul; break;
            case "Treasure": lossFrac = 0.0; break;
            case "Shop": lossFrac = 0.0; break;
            case "RestSite": lossFrac = 0.0; break;
            default: lossFrac = 0.02 * actMul; break;
        }

        double survNats = 0.0;
        if (lossFrac > 0.0)
        {
            survNats -= 1.65 * lossFrac / Math.Max(0.22, hpR);
        }
        if (pt == "RestSite")
        {
            double healFrac = m.ModNightTerrors ? (1.0 - hpR) : Math.Min(0.30, 1.0 - hpR);
            survNats += 1.4 * healFrac / Math.Max(0.30, hpR) + 0.18;
            if (m.ModNightTerrors) survNats -= 0.06;
        }
        else if (pt == "Treasure")
        {
            survNats += 0.28;
        }
        else if (pt == "Shop")
        {
            survNats += m.Gold >= 220 ? 0.24 : (m.Gold >= 100 ? 0.12 : -0.04);
        }
        else if (pt == "Unknown")
        {
            survNats += m.ModDeadlyEvents ? -0.04 : 0.05;
        }
        else if (pt == "Elite")
        {
            survNats += 0.10;
            if (m.PwinModel >= 0.0 && m.PwinModel < 0.35)
            {
                survNats -= (0.35 - m.PwinModel) * 2.0;
            }
        }

        double badgeDelta = 0.0;
        if (pt == "Elite")
        {
            double pBeat = hpR >= 0.80 ? 0.88 : (hpR >= 0.60 ? 0.76 : (hpR >= 0.45 ? 0.58 : 0.35));
            if (m.PwinModel > 0.05 && m.PwinModel < 0.95) pBeat = 0.5 * pBeat + 0.5 * m.PwinModel;
            badgeDelta += pBeat * Math.Max(0.0, EliteBadgeProbForCount(m.EliteKills + 1) - EliteBadgeProbForCount(m.EliteKills));
            if (m.RelicCount < 25)
            {
                badgeDelta += pBeat * (RelicBadgeProbForCount(m.RelicCount + 1) - RelicBadgeProbForCount(m.RelicCount));
            }
        }
        else if (pt == "Unknown")
        {
            badgeDelta += Math.Max(0.0, UnknownBadgeProbForCount(m.UnknownCount + 1) - UnknownBadgeProbForCount(m.UnknownCount));
        }
        else if (pt == "Treasure")
        {
            if (m.RelicCount < 25)
            {
                badgeDelta += 0.85 * (RelicBadgeProbForCount(m.RelicCount + 1) - RelicBadgeProbForCount(m.RelicCount));
            }
        }

        double bw = Math.Clamp(m.BadgeWeight, 0.0, 5.0);
        double badgeCap = Math.Min(2.2, 1.1 * Math.Max(1.0, bw));
        double badgeNats = Math.Clamp(1.35 * bw * badgeDelta, -badgeCap, badgeCap);
        double priorNats = 0.55 * Math.Log(Math.Clamp(m.ModelProb, 0.01, 1.0));

        return new UtilityBreakdown
        {
            PriorNats = priorNats,
            SurvivalNats = survNats,
            BadgeNats = badgeNats,
            ExpectedBadgeDelta = badgeDelta,
            TotalNats = priorNats + survNats + badgeNats,
            Note = $"pt={pt} lossFrac={lossFrac:0.##} dBadge={badgeDelta:0.###}",
        };
    }

    private static double EliteBadgeProbForCount(int k)
    {
        if (k >= 3) return 0.99;
        return CurveCount01(k / 3.0, 1.25);
    }

    private static double UnknownBadgeProbForCount(int k)
    {
        if (k >= 15) return 0.99;
        return CurveCount01(k / 15.0, 1.25);
    }

    private static double RelicBadgeProbForCount(int k)
    {
        if (k >= 25) return 0.99;
        return CurveCount01(k / 25.0, 1.35);
    }

    public static UtilityBreakdown ScoreRestOption(
        string optionId,
        DailyBadgeSnapshot s,
        double badgeWeight,
        double modelProb,
        int upgradableCount = -1)
    {
        string opt = optionId ?? "";
        double maxHp = Math.Max(1, s.MaxHp);
        double hpR = Clamp01(s.CurHp / maxHp);
        bool nightT = s.HasModifier("NIGHT_TERRORS");
        double priorNats = 0.85 * Math.Log(Math.Clamp(modelProb, 0.01, 1.0));
        double survNats = 0.0;
        double badgeNats = 0.0;
        double badgeDelta = 0.0;
        double bw = Math.Clamp(badgeWeight, 0.0, 5.0);

        if (opt == "HEAL")
        {
            double healFrac = nightT ? (1.0 - hpR) : Math.Min(0.30, 1.0 - hpR);
            if (healFrac <= 0.001 || s.CurHp >= s.MaxHp)
            {
                survNats = -2.0;
            }
            else
            {
                survNats = 2.3 * healFrac / Math.Max(0.28, hpR);
                if (nightT) survNats -= 2.5 * (5.0 / maxHp);
            }
            var s2 = s.Clone();
            s2.RestSiteRoomCount += 1;
            s2.RestSitesWithHealChoice += 1;
            badgeDelta = ExpectedBadgesDelta(s, s2, s.PwinEstimate, s.ProjectedWinTimeSeconds);
        }
        else if (opt == "SMITH")
        {
            survNats = upgradableCount == 0 ? -1.8 : (0.18 + 0.42 * hpR);
        }
        else if (opt == "KINDLE")
        {
            survNats = hpR < 0.65 ? -2.4 : 0.22;
        }

        double badgeCap = Math.Min(0.6, Math.Max(0.25, 0.5 * bw));
        badgeNats = Math.Clamp(bw * 0.6 * badgeDelta, -badgeCap, badgeCap);

        return new UtilityBreakdown
        {
            PriorNats = priorNats,
            SurvivalNats = survNats,
            BadgeNats = badgeNats,
            ExpectedBadgeDelta = badgeDelta,
            TotalNats = priorNats + survNats + badgeNats,
            Note = $"rest={opt} hpR={hpR:0.##}",
        };
    }

    public static double ScoreCardAddOrSkipBadgeNats(DailyBadgeSnapshot s, string? cardId, bool isBasicRarity, bool isCurse, bool isSkip, double badgeWeight)
    {
        if (isSkip) return 0.0;
        var s2 = s.Clone();
        int addCopies = s.HasModifier("HOARDER") ? 3 : 1;
        ApplyCardAdd(s2, cardId ?? "", isBasicRarity, isCurse, addCopies);
        double delta = ExpectedBadgesDelta(s, s2, s.PwinEstimate, s.ProjectedWinTimeSeconds);
        double bw = Math.Clamp(badgeWeight, 0.0, 5.0);
        double cap = Math.Clamp(1.1 * bw, 0.0, 2.0);
        return Math.Clamp(1.25 * bw * delta, -cap, cap);
    }

    public sealed class ShopCandidateInput
    {
        public string EntryKind { get; set; } = "Other";
        public bool AffordableAndStocked { get; set; } = true;
        public int Cost { get; set; }
        public string? CardId { get; set; }
        public bool IsBasicRarity { get; set; }
        public bool IsCurse { get; set; }
        public string? RelicEntryId { get; set; }
        public string? OptionTag { get; set; }
        public double ModelProb { get; set; } = 0.2;
        public double BadgeWeight { get; set; } = 1.0;
    }

    public static UtilityBreakdown ScoreShopCandidate(DailyBadgeSnapshot s, ShopCandidateInput c)
    {
        double priorNats = Math.Log(Math.Clamp(c.ModelProb, 0.01, 1.0));
        if (c.EntryKind == "Proceed")
        {
            return new UtilityBreakdown { PriorNats = priorNats, TotalNats = priorNats, Note = "leave shop" };
        }
        if (c.EntryKind != "None" && !c.AffordableAndStocked)
        {
            return new UtilityBreakdown { PriorNats = -100.0, TotalNats = -100.0, Note = "unaffordable/unstocked/used" };
        }

        var s2 = s.Clone();
        s2.ShopGoldSpent += Math.Max(0, c.Cost);
        s2.Gold = Math.Max(0, s2.Gold - Math.Max(0, c.Cost));
        string ek = c.EntryKind ?? "Other";
        double extraNats = 0.0;
        if (ek == "Relic")
        {
            s2.RelicCount += 1;
            string rid = c.RelicEntryId ?? "";
            if (rid.Contains("FAKE_SNECKO", StringComparison.OrdinalIgnoreCase)) s2.HasFakeSneckoEye = true;
            else if (rid.Contains("SNECKO_EYE", StringComparison.OrdinalIgnoreCase)) s2.HasSneckoEye = true;
        }
        else if (ek == "Card")
        {
            ApplyCardAdd(s2, c.CardId ?? "", c.IsBasicRarity, c.IsCurse, s.HasModifier("HOARDER") ? 3 : 1);
        }
        else if (ek == "Removal")
        {
            s2.DeckCount = Math.Max(0, s2.DeckCount - 1);
            s2.ProjectedDeckCountAtEnd = Math.Max(0, s2.EffectiveProjectedDeckCount - 1);
            extraNats += s.DeckCount > 20 ? 0.2 : 0.05;
        }

        double delta = ExpectedBadgesDelta(s, s2, s.PwinEstimate, s.ProjectedWinTimeSeconds);
        double bw = Math.Clamp(c.BadgeWeight, 0.0, 5.0);
        double cap = Math.Clamp(0.85 * bw, 0.0, 1.5);
        double badgeNats = Math.Clamp(1.05 * bw * delta, -cap, cap);
        double total = priorNats + badgeNats + extraNats;
        return new UtilityBreakdown
        {
            PriorNats = priorNats,
            SurvivalNats = extraNats,
            BadgeNats = badgeNats,
            ExpectedBadgeDelta = delta,
            TotalNats = total,
            Note = $"shop={ek} dBadge={delta:0.###}",
        };
    }

    public static double ScoreRemovalSelectBadgeNats(
        bool isCurse,
        bool isBasicStrike,
        bool isBasicDefend,
        bool isNonBasicDuplicate,
        bool optionExhausted)
    {
        if (optionExhausted) return -6.0;
        if (isCurse) return 0.85;
        if (isBasicStrike) return 0.60;
        if (isBasicDefend) return 0.38;
        if (isNonBasicDuplicate) return 0.42;
        return -0.15;
    }

    public static string FormatInvariant(double v, string fmt = "0.###")
    {
        return v.ToString(fmt, CultureInfo.InvariantCulture);
    }
}
