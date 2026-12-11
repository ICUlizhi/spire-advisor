using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireHost.Driver;

namespace SpireAdvisor.Learning;

public readonly struct CompareBranchOption
{
    public readonly int Row;
    public readonly string ShortLabel;
    public readonly double Prob;
    public readonly int Copies;
    public readonly bool IsSelected;

    public CompareBranchOption(int row, string shortLabel, double prob, int copies, bool isSelected)
    {
        Row = row;
        ShortLabel = shortLabel;
        Prob = prob;
        Copies = copies;
        IsSelected = isSelected;
    }
}

public readonly struct LearningExplanation
{
    public readonly string CompactHeadline;
    public readonly string Intent;
    public readonly string Build;
    public readonly string Prompt;
    public readonly bool HasDeepExplain;
    public readonly double ExplainMs;
    public readonly int ActiveAltRow;
    public readonly IReadOnlyList<CompareBranchOption> CompareBranches;

    public LearningExplanation(
        string compactHeadline,
        string intent,
        string build,
        string prompt,
        bool hasDeepExplain,
        double explainMs,
        int activeAltRow,
        IReadOnlyList<CompareBranchOption> compareBranches)
    {
        CompactHeadline = compactHeadline;
        Intent = intent;
        Build = build;
        Prompt = prompt;
        HasDeepExplain = hasDeepExplain;
        ExplainMs = explainMs;
        ActiveAltRow = activeAltRow;
        CompareBranches = compareBranches;
    }
}

public sealed class StepReviewEntry
{
    public int Floor;
    public int Turn;
    public string KindLabel = "";
    public string Grade = "top";
    public string GradeBadge = "";
    public bool Agreed;
    public bool IsKeyDivergence;
    public bool Stochastic;
    public string HumanLabel = "";
    public string TopLabel = "";
    public int HumanRank;
    public double HumanProb;
    public double TopProb;
    public double HumanDeltaLogit;
    public double PrevPwin;
    public double CurPwin;
    public double DeltaPwin;
    public double DeltaValue;
    public double DeltaQ10;
    public double DeltaCollapse;
    public double? DeltaHpPred;
    public string SummaryLine = "";
    public string DetailText = "";
    public string DecisionPrompt = "";
}

public readonly struct RunReviewStats
{
    public readonly int TotalSteps;
    public readonly int TopMatches;
    public readonly int BookLines;
    public readonly int KeyDivergences;
    public readonly int Blunders;
    public readonly double DeterministicDeltaPwin;

    public RunReviewStats(int totalSteps, int topMatches, int bookLines, int keyDivergences, int blunders, double deterministicDeltaPwin)
    {
        TotalSteps = totalSteps;
        TopMatches = topMatches;
        BookLines = bookLines;
        KeyDivergences = keyDivergences;
        Blunders = blunders;
        DeterministicDeltaPwin = deterministicDeltaPwin;
    }

    public string Format(bool zh)
    {
        if (TotalSteps <= 0)
        {
            return zh ? "本局统计：尚无出手记录" : "Run accuracy: no moves recorded yet";
        }
        double acc = (TopMatches + BookLines) * 100.0 / TotalSteps;
        return zh
            ? $"本局统计：{TotalSteps}步｜一致率 {acc:0}%（★{TopMatches} + ◎{BookLines}）｜关键分歧 {KeyDivergences}（失误 {Blunders}）｜确定性净胜率 {DeterministicDeltaPwin * 100:+0.0;-0.0;0.0}%"
            : $"Run accuracy: {acc:0}% over {TotalSteps} moves (★{TopMatches} + ◎{BookLines}) | {KeyDivergences} divergences ({Blunders} blunders) | det ΔPWin {DeterministicDeltaPwin * 100:+0.0;-0.0;0.0}%";
    }
}

public static class LearningCoach
{
    private sealed class ArchetypeRule
    {
        public readonly string Name;
        public readonly string Next;
        public readonly string[] Setup;
        public readonly string[] Payoff;

        public ArchetypeRule(string name, string next, string[] setup, string[] payoff)
        {
            Name = name;
            Next = next;
            Setup = setup;
            Payoff = payoff;
        }
    }

    private static readonly ArchetypeRule[] Rules =
    {
        new("小刀", "精准/幻影刀刃等增伤与稳定产刀",
            new[] { "BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "BLADE_OF_INK", "BLADE_SYMPHONY", "HIDDEN_DAGGERS", "STORM_OF_STEEL", "UP_MY_SLEEVE", "LEADING_STRIKE" },
            new[] { "ACCURACY", "PHANTOM_BLADES", "KNIFE_TRAP", "FAN_OF_KNIVES" }),
        new("毒", "加速触发、毒雾叠层与存活窗口",
            new[] { "DEADLY_POISON", "POISONED_STAB", "BOUNCING_FLASK", "NOXIOUS_FUMES", "HAZE", "ENVENOM", "CORROSIVE_WAVE", "BUBBLE_BUBBLE", "SNAKEBITE" },
            new[] { "ACCELERANT", "OUTBREAK", "MIRAGE", "CATALYST" }),
        new("消耗", "消耗频率与黑暗之拥/无惧疼痛等触发收益",
            new[] { "BURNING_PACT", "CORRUPTION", "TRUE_GRIT", "SECOND_WIND", "HAVOC", "FIEND_FIRE", "STOKE", "CINDER" },
            new[] { "DARK_EMBRACE", "FEEL_NO_PAIN", "DRUM_OF_BATTLE", "FORGOTTEN_RITUAL", "ASHEN_STRIKE", "MIDNIGHT", "PACTS_END" }),
        new("力量多段", "力量来源与多段/力量加成攻击的协同",
            new[] { "DEMON_FORM", "INFLAME", "DOMINATE", "RUPTURE", "BRAND" },
            new[] { "HEAVY_BLADE", "THRASH", "TWIN_STRIKE", "FIGHT_ME", "PUMMEL", "WHIRLWIND", "RAMPAGE", "STAMPEDE" }),
        new("充能球", "产球、激发与多球种类收益；集中只是支持属性",
            new[] { "ZAP", "COLD_SNAP", "BALL_LIGHTNING", "DARKNESS", "GLACIER", "CAPACITOR", "CHAOS", "CONSUMING_SHADOW", "MODDED" },
            new[] { "DUALCAST", "MULTI_CAST", "QUADCAST", "SHATTER", "LOOP", "BARRAGE", "COMPILE_DRIVER", "SYNCHRONIZE" }),
        new("弃牌", "主动弃牌与 reflex/工具箱/暗影步等弃牌收益",
            new[] { "PREPARED", "ACROBATICS", "CALCULATED_GAMBLE", "DAGGER_THROW", "SURVIVOR", "HIDDEN_DAGGERS", "STORM_OF_STEEL" },
            new[] { "REFLEX", "TACTICIAN", "TOOLS_OF_THE_TRADE", "SHADOW_STEP", "AFTERIMAGE" }),
        new("末日", "叠末日与终末之日/时间到/裹尸布等兑现方式",
            new[] { "BLIGHT_STRIKE", "DEATHBRINGER", "COUNTDOWN", "NO_ESCAPE", "OBLIVION", "REAPER_FORM", "SCOURGE", "NEGATIVE_PULSE" },
            new[] { "END_OF_DAYS", "TIMES_UP", "SHROUD", "DEATHS_DOOR" }),
        new("Osty 召唤", "召唤/维持 Osty 与 Osty 攻击、献祭等兑现组件",
            new[] { "AFTERLIFE", "BODYGUARD", "CLEANSE", "DIRGE", "INVOKE", "LEGION_OF_BONE", "PULL_AGGRO", "REANIMATE", "SPUR" },
            new[] { "FETCH", "FLATTEN", "POKE", "RATTLE", "SIC_EM", "SQUEEZE", "UNLEASH", "BONE_SHARDS", "PROTECTOR" }),
        new("灵魂虚空", "灵魂生成与吞噬生命/虚空重现/灵魂风暴等收益",
            new[] { "SEVERANCE", "DIRGE" },
            new[] { "DEVOUR_LIFE", "EIDOLON", "SOUL_STORM", "SPIRIT_OF_ASH" }),
        new("旋律", "旋律获取与终奏/旋律射击/动机等旋律收益",
            new[] { "WAH_BLAST", "WAH_KI", "CHO_LIMBS", "CHO_BARBS", "CHO_CHORUS", "CHO_FIRM", "CHO_KI", "CHO_READY", "KI_CHANT", "KI_REST" },
            new[] { "CODA", "MELODIC_SHOT", "RHYTHM_STRIKE", "STEADY_CADENCE", "LOST_LUTE", "MOTIF", "HARMONIC_SHIELD" }),
        new("锻造君主剑", "锻造次数与召回/征服者/剑圣等君主剑兑现",
            new[] { "BEAT_INTO_SHAPE", "BIG_BANG", "BULWARK", "CONQUEROR", "FURNACE", "HAMMER_TIME", "REFINE_BLADE", "SEEKING_EDGE", "SPOILS_OF_BATTLE", "THE_SMITH", "WROUGHT_IN_WAR" },
            new[] { "SUMMON_FORTH", "CONQUEROR", "PARRY", "SWORD_SAGE" }),
        new("造牌成长", "造牌来源与军械库/创造支柱/超质量等造牌收益",
            new[] { "SUMMON_FORTH" },
            new[] { "ARSENAL", "PILLAR_OF_CREATION", "SUPERMASSIVE" }),
    };

    public static LearningExplanation Create(
        Decision d,
        IReadOnlyList<string> labels,
        JsonObject reply,
        JsonObject? explainReply = null)
    {
        bool zh = Labels.Chinese;
        JsonArray actions = reply["actions"] as JsonArray ?? new JsonArray();
        JsonObject? pdist = reply["policy_dist"] as JsonObject;
        int topRow = pdist != null ? ReadInt(pdist["top1_row"], -1) : -1;
        if (topRow < 0) topRow = ReadInt(actions.FirstOrDefault()?["row"], -1);
        int secondRow = pdist != null ? ReadInt(pdist["top2_row"], -1) : -1;
        if (secondRow < 0 && actions.Count > 1) secondRow = ReadInt(actions[1]?["row"], -1);
        LegalAction? top = topRow >= 0 && topRow < d.Actions.Count ? d.Actions[topRow] : null;
        LegalAction? second = secondRow >= 0 && secondRow < d.Actions.Count ? d.Actions[secondRow] : null;
        int topCopies = pdist != null ? Math.Max(1, ReadInt(pdist["top1_copies"], 1)) : 1;
        int secondCopies = pdist != null ? Math.Max(1, ReadInt(pdist["top2_copies"], 1)) : 1;
        string topLabel = LabelFor(topRow, labels, zh ? "等待推荐" : "Waiting")
            + (topCopies > 1 ? (zh ? $"(同牌{topCopies}张)" : $" (x{topCopies})") : "");
        string secondLabel = secondRow >= 0
            ? LabelFor(secondRow, labels, "?") + (secondCopies > 1 ? (zh ? $"(同牌{secondCopies}张)" : $" (x{secondCopies})") : "")
            : "";
        double topProb = pdist != null && pdist["top1_prob"] != null
            ? ReadDouble(pdist["top1_prob"])
            : ReadDouble(actions.FirstOrDefault()?["prob"]);
        double secondProb = pdist != null && pdist["top2_prob"] != null
            ? ReadDouble(pdist["top2_prob"])
            : (actions.Count > 1 ? ReadDouble(actions[1]?["prob"]) : 0);

        PolicyAnalysis policy = PolicyAnalysis.Create(d, labels, reply);
        JsonObject? facts = reply["tactical_facts"] as JsonObject;
        bool hasDeep = explainReply != null && explainReply["ok"]?.GetValue<bool>() == true;
        double explainMs = hasDeep ? ReadDouble(explainReply!["explain_ms"]) : 0.0;

        // ---- 1. Compact 1-line headline (shown in collapsed Learning bar) ----
        StringBuilder compact = new StringBuilder();
        compact.Append(zh ? "首选 " : "Top ").Append(topLabel).Append($" {topProb * 100:0}%");
        if (second != null)
        {
            compact.Append(zh ? "｜次 " : " | #2 ").Append(secondLabel).Append($" {secondProb * 100:0}%");
        }
        compact.Append('\n');
        string? synthHead = hasDeep
            ? (explainReply!["synthesis"] as JsonObject)?[zh ? "headline_zh" : "headline_en"]?.GetValue<string>()
            : null;
        if (!string.IsNullOrWhiteSpace(synthHead))
        {
            compact.Append(synthHead);
        }
        else
        {
            compact.Append(zh ? $"【{policy.ConvictionTag}】" : $"[{policy.ConvictionTag}]");
            if (!string.IsNullOrEmpty(policy.RiskTag))
            {
                compact.Append(zh ? $"｜{policy.RiskTag} {policy.Sparkline}" : $" | {policy.RiskTag} {policy.Sparkline}");
            }
            double? pwinC = ReadNullableDouble(reply["pwin"]);
            if (pwinC.HasValue)
            {
                compact.Append(zh ? $"｜胜率 {pwinC.Value * 100:0.0}%" : $" | PWin {pwinC.Value * 100:0.0}%");
            }
        }

        // ---- 2. High-Level Intent & Probability Distributions (Tab 1) ----
        StringBuilder intent = new StringBuilder();
        intent.Append(zh ? "首选 " : "Top: ").Append(topLabel).Append($" ({topProb * 100:0.0}%)");
        if (second != null)
        {
            intent.Append(zh ? "  vs  次选 " : "  vs  #2 ").Append(secondLabel).Append($" ({secondProb * 100:0.0}%)");
        }
        intent.AppendLine();
        if (!string.IsNullOrEmpty(policy.Summary)) intent.AppendLine(policy.Summary);
        if (!string.IsNullOrEmpty(policy.ValueDistSummary)) intent.AppendLine(policy.ValueDistSummary);

        double? pwin = ReadNullableDouble(reply["pwin"]);
        double? hp = ReadNullableDouble(reply["hp_pred"]);
        double? value = ReadNullableDouble(reply["value"]);
        double? floors = ReadNullableDouble(reply["floors_pred"]);
        if (pwin.HasValue || hp.HasValue || value.HasValue || floors.HasValue)
        {
            var mParts = new List<string>();
            if (pwin.HasValue) mParts.Add(zh ? $"胜率 {pwin.Value * 100:0.0}%" : $"PWin {pwin.Value * 100:0.0}%");
            if (value.HasValue) mParts.Add($"V {value.Value:+0.000;-0.000;0.000}");
            if (hp.HasValue) mParts.Add(zh ? $"预计战后HP {hp.Value * 100:0}%" : $"Post-HP {hp.Value * 100:0}%");
            if (floors.HasValue) mParts.Add(zh ? $"余 {floors.Value:0.0} 层" : $"{floors.Value:0.0} fl left");
            intent.AppendLine((zh ? "标量估值：" : "Scalars: ") + string.Join(" · ", mParts));
        }

        // Real Batched Counterfactual Table (Macro screens)
        string cfBlock = FormatCounterfactuals(explainReply, labels, zh);
        if (cfBlock.Length > 0)
        {
            intent.AppendLine();
            intent.AppendLine(cfBlock);
        }

        // Real Batched Causal Ablation Drivers + Last-Layer Attention
        string causalBlock = FormatCausalAndAttention(explainReply, labels, zh);
        if (causalBlock.Length > 0)
        {
            intent.AppendLine();
            intent.AppendLine(causalBlock);
        }

        // Ground-Truth OBS Tactical & Route Facts (TURN / FOE / FORECAST / PileForecast / ROUTE / REST)
        string factsBlock = FormatTacticalFacts(d, facts, labels, top, zh);
        if (factsBlock.Length > 0)
        {
            intent.AppendLine();
            intent.AppendLine(factsBlock);
        }

        // ---- 3. Build, Deck Curve, Brick Odds & Archetype Diagnostics (Tab 3) ----
        string build = BuildDiagnostics(d.Episode?.Run, d, facts, top, second, labels, zh);

        // ---- 4. Interactive Alternative Branch Picker ("Why Not My Line?") ----
        int activeAltRow = hasDeep ? ReadInt(explainReply!["alt_row"], -1) : -1;
        if (activeAltRow < 0) activeAltRow = policy.AlternativeRow >= 0 ? policy.AlternativeRow : secondRow;
        var compareBranches = new List<CompareBranchOption>();
        if (pdist?["distinct_branches"] is JsonArray dbs && dbs.Count > 1)
        {
            foreach (JsonNode? dn in dbs.Skip(1).Take(4))
            {
                if (dn is not JsonObject dbo) continue;
                int brow = ReadInt(dbo["row"], -1);
                if (brow < 0 || brow == topRow) continue;
                double bp = ReadDouble(dbo["prob"]);
                int bc = Math.Max(1, ReadInt(dbo["copies"], 1));
                string rawLbl = LabelFor(brow, labels, $"#{brow}");
                string shortLbl = ShortenBranchLabel(rawLbl, 14);
                compareBranches.Add(new CompareBranchOption(brow, shortLbl, bp, bc, brow == activeAltRow));
            }
        }
        else if (secondRow >= 0 && secondRow != topRow)
        {
            compareBranches.Add(new CompareBranchOption(
                secondRow,
                ShortenBranchLabel(LabelFor(secondRow, labels, $"#{secondRow}"), 14),
                secondProb,
                secondCopies,
                secondRow == activeAltRow));
        }

        // ---- 5. Ultra-Grounded LLM Prompt (Zero Hallucination) ----
        string prompt = BuildPrompt(d, labels, reply, explainReply, policy, facts, build);
        return new LearningExplanation(compact.ToString(), intent.ToString().TrimEnd(), build.TrimEnd(), prompt, hasDeep, explainMs, activeAltRow, compareBranches);
    }

    private static string ShortenBranchLabel(string raw, int maxLen)
    {
        string s = raw.Trim();
        foreach (string prefix in new[] { "打出 ", "Play ", "选牌 ", "Take ", "购买 ", "Buy ", "选择 ", "Pick ", "拿取 ", "前往 ", "路线 ", "Go " })
        {
            if (s.StartsWith(prefix, StringComparison.Ordinal))
            {
                s = s.Substring(prefix.Length).Trim();
                break;
            }
        }
        return s.Length > maxLen ? s.Substring(0, maxLen - 1) + "…" : s;
    }

    public static string BuildRunReviewMarkdown(RunReviewStats stats, IReadOnlyList<StepReviewEntry> keyDivergences, string runTag, bool zh)
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine(zh ? $"# SpireAdvisor 高阶复盘报告 ({runTag})" : $"# SpireAdvisor Grandmaster Run Review ({runTag})");
        sb.AppendLine();
        sb.AppendLine(stats.Format(zh));
        sb.AppendLine();
        if (keyDivergences.Count == 0)
        {
            sb.AppendLine(zh ? "本局暂无重大分歧，发挥非常稳健。" : "No key divergences recorded in this run.");
            return sb.ToString();
        }
        var worst = keyDivergences.OrderBy(d => d.Stochastic ? 0.0 : d.DeltaPwin).ThenBy(d => d.HumanDeltaLogit).First();
        sb.AppendLine(zh ? "## 本局最大失误 / 分歧" : "## Biggest Divergence");
        sb.AppendLine(worst.DetailText);
        sb.AppendLine();
        sb.AppendLine(zh ? $"## 全部关键分歧（共 {keyDivergences.Count} 处）" : $"## All Key Divergences ({keyDivergences.Count})");
        for (int i = 0; i < keyDivergences.Count; i++)
        {
            StepReviewEntry e = keyDivergences[i];
            sb.AppendLine($"### {i + 1}. {e.SummaryLine}");
            sb.AppendLine(e.DetailText);
            sb.AppendLine();
        }
        return sb.ToString().TrimEnd() + "\n";
    }

    public static StepReviewEntry? CreateStepReview(
        JsonObject? stepRev,
        IReadOnlyList<string> prevLabels,
        string prevDecisionPrompt)
    {
        if (stepRev == null) return null;
        bool zh = Labels.Chinese;
        int prevAct = ReadInt(stepRev["prev_action"], -1);
        int prevTop = ReadInt(stepRev["prev_top_row"], -1);
        if (prevAct < 0 || prevTop < 0) return null;

        string grade = stepRev["grade"]?.GetValue<string>() ?? "book";
        bool agreed = stepRev["agreed"]?.GetValue<bool>() == true;
        bool isKey = stepRev["is_key_divergence"]?.GetValue<bool>() == true;
        bool stoch = stepRev["stochastic_transition"]?.GetValue<bool>() == true;
        int floor = ReadInt(stepRev["prev_floor"], 0);
        int turn = ReadInt(stepRev["prev_turn"], 0);
        int rank = ReadInt(stepRev["human_rank"], 1);
        double hProb = ReadDouble(stepRev["human_prob"]);
        double tProb = ReadDouble(stepRev["top_prob"]);
        double hDz = ReadDouble(stepRev["human_delta_logit"]);
        double prevPw = ReadDouble(stepRev["prev_pwin"]);
        double curPw = ReadDouble(stepRev["cur_pwin"]);
        double dPw = ReadDouble(stepRev["delta_pwin"]);
        double dVal = ReadDouble(stepRev["delta_value"]);
        double dQ10 = ReadDouble(stepRev["delta_q10"]);
        double dCol = ReadDouble(stepRev["delta_p_collapse"]);
        double? dHp = ReadNullableDouble(stepRev["delta_hp_pred"]);
        string kindRaw = stepRev["prev_kind"]?.GetValue<string>() ?? "";

        string hLabel = LabelFor(prevAct, prevLabels, $"#{prevAct}");
        string tLabel = LabelFor(prevTop, prevLabels, $"#{prevTop}");
        string badge = grade switch
        {
            "top" => zh ? "★ 顶级一致" : "★ Top Match",
            "book" => zh ? "◎ 等价分支" : "◎ Book Line",
            "inaccuracy" => zh ? "△ 轻微次优" : "△ Inaccuracy",
            "mistake" => zh ? "▲ 明显分歧" : "▲ Mistake",
            "blunder" => zh ? "⚠ 重大失误" : "⚠ Blunder",
            _ => grade,
        };

        string where = turn > 0
            ? (zh ? $"F{floor} T{turn}" : $"F{floor} T{turn}")
            : $"F{floor} {kindRaw}";
        string stochTag = stoch ? (zh ? "（含抽牌/随机过渡）" : " (stochastic)") : (zh ? "（确定性过渡）" : " (deterministic)");

        string summaryLine = agreed
            ? (zh ? $"{badge}｜{where}【{hLabel}】({hProb * 100:0}%) 胜率 {dPw * 100:+0.0;-0.0;0.0}%"
                  : $"{badge} | {where} [{hLabel}] ({hProb * 100:0}%) PWin {dPw * 100:+0.0;-0.0;0.0}%")
            : (zh ? $"{badge}｜{where} 选【{hLabel}】(#{rank},{hProb * 100:0}%) vs 首选【{tLabel}】({tProb * 100:0}%)｜胜率 {dPw * 100:+0.0;-0.0;0.0}%"
                  : $"{badge} | {where} chose [{hLabel}] (#{rank},{hProb * 100:0}%) vs Top [{tLabel}] ({tProb * 100:0}%) | PWin {dPw * 100:+0.0;-0.0;0.0}%");

        StringBuilder detail = new StringBuilder();
        detail.AppendLine($"{badge} · {where} {stochTag}");
        detail.AppendLine(zh
            ? $"你的选择：【{hLabel}】（策略第 #{rank}，概率 {hProb * 100:0.0}%，Δlogit {hDz:+0.00;-0.00;0.00}）"
            : $"Your move: [{hLabel}] (rank #{rank}, prob {hProb * 100:0.0}%, Δlogit {hDz:+0.00;-0.00;0.00})");
        if (!agreed)
        {
            detail.AppendLine(zh
                ? $"模型首选：【{tLabel}】（概率 {tProb * 100:0.0}%）"
                : $"AI Top-1:  [{tLabel}] (prob {tProb * 100:0.0}%)");
        }
        detail.Append(zh
            ? $"实测估值变化：胜率 {prevPw * 100:0.0}% → {curPw * 100:0.0}% ({dPw * 100:+0.0;-0.0;0.0}%)｜V {dVal:+0.000;-0.000;0.000}｜下限q10 {dQ10:+0.00;-0.00;0.00}"
            : $"Realized shift: PWin {prevPw * 100:0.0}% -> {curPw * 100:0.0}% ({dPw * 100:+0.0;-0.0;0.0}%) | V {dVal:+0.000;-0.000;0.000} | q10 {dQ10:+0.00;-0.00;0.00}");
        if (Math.Abs(dCol) >= 0.01)
        {
            detail.Append(zh ? $"｜崩盘尾 {dCol * 100:+0.0;-0.0;0.0}%" : $" | collapse {dCol * 100:+0.0;-0.0;0.0}%");
        }
        if (dHp.HasValue)
        {
            detail.Append(zh ? $"｜预计战后HP {dHp.Value * 100:+0.0;-0.0;0.0}%" : $" | post-HP {dHp.Value * 100:+0.0;-0.0;0.0}%");
        }

        return new StepReviewEntry
        {
            Floor = floor,
            Turn = turn,
            KindLabel = kindRaw,
            Grade = grade,
            GradeBadge = badge,
            Agreed = agreed,
            IsKeyDivergence = isKey,
            Stochastic = stoch,
            HumanLabel = hLabel,
            TopLabel = tLabel,
            HumanRank = rank,
            HumanProb = hProb,
            TopProb = tProb,
            HumanDeltaLogit = hDz,
            PrevPwin = prevPw,
            CurPwin = curPw,
            DeltaPwin = dPw,
            DeltaValue = dVal,
            DeltaQ10 = dQ10,
            DeltaCollapse = dCol,
            DeltaHpPred = dHp,
            SummaryLine = summaryLine,
            DetailText = detail.ToString(),
            DecisionPrompt = prevDecisionPrompt,
        };
    }

    public static string BuildDivergencePrompt(StepReviewEntry review)
    {
        bool zh = Labels.Chinese;
        StringBuilder sb = new StringBuilder();
        sb.AppendLine(zh
            ? "【复盘模式：请重点复盘下面这次玩家与 SpireNet 模型的分歧】"
            : "[POST-MOVE REVIEW: Analyze this divergence between the player and SpireNet]");
        sb.AppendLine(review.DetailText);
        sb.AppendLine(zh
            ? $"请直接回答：1) 玩家选择【{review.HumanLabel}】相比模型首选【{review.TopLabel}】的核心漏洞或隐含代价是什么（为什么 Δlogit={review.HumanDeltaLogit:0.00}、胜率变化 {review.DeltaPwin * 100:+0.0;-0.0;0.0}%）？2) 什么局面下玩家的选择反而是对的？3) 提炼一条高阶玩家可直接记住的通用判据。"
            : $"Answer directly: 1) What concrete flaw or hidden cost separates [{review.HumanLabel}] from [{review.TopLabel}]? 2) Under what condition would the player's line be superior? 3) Give one reusable grandmaster heuristic.");
        if (!string.IsNullOrEmpty(review.DecisionPrompt))
        {
            sb.AppendLine();
            sb.AppendLine("=== Original Decision State & Distributions ===");
            sb.AppendLine(review.DecisionPrompt);
        }
        return sb.ToString();
    }

    private static string FormatCounterfactuals(JsonObject? explainReply, IReadOnlyList<string> labels, bool zh)
    {
        if (explainReply?["counterfactuals"] is not JsonArray cfs || cfs.Count < 2) return "";
        StringBuilder sb = new StringBuilder();
        sb.AppendLine(zh ? "▸ 反事实净值对比（单批前向精算各选项后效）：" : "▸ Counterfactual Post-Choice EV (batched forward):");
        foreach (JsonNode? n in cfs.Take(5))
        {
            if (n is not JsonObject c) continue;
            int row = ReadInt(c["row"], -1);
            string kind = c["kind"]?.GetValue<string>() ?? "";
            // Use exact C# localized label when 1-to-1 with an action row (preserve simulated card detail for rest_smith & shop_remove)
            string cfRawName = c["name"]?.GetValue<string>() ?? "?";
            string name = (row >= 0 && row < labels.Count && kind != "rest_smith")
                ? (kind == "shop_remove" && cfRawName.StartsWith("Remove ", StringComparison.Ordinal)
                    ? $"{labels[row]} ({cfRawName})"
                    : labels[row])
                : cfRawName;
            double pol = ReadDouble(c["policy_prob"]);
            double cfPw = ReadDouble(c["cf_pwin"]);
            double dPw = ReadDouble(c["delta_pwin_vs_base"]);
            double dQ10 = ReadDouble(c["delta_q10_vs_base"]);
            double cfFl = ReadDouble(c["cf_floors"]);
            bool isBase = c["is_baseline"]?.GetValue<bool>() == true;
            double? eff100g = ReadNullableDouble(c["pwin_per_100g"]);
            string gStr = eff100g.HasValue ? $" ({eff100g.Value:+0.0;-0.0;0.0}%/100G)" : "";
            if (zh)
            {
                string delta = isBase ? "基准" : $"胜率 {dPw * 100:+0.0;-0.0;0.0}% · 下限q10 {dQ10:+0.00;-0.00;0.00}{gStr}";
                sb.AppendLine($"  • {name} (策略{pol * 100:0}%) → {cfPw * 100:0.0}% [{delta}] · 余{cfFl:0.0}层");
            }
            else
            {
                double cfQ10 = ReadDouble(c["cf_q10"]);
                string delta = isBase ? "base" : $"ΔPWin {dPw * 100:+0.0;-0.0;0.0}%, q10={cfQ10:+0.00;-0.00;0.00} (Δq10 {dQ10:+0.00;-0.00;0.00}){gStr}";
                sb.AppendLine($"  • {name} (pol {pol * 100:0.0}%) -> CF_PWin {cfPw * 100:0.0}% [{delta}] · {cfFl:0.0} fl");
            }
        }
        return sb.ToString().TrimEnd();
    }

    private static string FormatCausalAndAttention(JsonObject? explainReply, IReadOnlyList<string> labels, bool zh)
    {
        if (explainReply == null) return "";
        StringBuilder sb = new StringBuilder();
        int topRow = ReadInt(explainReply["top_row"], -1);
        int altRow = ReadInt(explainReply["alt_row"], -1);
        string pairTag = (topRow >= 0 && altRow >= 0 && topRow < labels.Count && altRow < labels.Count)
            ? (zh ? $"（{labels[topRow]} vs {labels[altRow]}）" : $" ({labels[topRow]} vs {labels[altRow]})")
            : "";

        if (explainReply["causal_drivers"] is JsonArray drivers && drivers.Count > 0)
        {
            var sig = new List<JsonObject>();
            foreach (JsonNode? n in drivers)
            {
                if (n is not JsonObject d) continue;
                double dm = ReadDouble(d["delta_margin"]);
                bool fl = d["flipped"]?.GetValue<bool>() == true;
                if (fl || Math.Abs(dm) >= 0.10) sig.Add(d);
            }
            if (sig.Count > 0)
            {
                sb.AppendLine(zh ? $"▸ 因果屏蔽归因{pairTag}：" : $"▸ Causal Ablation{pairTag} (how removing each factor shifts Top1-vs-Alt logit margin):");
                foreach (JsonObject d in sig.Take(4))
                {
                    string group = d["group"]?.GetValue<string>() ?? "";
                    string pmode = d["probe_mode"]?.GetValue<string>() ?? "";
                    string lbl = zh ? (d["label_zh"]?.GetValue<string>() ?? "?") : (d["label_en"]?.GetValue<string>() ?? "?");
                    double dm = ReadDouble(d["delta_margin"]);
                    bool fl = d["flipped"]?.GetValue<bool>() == true;
                    double dpw = ReadDouble(d["delta_pwin"]);
                    if (zh)
                    {
                        string role = DescribeCausalZh(group, pmode, dm, fl);
                        sb.AppendLine($"  • {lbl}：{role} (Δz {dm:+0.00;-0.00;0.00}, 变动后Δ胜率 {dpw * 100:+0.0;-0.0;0.0}%)");
                    }
                    else
                    {
                        string role = DescribeCausalEn(group, pmode, dm, fl);
                        sb.AppendLine($"  • {lbl}: {role} (Δmargin={dm:+0.00;-0.00;0.00}, ΔPWin={dpw * 100:+0.0;-0.0;0.0}%)");
                    }
                }
            }
        }

        if (explainReply["action_attention"] is JsonArray actAttn && actAttn.Count > 0)
        {
            var aParts = new List<string>();
            foreach (JsonNode? n in actAttn.Take(4))
            {
                if (n is not JsonObject a) continue;
                bool isContrast = string.Equals(a["mode"]?.GetValue<string>(), "contrastive", StringComparison.Ordinal);
                double? dlt = ReadNullableDouble(a["delta"]);
                string wStr = isContrast && dlt.HasValue
                    ? $"+{dlt.Value * 100:0.0}%"
                    : $"{ReadDouble(a["weight"]) * 100:0}%";
                aParts.Add($"{a["kind"]?.GetValue<string>()}:{a["name"]?.GetValue<string>()}({wStr})");
            }
            if (aParts.Count > 0)
            {
                sb.AppendLine((zh ? "▸ 首选动作定向关注：" : "▸ Top-1 specific attention: ") + string.Join(" · ", aParts));
            }
        }

        if (explainReply["attention_top"] is JsonArray attn && attn.Count > 0)
        {
            var parts = new List<string>();
            foreach (JsonNode? n in attn.Take(4))
            {
                if (n is not JsonObject a) continue;
                parts.Add($"{a["kind"]?.GetValue<string>()}:{a["name"]?.GetValue<string>()}({ReadDouble(a["weight"]) * 100:0}%)");
            }
            if (parts.Count > 0)
            {
                sb.AppendLine((zh ? "▸ 全局估值注意力焦点：" : "▸ Global valuation attention: ") + string.Join(" · ", parts));
            }
        }
        return sb.ToString().TrimEnd();
    }

    private static string DescribeCausalZh(string group, string probeMode, double dm, bool flipped)
    {
        if (flipped)
        {
            return group switch
            {
                "block_pressure" => "【满盾无伤即翻转选次选】纯粹为了化解本回合承伤缺口",
                "energy_bottleneck" => "【多1费即翻转选次选】受限于当前费用瓶颈的节奏妥协",
                "hp_budget" => "【满血即翻转选次选】主要由当前低血量生存压力驱动",
                "gold_budget" => probeMode == "gold_zero"
                    ? "【清零金币即翻转选次选】纯粹为了兑现当前金币储量（如进商店消费）"
                    : "【金币充裕(+300G)即翻转选次选】受限于当前金币紧缺的保守取舍",
                "deck_core" => "【去核心牌即翻转选次选】强依赖现有流派组件协同",
                "orbs" => "【清空充能球即翻转选次选】强依赖当前充能球队列与激发收益",
                _ => "【屏蔽即翻转选次选】决定首选胜出的核心依据",
            };
        }
        if (dm > 0)
        {
            return group switch
            {
                "block_pressure" => $"本回合防伤压力支撑首选（满盾无伤时首选优势缩小 {dm:0.00}）",
                "energy_bottleneck" => $"当前费用紧张支撑首选（多1费时首选优势缩小 {dm:0.00}）",
                "hp_budget" => $"低血线支撑首选（满血时首选优势缩小 {dm:0.00}）",
                "gold_budget" => probeMode == "gold_zero"
                    ? $"高金币储量支撑首选（清零金币时首选优势缩小 {dm:0.00}）"
                    : $"当前金币偏紧支撑首选（+300G时首选优势缩小 {dm:0.00}）",
                "deck_core" => $"现有牌组协同支撑首选（去核心牌后优势缩小 {dm:0.00}）",
                _ => $"支撑首选（屏蔽后优势缩小 {dm:0.00}）",
            };
        }
        return group switch
        {
            "block_pressure" => $"本回合承伤压力其实拉向次选（满盾时首选优势反扩 {-dm:0.00}，首选顶着承伤压力仍胜出）",
            "energy_bottleneck" => $"并非因缺费妥协（多1费时首选优势反而再扩 {-dm:0.00}）",
            "hp_budget" => $"低血线其实拉向次选（满血时首选优势再扩 {-dm:0.00}，但首选硬顶血线压力仍胜出）",
            "gold_budget" => probeMode == "gold_zero"
                ? $"并非为了花钱（清零金币后首选优势反扩 {-dm:0.00}）"
                : $"并非因为缺钱妥协（+300G后首选优势反而再扩 {-dm:0.00}）",
            "deck_core" => $"偏泛用/独立价值（去现有核心牌后首选优势反扩 {-dm:0.00}，并非依赖现有流派）",
            _ => $"拉向次选（屏蔽后首选优势反扩 {-dm:0.00}，但被首选硬压过）",
        };
    }

    private static string DescribeCausalEn(string group, string probeMode, double dm, bool flipped)
    {
        if (flipped)
        {
            return group switch
            {
                "block_pressure" => "[WITH FULL BLOCK, FLIPS TO ALT] driven purely by this turn's incoming damage deficit",
                "energy_bottleneck" => "[WITH +1 ENERGY, FLIPS TO ALT] energy-constrained tempo compromise",
                "hp_budget" => "[AT FULL HP, FLIPS TO ALT] driven by current low-HP survival pressure",
                "gold_budget" => probeMode == "gold_zero"
                    ? "[AT 0 GOLD, FLIPS TO ALT] driven by current gold pile (e.g., routing to convert gold)"
                    : "[WITH +300 GOLD, FLIPS TO ALT] driven by current gold scarcity",
                "deck_core" => "[WITHOUT DECK CORE, FLIPS TO ALT] synergy-driven by existing non-basic deck cards",
                "orbs" => "[WITHOUT ORBS, FLIPS TO ALT] driven by active orb queue / evoke payoffs",
                _ => "[REMOVING THIS FLIPS TOP1 TO ALT] decisive driver supporting Top1",
            };
        }
        if (dm > 0)
        {
            return group switch
            {
                "block_pressure" => $"this-turn damage deficit supports Top1 (at full block, Top1 margin shrinks by {dm:0.00})",
                "energy_bottleneck" => $"tight energy budget supports Top1 (with +1E, Top1 margin shrinks by {dm:0.00})",
                "hp_budget" => $"low-HP pressure supports Top1 (at full HP, Top1 margin shrinks by {dm:0.00})",
                "gold_budget" => probeMode == "gold_zero"
                    ? $"current gold pile supports Top1 (at 0G, Top1 margin shrinks by {dm:0.00})"
                    : $"tight gold budget supports Top1 (with +300G, Top1 margin shrinks by {dm:0.00})",
                "deck_core" => $"existing deck synergy supports Top1 (removing non-basic deck shrinks Top1 margin by {dm:0.00})",
                _ => $"supports Top1 (removing this shrinks Top1 margin by {dm:0.00})",
            };
        }
        return group switch
        {
            "block_pressure" => $"this-turn damage pressure pulls toward Alt (at full block, Top1 lead widens by +{-dm:0.00}; Top1 wins despite incoming damage)",
            "energy_bottleneck" => $"NOT an energy compromise (with +1E, Top1 lead widens even further by +{-dm:0.00})",
            "hp_budget" => $"low HP actually pulls toward Alt (at full HP, Top1 lead widens by +{-dm:0.00}; Top1 wins despite low HP)",
            "gold_budget" => probeMode == "gold_zero"
                ? $"NOT driven by holding gold (at 0G, Top1 lead widens by +{-dm:0.00})"
                : $"NOT a gold-scarcity compromise (with +300G, Top1 lead widens even further by +{-dm:0.00})",
            "deck_core" => $"standalone value, NOT deck synergy (removing non-basic deck cards WIDENS Top1 lead by +{-dm:0.00}; existing deck actually pulled toward Alt)",
            _ => $"pulls toward Alt (removing this WIDENS Top1 lead by +{-dm:0.00}; Top1 overcomes this factor)",
        };
    }

    private static string FormatTacticalFacts(Decision d, JsonObject? facts, IReadOnlyList<string> labels, LegalAction? top, bool zh)
    {
        StringBuilder sb = new StringBuilder();
        if (facts?["combat"] is JsonObject combat)
        {
            int inc = ReadInt(combat["incoming"], 0);
            int hpNow = ReadInt(combat["hp_loss_now"], 0);
            int blkMax = ReadInt(combat["block_reachable"], 0);
            int hpMin = ReadInt(combat["hp_loss_min"], 0);
            bool lethalNow = combat["lethal_now"]?.GetValue<bool>() == true;
            bool lethalUnav = combat["lethal_unavoidable"]?.GetValue<bool>() == true;

            var flags = new List<string>();
            if (lethalUnav) flags.Add(zh ? "仅靠手牌无法防死" : "Unblockable lethal w/ hand");
            else if (lethalNow) flags.Add(zh ? "不防即死" : "Lethal if unblocked");

            if (combat["foes"] is JsonArray foes)
            {
                var kills = new List<string>();
                var c6FoeNotes = new List<string>();
                foreach (JsonNode? n in foes)
                {
                    if (n is not JsonObject f) continue;
                    string fn = f["name"]?.GetValue<string>() ?? "?";
                    if (f["killable"]?.GetValue<bool>() == true) kills.Add(fn);
                    if (f["doom_lethal"]?.GetValue<bool>() == true) c6FoeNotes.Add(zh ? $"{fn}:末日可斩" : $"{fn}:doom lethal");
                    if (f["can_stun"]?.GetValue<bool>() == true) c6FoeNotes.Add(zh ? $"{fn}:本轮可眩晕" : $"{fn}:stunnable");
                    if (f["next_turn_intangible"]?.GetValue<bool>() == true) c6FoeNotes.Add(zh ? $"{fn}:下回合无实体" : $"{fn}:intangible T+1");
                    if (f["can_knockout_phase"]?.GetValue<bool>() == true) c6FoeNotes.Add(zh ? $"{fn}:可打进转阶段" : $"{fn}:phase knockout");
                }
                if (kills.Count > 0) flags.Add((zh ? "本轮可斩:" : "Killable: ") + string.Join("/", kills));
                foreach (string cn in c6FoeNotes.Take(2)) flags.Add(cn);
            }
            if (combat["calc6_flags"] is JsonArray c6Arr && c6Arr.Count > 0)
            {
                foreach (JsonNode? cn in c6Arr.Take(3))
                {
                    string key = cn?.GetValue<string>() ?? "";
                    string label = key switch
                    {
                        "orb_dark_lethal" => zh ? "黑球激发即斩杀" : "Dark orb lethal",
                        "orb_frost_saves_lethal" => zh ? "冰球保命防死" : "Frost orb saves lethal",
                        "orb_evoke_kills_foe" => zh ? "激发充能球可减员" : "Orb evoke kills foe",
                        "osty_saves_lethal" => zh ? "Osty替死挡致命伤" : "Osty blocks lethal",
                        "unpowered_bypasses_osty" => zh ? "无源伤穿透Osty" : "Unpowered bypasses Osty",
                        "face_flip_reduces_dmg" => zh ? "翻面可减伤" : "Face-flip reduces dmg",
                        "chains_of_binding" => zh ? "束缚之链限制" : "Chains of Binding",
                        _ => "",
                    };
                    if (label.Length > 0) flags.Add(label);
                }
            }
            if (combat["potions"] is JsonArray pots)
            {
                var pSaves = new List<string>();
                foreach (JsonNode? n in pots)
                {
                    if (n is JsonObject p && (p["saves_lethal"]?.GetValue<bool>() == true || p["kills_all_foes"]?.GetValue<bool>() == true))
                    {
                        pSaves.Add(p["name"]?.GetValue<string>() ?? "?");
                    }
                }
                if (pSaves.Count > 0) flags.Add((zh ? "保命/清场药:" : "Key potion: ") + string.Join("/", pSaves));
            }

            string extra = flags.Count > 0 ? "｜" + string.Join("，", flags) : "";
            sb.AppendLine(zh
                ? $"▸ 本轮精算：来伤 {inc} · 当前掉血 {hpNow} · 可达格挡 {blkMax} (最低掉血 {hpMin}){extra}"
                : $"▸ Turn math: incoming {inc}, loss now {hpNow}, max block {blkMax} (min loss {hpMin}){extra}");

            if (combat["forecast_next"] is JsonArray fcs && fcs.Count > 0)
            {
                var fParts = new List<string>();
                foreach (JsonNode? n in fcs.Take(3))
                {
                    if (n is not JsonObject fc) continue;
                    int ah = ReadInt(fc["ahead"], 1);
                    int dmg = ReadInt(fc["dmg"], 0);
                    double pr = ReadDouble(fc["prob"]);
                    string foe = fc["foe"]?.GetValue<string>() ?? "?";
                    string it = fc["intent"]?.GetValue<string>() ?? "";
                    fParts.Add(dmg > 0
                        ? $"T+{ah} {foe} {pr * 100:0}% {dmg}伤"
                        : $"T+{ah} {foe} {pr * 100:0}% {it}");
                }
                sb.AppendLine((zh ? "▸ 未来意图预报：" : "▸ Enemy forecast: ") + string.Join("；", fParts));
            }

            if (combat["pile_forecast"] is JsonObject pf && (ReadInt(pf["draw_n"], 0) + ReadInt(pf["discard_n"], 0)) > 0)
            {
                string shuf = pf["reshuffle_imminent"]?.GetValue<bool>() == true ? (zh ? "(下轮洗牌)" : "(reshuffle)") : "";
                sb.AppendLine(zh
                    ? $"▸ 下轮抽牌超几何{shuf}：≥1防 {ReadDouble(pf["p_ge1_block"]) * 100:0}% · ≥1攻 {ReadDouble(pf["p_ge1_attack"]) * 100:0}% · 状态/诅咒 {ReadDouble(pf["p_ge1_status"]) * 100:0}%（均防 {ReadDouble(pf["e_block"]):0.0} / 均伤 {ReadDouble(pf["e_damage"]):0.0}）"
                    : $"▸ Next-hand hypergeom{shuf}: ≥1 blk {ReadDouble(pf["p_ge1_block"]) * 100:0}%, ≥1 atk {ReadDouble(pf["p_ge1_attack"]) * 100:0}%, status {ReadDouble(pf["p_ge1_status"]) * 100:0}%");
            }

            if (top.HasValue && top.Value.Verb == Verb.PlayCard && d.Episode?.Run != null)
            {
                PlayerCombatState? pcs = LocalPlayer.ForDecision(d, out _)?.PlayerCombatState;
                int remE = Math.Max(0, (pcs?.Energy ?? 0) - EnergyCost(top.Value.Source.Card));
                string follow = FollowUpCards(pcs, top.Value.Source.Card, remE);
                if (follow.Length > 0) sb.AppendLine("▸ " + follow);
            }
        }

        if (facts?["route_ahead"] is JsonObject rt)
        {
            sb.AppendLine(zh
                ? $"▸ 前路压力：距Boss {ReadInt(rt["rows_to_boss"], 0)} 层 · 距火堆 {ReadInt(rt["rest_dist"], 0)} 步（含 {ReadInt(rt["elites_to_rest"], 0)} 精英/{ReadInt(rt["fights_to_rest"], 0)} 战）· 距商店 {ReadInt(rt["shop_dist"], 0)} 步"
                : $"▸ Route: {ReadInt(rt["rows_to_boss"], 0)} rows to boss, rest in {ReadInt(rt["rest_dist"], 0)} ({ReadInt(rt["elites_to_rest"], 0)} elites/{ReadInt(rt["fights_to_rest"], 0)} fights), shop in {ReadInt(rt["shop_dist"], 0)}");
        }

        if (facts?["rest"] is JsonObject rest)
        {
            int eff = ReadInt(rest["effective_heal"], 0);
            int ov = ReadInt(rest["overheal"], 0);
            double pct = ReadDouble(rest["post_heal_pct"]);
            sb.AppendLine(zh
                ? $"▸ 火堆精算：休息净回 {eff} HP（溢出 {ov}，回后 {pct * 100:0}% HP）"
                : $"▸ Rest math: net heal +{eff} HP (overheal {ov}, post {pct * 100:0}% HP)");
        }

        if (facts?["map_candidates"] is JsonArray mc && mc.Count > 0)
        {
            var mParts = new List<string>();
            foreach (JsonNode? n in mc.Take(4))
            {
                if (n is not JsonObject c) continue;
                int ar = ReadInt(c["action_row"], -1);
                string lbl = ar >= 0 && ar < labels.Count ? labels[ar] : (c["point_type"]?.GetValue<string>() ?? "?");
                if (c["route"] is JsonObject cr)
                {
                    mParts.Add($"{lbl}: 精英{ReadInt(cr["elites_to_boss"], 0)}/火堆距{ReadInt(cr["rest_dist"], 0)}/商店距{ReadInt(cr["shop_dist"], 0)}");
                }
            }
            if (mParts.Count > 0)
            {
                sb.AppendLine((zh ? "▸ 候选路线对比：\n  " : "▸ Route branches:\n  ") + string.Join("\n  ", mParts));
            }
        }

        if (facts?["event_lethal_rows"] is JsonArray lethalEv && lethalEv.Count > 0)
        {
            var lNames = new List<string>();
            foreach (JsonNode? ln in lethalEv)
            {
                int ar = ReadInt(ln, -1);
                if (ar >= 0) lNames.Add(LabelFor(ar, labels, $"#{ar}"));
            }
            if (lNames.Count > 0)
            {
                sb.AppendLine((zh ? "▸ ⚠ 致命事件选项警告：" : "▸ ⚠ Lethal event option warning: ") + string.Join(" / ", lNames));
            }
        }

        return sb.ToString().TrimEnd();
    }

    private static string BuildDiagnostics(
        RunState? run,
        Decision d,
        JsonObject? facts,
        LegalAction? top,
        LegalAction? second,
        IReadOnlyList<string> labels,
        bool zh)
    {
        Player? player = LocalPlayer.ForDecision(d, out _);
        if (run == null || player == null)
        {
            return zh ? "开始一局后会分析当前构筑与卡手率。" : "Build & brick diagnostics appear once a run starts.";
        }
        StringBuilder sb = new StringBuilder();

        if (facts?["deck"] is JsonObject dk)
        {
            string boss = (facts["run"] as JsonObject)?["boss"]?.GetValue<string>() ?? "";
            string boss2 = (facts["run"] as JsonObject)?["second_boss"]?.GetValue<string>() ?? "";
            int remPrice = ReadInt(dk["next_removal_price"], -1);
            int weakRem = ReadInt(dk["weak_pool_remaining"], -1);
            sb.AppendLine(zh
                ? $"牌组 {ReadInt(dk["deck_size"], player.Deck.Cards.Count)} 张（攻{ReadInt(dk["attacks"], 0)} / 技{ReadInt(dk["skills"], 0)} / 能{ReadInt(dk["powers"], 0)} / 状态诅咒{ReadInt(dk["curses_statuses"], 0)}），基础打防 {ReadInt(dk["basic_strikes"], 0)}/{ReadInt(dk["basic_defends"], 0)}，均费 {ReadDouble(dk["avg_cost"]):0.00}。"
                : $"Deck {ReadInt(dk["deck_size"], player.Deck.Cards.Count)} ({ReadInt(dk["attacks"], 0)}A/{ReadInt(dk["skills"], 0)}S/{ReadInt(dk["powers"], 0)}P), basics {ReadInt(dk["basic_strikes"], 0)}/{ReadInt(dk["basic_defends"], 0)}, avg cost {ReadDouble(dk["avg_cost"]):0.00}.");
            sb.Append(zh
                ? $"5张起手卡手率：0防 {ReadDouble(dk["p_brick_no_block_5"]) * 100:0.0}%｜0攻 {ReadDouble(dk["p_brick_no_attack_5"]) * 100:0.0}%"
                : $"5-card brick odds: 0-block {ReadDouble(dk["p_brick_no_block_5"]) * 100:0.0}% | 0-attack {ReadDouble(dk["p_brick_no_attack_5"]) * 100:0.0}%");
            if (remPrice > 0) sb.Append(zh ? $"｜下次删牌 {remPrice}G" : $" | next removal {remPrice}G");
            if (weakRem >= 0) sb.Append(zh ? $"｜弱怪池余 {weakRem}" : $" | weak pool {weakRem}");
            sb.AppendLine();
            if (!string.IsNullOrEmpty(boss))
            {
                sb.AppendLine(zh
                    ? $"本幕目标 Boss：{boss}" + (!string.IsNullOrEmpty(boss2) ? $" + 二段 {boss2}" : "")
                    : $"Act Boss: {boss}" + (!string.IsNullOrEmpty(boss2) ? $" + {boss2}" : ""));
            }
        }
        else
        {
            sb.AppendLine(zh ? $"牌组 {player.Deck.Cards.Count} 张。" : $"Deck: {player.Deck.Cards.Count} cards.");
        }

        // Archetype setup/payoff completion check
        var complete = new List<(ArchetypeRule Rule, List<string> Setup, List<string> Payoff)>();
        var partial = new List<(ArchetypeRule Rule, List<string> Setup, List<string> Payoff)>();
        foreach (ArchetypeRule rule in Rules)
        {
            List<string> setup = MatchingCards(player, rule.Setup);
            List<string> payoff = MatchingCards(player, rule.Payoff);
            if (setup.Count > 0 && payoff.Count > 0) complete.Add((rule, setup, payoff));
            else if (setup.Count > 0 || payoff.Count > 0) partial.Add((rule, setup, payoff));
        }
        complete.Sort((a, b) => (b.Setup.Count + b.Payoff.Count).CompareTo(a.Setup.Count + a.Payoff.Count));
        partial.Sort((a, b) => (b.Setup.Count + b.Payoff.Count).CompareTo(a.Setup.Count + a.Payoff.Count));

        if (complete.Count > 0)
        {
            var main = complete[0];
            sb.AppendLine(zh
                ? $"主轴引擎【{main.Rule.Name}】：启动【{string.Join("、", main.Setup)}】+ 兑现【{string.Join("、", main.Payoff)}】；后续重点补：{main.Rule.Next}。"
                : $"Core engine [{main.Rule.Name}]: setup [{string.Join(", ", main.Setup)}] + payoff [{string.Join(", ", main.Payoff)}].");
        }
        else
        {
            sb.Append(zh ? "引擎状态：尚未闭环（不硬贴流派）。" : "Engine: incomplete (no locked archetype).");
            foreach (var item in partial.Take(2))
            {
                if (item.Setup.Count > 0)
                    sb.Append(zh ? $" 【{item.Rule.Name}】有启动[{string.Join("、", item.Setup)}]缺兑现；" : $" [{item.Rule.Name}] has setup, needs payoff;");
                else
                    sb.Append(zh ? $" 【{item.Rule.Name}】有兑现[{string.Join("、", item.Payoff)}]缺启动；" : $" [{item.Rule.Name}] has payoff, needs setup;");
            }
            sb.AppendLine();
        }

        // Candidate offer card copies & removal ratings
        if (facts?["offers"] is JsonArray offers && offers.Count > 0)
        {
            var oLines = new List<string>();
            foreach (JsonNode? n in offers.Take(5))
            {
                if (n is not JsonObject o) continue;
                int ar = ReadInt(o["action_row"], -1);
                string nm = ar >= 0 && ar < labels.Count ? labels[ar] : (o["name"]?.GetValue<string>() ?? "?");
                int copies = ReadInt(o["copies_owned"], 0);
                double? remR = ReadNullableDouble(o["removal_rating"]);
                int upgDrop = ReadInt(o["upgrade_cost_drop"], 0);
                var tags = new List<string>();
                if (copies > 0) tags.Add(zh ? $"已有{copies}张" : $"{copies} owned");
                if (upgDrop > 0) tags.Add(zh ? $"升级减{upgDrop}费" : $"-{upgDrop}E on +");
                if (remR.HasValue) tags.Add($"删牌分{remR.Value:0.00}");
                if (tags.Count > 0) oLines.Add($"• {nm}（{string.Join("，", tags)}）");
            }
            if (oLines.Count > 0)
            {
                sb.AppendLine(zh ? "候选牌构筑信息：" : "Offer diagnostics:");
                foreach (string ol in oLines) sb.AppendLine("  " + ol);
            }
        }

        if (top.HasValue && top.Value.Source.Kind == RefKind.Card)
        {
            sb.AppendLine((zh ? "首选组件定位：" : "Top card role: ") + CardBuildRelation(run, top.Value.Source.Card));
            if (second.HasValue && second.Value.Source.Kind == RefKind.Card && second.Value.Source.Card != top.Value.Source.Card)
            {
                sb.AppendLine((zh ? "次选组件定位：" : "Runner-up role: ") + CardBuildRelation(run, second.Value.Source.Card));
            }
        }

        return sb.ToString();
    }

    private static string BuildPrompt(
        Decision d,
        IReadOnlyList<string> labels,
        JsonObject reply,
        JsonObject? explainReply,
        PolicyAnalysis policy,
        JsonObject? facts,
        string buildSummary)
    {
        RunState? run = d.Episode?.Run;
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"Decision: {Labels.Kind(d.Kind)}");

        Player? localPlayer = LocalPlayer.ForDecision(d, out int localSeat);
        if (run != null && localPlayer != null)
        {
            Player p = localPlayer;
            sb.AppendLine($"Run: Character={Labels.CharacterName(p.Character.Id.Entry)}, Act={run.CurrentActIndex + 1}, Floor={run.TotalFloor}, Ascension={run.AscensionLevel}, HP={p.Creature.CurrentHp}/{p.Creature.MaxHp}, Gold={p.Gold}");
            if (run.Players.Count > 1)
            {
                var mates = new List<string>();
                for (int si = 0; si < run.Players.Count; si++)
                {
                    if (si == localSeat) continue;
                    Player m = run.Players[si];
                    mates.Add($"Seat{si + 1}:{Labels.CharacterName(m.Character?.Id.Entry)}({m.Creature.CurrentHp}/{m.Creature.MaxHp}HP)");
                }
                sb.AppendLine($"Multiplayer: {run.Players.Count}P co-op (local=Seat{localSeat + 1}, advised by solo-trained weights; teammates: {string.Join(", ", mates)})");
            }
            if (facts?["run"] is JsonObject rf)
            {
                string boss = rf["boss"]?.GetValue<string>() ?? "";
                string boss2 = rf["second_boss"]?.GetValue<string>() ?? "";
                string dom = rf["dread_dominion"]?.GetValue<string>() ?? "";
                if (boss.Length > 0) sb.AppendLine($"ActBoss={boss}" + (boss2.Length > 0 ? $", SecondBoss={boss2}" : "") + (dom.Length > 0 ? $", DreadDominion={dom}" : ""));
            }
            if (facts?["route_ahead"] is JsonObject rt)
            {
                sb.AppendLine($"RouteAhead: rows_to_boss={ReadInt(rt["rows_to_boss"], 0)}, rest_dist={ReadInt(rt["rest_dist"], 0)}, elites_to_rest={ReadInt(rt["elites_to_rest"], 0)}, fights_to_rest={ReadInt(rt["fights_to_rest"], 0)}, shop_dist={ReadInt(rt["shop_dist"], 0)}, elites_to_boss={ReadInt(rt["elites_to_boss"], 0)}");
            }

            // Deck grouped with counts
            var deckCounts = p.Deck.Cards
                .GroupBy(Labels.Card)
                .Select(g => g.Count() > 1 ? $"{g.Key}x{g.Count()}" : g.Key);
            sb.AppendLine("Deck: " + string.Join(", ", deckCounts));

            // Relics with live formatted DynamicDescription
            sb.AppendLine("Relics: " + string.Join("; ", p.Relics.Select(r =>
            {
                string desc = FormatRelicDesc(r);
                return desc.Length > 0 ? $"{CleanText(r.Title)}({desc})" : CleanText(r.Title);
            })));

            // Potions with live formatted DynamicDescription
            var pots = p.PotionSlots.Where(pt => pt != null).Select(pt =>
            {
                string desc = FormatPotionDesc(pt!);
                return desc.Length > 0 ? $"{CleanText(pt!.Title)}({desc})" : CleanText(pt!.Title);
            }).ToList();
            sb.AppendLine("Potions: " + (pots.Count > 0 ? string.Join("; ", pots) : "None"));
        }

        // Collect unique on-screen cards/relics/potions/event options with REAL STS2 formatted texts (prevents LLM hallucination!)
        var cardGlossary = new Dictionary<string, string>(StringComparer.Ordinal);
        void AddCardGloss(CardModel? c, PileType pileType = PileType.None, bool includeUpgrade = false)
        {
            if (c == null) return;
            string nm = Labels.Card(c);
            if (cardGlossary.ContainsKey(nm)) return;
            string txt = FormatCardText(c, pileType, includeUpgrade);
            if (txt.Length > 0) cardGlossary[nm] = txt;
        }
        void AddEntryGloss(string name, string desc)
        {
            if (string.IsNullOrWhiteSpace(name) || string.IsNullOrWhiteSpace(desc) || cardGlossary.ContainsKey(name)) return;
            cardGlossary[name] = desc;
        }

        if (d.Context is CombatContext cc && run != null && localPlayer != null)
        {
            Player p = localPlayer;
            PlayerCombatState? pcs = p.PlayerCombatState;
            sb.AppendLine($"Combat: Turn={cc.State.RoundNumber}, Energy={pcs?.Energy}/{pcs?.MaxEnergy}, Block={p.Creature.Block}");
            string pPowers = FormatPowers(p.Creature);
            if (pPowers.Length > 0) sb.AppendLine("PlayerPowers: " + pPowers);
            if (pcs != null)
            {
                if (pcs.OrbQueue.Capacity > 0)
                {
                    string orbStr = string.Join(", ", pcs.OrbQueue.Orbs.Select(o => $"{o.Id.Entry}(P:{(int)o.PassiveVal}/E:{(int)o.EvokeVal})"));
                    sb.AppendLine($"Orbs ({pcs.OrbQueue.Orbs.Count}/{pcs.OrbQueue.Capacity}): {(orbStr.Length > 0 ? orbStr : "Empty")}");
                }
                sb.AppendLine("Hand: " + string.Join(", ", pcs.Hand.Cards.Select(c =>
                {
                    AddCardGloss(c, PileType.Hand);
                    return $"{Labels.Card(c)}[{EnergyCost(c)}E]";
                })));
                sb.AppendLine($"DrawPile ({pcs.DrawPile.Cards.Count}): " + string.Join(", ", pcs.DrawPile.Cards.GroupBy(Labels.Card).Select(g => g.Count() > 1 ? $"{g.Key}x{g.Count()}" : g.Key)));
                sb.AppendLine($"DiscardPile ({pcs.DiscardPile.Cards.Count}): " + string.Join(", ", pcs.DiscardPile.Cards.GroupBy(Labels.Card).Select(g => g.Count() > 1 ? $"{g.Key}x{g.Count()}" : g.Key)));
                if (pcs.ExhaustPile.Cards.Count > 0)
                {
                    sb.AppendLine($"ExhaustPile ({pcs.ExhaustPile.Cards.Count}): " + string.Join(", ", pcs.ExhaustPile.Cards.Take(12).Select(Labels.Card)));
                }
                int topPromptRow = reply["policy_dist"] is JsonObject pdP ? ReadInt(pdP["top1_row"], -1) : -1;
                if (topPromptRow < 0 && reply["actions"] is JsonArray aP && aP.Count > 0) topPromptRow = ReadInt(aP[0]?["row"], -1);
                if (topPromptRow >= 0 && topPromptRow < d.Actions.Count && d.Actions[topPromptRow].Verb == Verb.PlayCard)
                {
                    CardModel topCard = d.Actions[topPromptRow].Source.Card;
                    int remE = Math.Max(0, pcs.Energy - EnergyCost(topCard));
                    string followUp = FollowUpCards(pcs, topCard, remE);
                    if (followUp.Length > 0) sb.AppendLine($"AfterTop1EnergyBudget: {followUp}");
                }
            }
            foreach (Creature enemy in cc.Creatures.Where(c => c.IsEnemy && c.IsAlive))
            {
                string intents = enemy.Monster == null ? "" : string.Join(" + ", enemy.Monster.NextMove.Intents.Select(it => IntentDetail(it, p.Creature, enemy)));
                string ep = FormatPowers(enemy);
                sb.AppendLine($"Enemy: {enemy.Name} HP={enemy.CurrentHp}/{enemy.MaxHp} Block={enemy.Block} Intent=[{intents}]" + (ep.Length > 0 ? $" Powers=[{ep}]" : ""));
            }
            if (facts?["combat"] is JsonObject cf)
            {
                sb.AppendLine($"TurnMath: incoming={ReadInt(cf["incoming"], 0)}, hp_loss_now={ReadInt(cf["hp_loss_now"], 0)}, block_reachable={ReadInt(cf["block_reachable"], 0)}, hp_loss_min={ReadInt(cf["hp_loss_min"], 0)}, lethal_now={cf["lethal_now"]}, lethal_unavoidable={cf["lethal_unavoidable"]}");
                var resParts = new List<string>();
                int stars = ReadInt(cf["stars"], 0);
                if (stars > 0) resParts.Add($"Stars={stars}");
                int arrSlots = ReadInt(cf["arrow_slots"], 0);
                if (arrSlots > 0) resParts.Add($"Arrows={ReadInt(cf["arrows_avail"], 0)}/{arrSlots}");
                int melBits = ReadInt(cf["melody_bits"], 0);
                if (melBits > 0) resParts.Add($"MelodyMask=0x{melBits:X}");
                if (resParts.Count > 0) sb.AppendLine("ClassResources: " + string.Join(", ", resParts));
                if (cf["calc6_flags"] is JsonArray c6Prompt && c6Prompt.Count > 0)
                {
                    sb.AppendLine("TacticalBreakpoints (Calc6): " + string.Join(", ", c6Prompt.Select(n => n?.GetValue<string>() ?? "").Where(s => s.Length > 0)));
                }
                if (cf["foes"] is JsonArray foesP)
                {
                    var foeSp = new List<string>();
                    foreach (JsonNode? fn in foesP)
                    {
                        if (fn is not JsonObject fo) continue;
                        var tags = new List<string>();
                        if (fo["killable"]?.GetValue<bool>() == true) tags.Add("killable");
                        if (fo["doom_lethal"]?.GetValue<bool>() == true) tags.Add("doom_lethal");
                        if (fo["can_stun"]?.GetValue<bool>() == true) tags.Add("stunnable");
                        if (fo["next_turn_intangible"]?.GetValue<bool>() == true) tags.Add("intangible_T+1");
                        if (fo["can_knockout_phase"]?.GetValue<bool>() == true) tags.Add("phase_knockout");
                        if (ReadInt(fo["artifact"], 0) > 0) tags.Add($"artifact={ReadInt(fo["artifact"], 0)}");
                        if (tags.Count > 0) foeSp.Add($"{fo["name"]?.GetValue<string>()}({string.Join(",", tags)})");
                    }
                    if (foeSp.Count > 0) sb.AppendLine("EnemyTacticalFlags: " + string.Join("; ", foeSp));
                }
                if (cf["forecast_next"] is JsonArray fcs && fcs.Count > 0)
                {
                    sb.AppendLine("EnemyNextTurnForecast: " + string.Join("; ", fcs.Take(4).Select(n =>
                    {
                        if (n is not JsonObject fc) return "";
                        return $"T+{ReadInt(fc["ahead"], 1)} {fc["foe"]?.GetValue<string>()} {ReadDouble(fc["prob"]) * 100:0}% {fc["intent"]?.GetValue<string>()} dmg={ReadInt(fc["dmg"], 0)}";
                    })));
                }
                if (cf["pile_forecast"] is JsonObject pf)
                {
                    sb.AppendLine($"NextHandHypergeom: draw={ReadInt(pf["draw_n"], 0)}, discard={ReadInt(pf["discard_n"], 0)}, reshuffle={pf["reshuffle_imminent"]}, P(>=1 blk)={ReadDouble(pf["p_ge1_block"]):0.00}, P(>=1 atk)={ReadDouble(pf["p_ge1_attack"]):0.00}, P(status)={ReadDouble(pf["p_ge1_status"]):0.00}, E[blk]={ReadDouble(pf["e_block"]):0.0}, E[dmg]={ReadDouble(pf["e_damage"]):0.0}");
                }
            }
        }
        else
        {
            bool isUpgradeSelect = d.Context is CardSelectContext csc
                && (csc.Kind == CardSelectKind.DeckUpgrade || csc.Kind == CardSelectKind.HandUpgrade);
            foreach (LegalAction a in d.Actions)
            {
                switch (a.Source.Kind)
                {
                    case RefKind.Card:
                        AddCardGloss(a.Source.Card, PileType.None, includeUpgrade: isUpgradeSelect);
                        break;
                    case RefKind.ShopEntry:
                    {
                        MerchantEntry se = a.Source.ShopEntry;
                        if (se is MerchantCardEntry mce && mce.CreationResult?.Card != null)
                        {
                            AddCardGloss(mce.CreationResult.Card, PileType.None);
                        }
                        else if (se is MerchantRelicEntry mre && mre.Model != null)
                        {
                            AddEntryGloss(CleanText(mre.Model.Title) + $" ({mre.Cost}G)", FormatRelicDesc(mre.Model));
                        }
                        else if (se is MerchantPotionEntry mpe && mpe.Model != null)
                        {
                            AddEntryGloss(CleanText(mpe.Model.Title) + $" ({mpe.Cost}G)", FormatPotionDesc(mpe.Model));
                        }
                        break;
                    }
                    case RefKind.TreasureRelic:
                    {
                        RelicModel rel = a.Source.Relic;
                        AddEntryGloss(CleanText(rel.Title), FormatRelicDesc(rel));
                        break;
                    }
                    case RefKind.Bundle:
                    {
                        if (a.Source.Object is IReadOnlyList<CardModel> bundleCards)
                        {
                            foreach (CardModel bc in bundleCards) AddCardGloss(bc, PileType.None);
                        }
                        break;
                    }
                    case RefKind.EventOption:
                    {
                        EventOption eo = a.Source.EventOption;
                        string eDesc = CleanText(eo.Description);
                        if (eDesc != "?" && eDesc.Length > 0)
                        {
                            AddEntryGloss($"EventOption {a.Source.Index + 1} ({CleanText(eo.Title)})", eDesc);
                        }
                        break;
                    }
                    case RefKind.Reward:
                    {
                        if (a.Source.Reward is RelicReward rr && rr.Relic != null)
                        {
                            AddEntryGloss(CleanText(rr.Relic.Title), FormatRelicDesc(rr.Relic));
                        }
                        else if (a.Source.Reward is PotionReward pr && pr.Potion != null)
                        {
                            AddEntryGloss(CleanText(pr.Potion.Title), FormatPotionDesc(pr.Potion));
                        }
                        break;
                    }
                }
            }
        }

        if (cardGlossary.Count > 0)
        {
            sb.AppendLine("ExactOnScreenTexts (live STS2 formatted descriptions; do NOT contradict these):");
            foreach (var kv in cardGlossary.Take(16))
            {
                sb.AppendLine($"  - {kv.Key}: {kv.Value}");
            }
        }

        sb.AppendLine("FullPolicyDistribution (Top legal actions):");
        if (reply["policy_dist"] is JsonObject pdInfo && ReadInt(pdInfo["top1_copies"], 1) > 1)
        {
            int tr = ReadInt(pdInfo["top1_row"], -1);
            int tc = ReadInt(pdInfo["top1_copies"], 1);
            double tp = ReadDouble(pdInfo["top1_prob"]);
            sb.AppendLine($"  [Merged identical copies] Top-1 semantic branch: {LabelFor(tr, labels, "?")} ({tc} identical copies combined = {tp * 100:0.0}%)");
        }
        if (reply["actions"] is JsonArray actions)
        {
            foreach (JsonNode? a in actions.Take(8))
            {
                int row = ReadInt(a?["row"], -1);
                bool banned = a?["banned"]?.GetValue<bool>() == true;
                bool allyOnly = a?["ally_only"]?.GetValue<bool>() == true;
                double pr = ReadDouble(a?["prob"]);
                string flagsStr = (banned ? " [BANNED]" : "") + (allyOnly ? " [ALLY-ONLY: unranked by solo weights]" : "");
                sb.AppendLine($"  - {LabelFor(row, labels, "?")}: prob={pr * 100:0.0}%, Δlogit={ReadDouble(a?["delta_logit"]):+0.00;-0.00;0.00}{flagsStr}");
            }
        }
        sb.AppendLine($"SpireNetScalars: P(Win)={(ReadNullableDouble(reply["pwin"]) is double pwS ? $"{pwS * 100:0.0}%" : "?")}, V={ReadNullableDouble(reply["value"])?.ToString("+0.000;-0.000;0.000") ?? "?"}, PostCombatHP={(ReadNullableDouble(reply["hp_pred"]) is double hpS ? $"{hpS * 100:0.0}%" : "n/a")}, FloorsLeft={ReadNullableDouble(reply["floors_pred"])?.ToString("0.0") ?? "?"}");
        sb.AppendLine(policy.Prompt);

        if (explainReply != null)
        {
            int exAlt = ReadInt(explainReply["alt_row"], -1);
            int top2Row = reply["policy_dist"] is JsonObject pd2 ? ReadInt(pd2["top2_row"], -1) : -1;
            if (exAlt >= 0 && exAlt < labels.Count && exAlt != top2Row)
            {
                sb.AppendLine($"UserSelectedCompareBranch: The player specifically asked why Top-1 is preferred over [{labels[exAlt]}]; focus your branch comparison directly on Top-1 vs [{labels[exAlt]}].");
            }
            string cfText = FormatCounterfactuals(explainReply, labels, zh: false);
            if (cfText.Length > 0) sb.AppendLine(cfText);
            string caText = FormatCausalAndAttention(explainReply, labels, zh: false);
            if (caText.Length > 0) sb.AppendLine(caText);
        }

        sb.AppendLine("DeckBuildDiagnostics:\n" + buildSummary);
        return sb.ToString();
    }

    private static string FormatPowers(Creature c)
    {
        if (c.Powers == null || c.Powers.Count == 0) return "";
        return string.Join(", ", c.Powers.Select(pw => $"{CleanText(pw.Title)}({pw.Amount})"));
    }

    private static string IntentDetail(AbstractIntent intent, Creature player, Creature enemy)
    {
        if (intent is AttackIntent atk)
        {
            try
            {
                int single = Math.Max(0, atk.GetSingleDamage(new[] { player }, enemy));
                int rep = Math.Max(1, atk.Repeats);
                return rep > 1 ? $"Attack {single}x{rep}={single * rep}" : $"Attack {single}";
            }
            catch
            {
                return $"Attack x{Math.Max(1, atk.Repeats)}";
            }
        }
        return intent.IntentType.ToString();
    }

    private static string CardOrItemRawText(string table, string entryKey)
    {
        try
        {
            string? raw = LocText.Raw(table, entryKey + ".description");
            if (string.IsNullOrWhiteSpace(raw)) return "";
            return StripMarkup(raw);
        }
        catch
        {
            return "";
        }
    }

    private static string FormatRelicDesc(RelicModel relic)
    {
        try
        {
            string dyn = CleanText(relic.DynamicDescription);
            if (dyn.Length > 0 && dyn != "?") return dyn;
        }
        catch { }
        return CardOrItemRawText("relics", relic.Id.Entry);
    }

    private static string FormatPotionDesc(PotionModel potion)
    {
        try
        {
            string dyn = CleanText(potion.DynamicDescription);
            if (dyn.Length > 0 && dyn != "?") return dyn;
        }
        catch { }
        return CardOrItemRawText("potions", potion.Id.Entry);
    }

    private static string FormatCardText(CardModel card, PileType pileType = PileType.None, bool includeUpgradePreview = false)
    {
        string body = "";
        try
        {
            string formatted = card.GetDescriptionForPile(pileType, null);
            if (!string.IsNullOrWhiteSpace(formatted)) body = StripMarkup(formatted);
        }
        catch { }
        if (string.IsNullOrEmpty(body))
        {
            body = CardOrItemRawText("cards", card.Id.Entry);
        }
        string costPrefix = $"[{EnergyCost(card)}E] ";
        if (includeUpgradePreview)
        {
            try
            {
                string upg = StripMarkup(card.GetDescriptionForUpgradePreview());
                if (!string.IsNullOrWhiteSpace(upg) && upg != body)
                {
                    return $"{costPrefix}{body} (Upgrade+: {upg})".Trim();
                }
            }
            catch { }
        }
        return (costPrefix + body).Trim();
    }

    private static string StripMarkup(string raw)
    {
        StringBuilder sb = new StringBuilder(raw.Length);
        int depth = 0;
        foreach (char ch in raw)
        {
            if (ch == '[') depth++;
            else if (ch == ']' && depth > 0) depth--;
            else if (depth == 0) sb.Append(ch == '\n' || ch == '\r' ? ' ' : ch);
        }
        return sb.ToString().Trim();
    }

    private static List<string> MatchingCards(Player player, string[] ids)
    {
        return player.Deck.Cards.Where(c => Matches(c, ids)).Select(Labels.Card).Distinct().Take(3).ToList();
    }

    private static string CardBuildRelation(RunState? run, CardModel card)
    {
        bool zh = Labels.Chinese;
        Player? player = LocalPlayer.Resolve(run, out _);
        if (run == null || player == null) return Labels.Card(card);
        foreach (ArchetypeRule rule in Rules)
        {
            bool setup = Matches(card, rule.Setup);
            bool payoff = Matches(card, rule.Payoff);
            if (!setup && !payoff) continue;
            string role = setup ? (zh ? "启动件" : "setup") : (zh ? "收益件" : "payoff");
            bool otherSide = setup ? MatchingCards(player, rule.Payoff).Count > 0 : MatchingCards(player, rule.Setup).Count > 0;
            return zh
                ? $"【{Labels.Card(card)}】属【{rule.Name}】{role}；另一侧{(otherSide ? "已就位，构成闭环联动" : "尚缺组件，单卡不能算成型")}"
                : $"[{Labels.Card(card)}] is {role} for [{rule.Name}]; counterpart {(otherSide ? "present" : "missing")}.";
        }
        return zh
            ? $"【{Labels.Card(card)}】为泛用/功能位（费用 {EnergyCost(card)}），按即时数值与牌序负担评估"
            : $"[{Labels.Card(card)}] is a standalone/utility piece (cost {EnergyCost(card)}).";
    }

    private static string FollowUpCards(PlayerCombatState? pcs, CardModel used, int remainingEnergy)
    {
        if (pcs == null) return "";
        var playable = pcs.Hand.Cards.Where(c => c != used && EnergyCost(c) <= remainingEnergy).Take(4).Select(Labels.Card).ToList();
        if (playable.Count == 0)
        {
            return Labels.Chinese
                ? $"出牌后余 {remainingEnergy} 费，手牌无后续可接动作"
                : $"{remainingEnergy}E left; no playable follow-ups in hand";
        }
        return Labels.Chinese
            ? $"出牌后余 {remainingEnergy} 费，可衔接【{string.Join("、", playable)}】"
            : $"{remainingEnergy}E left -> follow-ups [{string.Join(", ", playable)}]";
    }

    private static int EnergyCost(CardModel card)
    {
        try { return Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.Local)); }
        catch { return 0; }
    }

    private static bool Matches(CardModel card, string[] keys)
    {
        string id = card.Id.Entry.ToUpperInvariant();
        return keys.Any(k => id.Contains(k, StringComparison.Ordinal));
    }

    private static string LabelFor(int row, IReadOnlyList<string> labels, string fallback) => row >= 0 && row < labels.Count ? labels[row] : fallback;

    private static string CleanText(LocString? text)
    {
        if (text == null || text.IsEmpty) return "?";
        string raw;
        try { raw = text.GetFormattedText(); }
        catch { raw = text.LocEntryKey ?? "?"; }
        return StripMarkup(raw);
    }

    private static int ReadInt(JsonNode? node, int fallback) => node != null && node.GetValueKind() == System.Text.Json.JsonValueKind.Number ? (int)node : fallback;
    private static double ReadDouble(JsonNode? node) => ReadNullableDouble(node) ?? 0;
    private static double? ReadNullableDouble(JsonNode? node) => node == null || node.GetValueKind() == System.Text.Json.JsonValueKind.Null ? null : (double)node;
}
