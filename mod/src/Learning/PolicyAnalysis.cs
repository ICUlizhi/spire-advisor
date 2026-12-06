using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using SpireAdvisor.Decisions;
using SpireHost.Driver;

namespace SpireAdvisor.Learning;

public sealed class PolicyAnalysis
{
    public string Summary = "";
    public string ValueDistSummary = "";
    public string Sparkline = "";
    public string RiskTag = "";
    public string ConvictionTag = "";
    public string AlternativeLabel = "";
    public int AlternativeRow = -1;
    public LegalAction? Alternative;
    public string Prompt = "";
    public double MarginLogit;
    public double EffectiveBranches = 1.0;

    private static readonly char[] SparkChars = { '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█' };

    public static PolicyAnalysis Create(Decision d, IReadOnlyList<string> labels, JsonObject reply)
    {
        bool zh = Labels.Chinese;
        var result = new PolicyAnalysis();

        // 1. Parse full server policy_dist when available, else compute locally from reply["actions"]
        JsonObject? pdist = reply["policy_dist"] as JsonObject;
        var actions = new List<(int Row, string Label, double Prob, double Logit, string Role)>();
        if (reply["actions"] is JsonArray raw)
        {
            foreach (JsonNode? node in raw)
            {
                if (node is not JsonObject item) continue;
                if (item["banned"]?.GetValue<bool>() == true) continue;
                int row = ReadInt(item["row"], -1);
                if (row < 0 || row >= d.Actions.Count) continue;
                double prob = ReadDouble(item["prob"]);
                double logit = ReadDouble(item["logit"]);
                string label = row < labels.Count ? labels[row] : "#" + row;
                actions.Add((row, label, prob, logit, Role(d, d.Actions[row])));
            }
        }
        if (actions.Count == 0) return result;

        double entropy = ReadDouble(reply["entropy"]);
        double effective = pdist != null && pdist["effective_branches"] != null
            ? ReadDouble(pdist["effective_branches"])
            : Math.Exp(Math.Min(20, entropy));
        double margin = pdist != null && pdist["margin_logit"] != null
            ? ReadDouble(pdist["margin_logit"])
            : (actions.Count > 1 ? actions[0].Logit - actions[1].Logit : 99.0);
        double top3 = pdist != null && pdist["top3_mass"] != null
            ? ReadDouble(pdist["top3_mass"])
            : actions.Take(3).Sum(a => a.Prob);
        string convKey = pdist?["conviction"]?.GetValue<string>()
            ?? (actions.Count <= 1 ? "forced" : margin >= 2.2 || actions[0].Prob >= 0.85 ? "locked" : margin >= 0.80 || actions[0].Prob >= 0.60 ? "clear" : margin >= 0.30 ? "leaning" : "knife_edge");

        result.MarginLogit = margin;
        result.EffectiveBranches = effective;
        result.ConvictionTag = ConvictionLabel(convKey, zh);

        // Alternative branch (prefer server's distinct role alt_branch_row; compare against merged top1_row)
        int topRow = pdist != null ? ReadInt(pdist["top1_row"], actions[0].Row) : actions[0].Row;
        int topCopies = pdist != null ? Math.Max(1, ReadInt(pdist["top1_copies"], 1)) : 1;
        int nDistinct = pdist != null ? ReadInt(pdist["n_distinct"], actions.Count) : actions.Count;
        int altRow = pdist != null ? ReadInt(pdist["alt_branch_row"], -1) : -1;
        if (altRow < 0 || altRow >= d.Actions.Count || altRow == topRow)
        {
            var topItem = actions.FirstOrDefault(a => a.Row == topRow);
            string topRole = !string.IsNullOrEmpty(topItem.Label) ? topItem.Role : actions[0].Role;
            var altItem = actions.FirstOrDefault(a => a.Row != topRow && a.Role != topRole && a.Prob >= Math.Max(0.12, (actions.Count > 1 ? actions[1].Prob : 0) * 0.45));
            if (!string.IsNullOrEmpty(altItem.Label)) altRow = altItem.Row;
            else
            {
                var nextItem = actions.FirstOrDefault(a => a.Row != topRow);
                altRow = !string.IsNullOrEmpty(nextItem.Label) ? nextItem.Row : -1;
            }
        }
        if (altRow >= 0 && altRow < d.Actions.Count)
        {
            result.AlternativeRow = altRow;
            result.Alternative = d.Actions[altRow];
            result.AlternativeLabel = altRow < labels.Count ? labels[altRow] : "#" + altRow;
        }

        // Role probability mass (prefer server's richer classification across all legal actions)
        var roleParts = new List<string>();
        var rolePrompt = new List<string>();
        if (pdist?["role_mass"] is JsonArray rm && rm.Count > 0)
        {
            foreach (JsonNode? n in rm.Take(5))
            {
                if (n is not JsonObject ro) continue;
                string rName = zh ? (ro["role_zh"]?.GetValue<string>() ?? "?") : (ro["role_en"]?.GetValue<string>() ?? "?");
                double rp = ReadDouble(ro["prob"]);
                if (rp < 0.01) continue;
                roleParts.Add($"{rName} {rp * 100:0}%");
                rolePrompt.Add($"{rName}: {rp:0.000} (n={ReadInt(ro["count"], 1)})");
            }
        }
        else
        {
            var groups = actions.GroupBy(a => a.Role).Select(g => (Role: g.Key, Prob: g.Sum(a => a.Prob), Count: g.Count())).OrderByDescending(g => g.Prob).ToList();
            foreach (var g in groups.Take(4))
            {
                roleParts.Add($"{g.Role} {g.Prob * 100:0}%");
                rolePrompt.Add($"{g.Role}: {g.Prob:0.000} (n={g.Count})");
            }
        }

        StringBuilder summary = new StringBuilder();
        summary.Append(zh ? $"【{result.ConvictionTag}】(Δz {(margin > 50 ? "唯一" : $"+{margin:0.00}")}) · 有效分支 {effective:0.0}｜" : $"[{result.ConvictionTag}] (Δz {(margin > 50 ? "only" : $"+{margin:0.00}")}) · eff. branches {effective:0.0} | ");
        summary.Append(string.Join(" / ", roleParts));

        // Multi-enemy target focus mass
        if (pdist?["target_mass"] is JsonArray tm && tm.Count >= 2)
        {
            var tParts = new List<string>();
            foreach (JsonNode? n in tm.Take(3))
            {
                if (n is not JsonObject to) continue;
                string nm = to["name"]?.GetValue<string>() ?? "?";
                double tp = ReadDouble(to["prob"]);
                bool kill = to["killable"]?.GetValue<bool>() == true;
                tParts.Add($"{nm}{(kill ? "(可杀)" : "")} {tp * 100:0}%");
            }
            if (tParts.Count > 0)
            {
                summary.Append(zh ? "\n集火权重：" : "\nTarget mass: ").Append(string.Join(" / ", tParts));
            }
        }

        string? guard = reply["ux_guard_reason"]?.GetValue<string>();
        if (!string.IsNullOrEmpty(guard))
        {
            summary.Append(zh ? "\nUXGuard 护航：" : "\nUXGuard override: ").Append(guard);
        }
        result.Summary = summary.ToString();

        // 2. Full HL-Gauss Value Distribution (val_dist)
        StringBuilder promptSb = new StringBuilder();
        string dupTag = (topCopies > 1 || nDistinct < actions.Count)
            ? $", n_distinct_branches={nDistinct}, top1_identical_copies={topCopies}"
            : "";
        promptSb.AppendLine($"Conviction={convKey}, margin_logit={(margin > 50 ? "forced" : margin.ToString("0.00"))}, top3_mass={top3:0.000}, entropy={entropy:0.000}, effective_branches={effective:0.00}{dupTag}");
        promptSb.AppendLine("Role probability distribution: " + string.Join("; ", rolePrompt));
        if (pdist?["target_mass"] is JsonArray tm2 && tm2.Count > 0)
        {
            promptSb.AppendLine("Enemy target probability mass: " + string.Join("; ", tm2.Select(n =>
            {
                if (n is not JsonObject to) return "";
                return $"{to["name"]?.GetValue<string>()} (HP={ReadInt(to["hp"], 0)}/{ReadInt(to["max_hp"], 0)}, inc={ReadInt(to["incoming"], 0)}, killable={to["killable"]?.GetValue<bool>() == true}): {ReadDouble(to["prob"]):0.000}";
            }).Where(s => s.Length > 0)));
        }
        if (!string.IsNullOrEmpty(guard))
        {
            promptSb.AppendLine("UXGuard override reason=" + guard);
        }

        if (reply["val_dist"] is JsonObject vd && vd["available"]?.GetValue<bool>() == true)
        {
            double mean = ReadDouble(vd["mean"]);
            double std = ReadDouble(vd["std"]);
            double skew = ReadDouble(vd["skew"]);
            double q10 = ReadDouble(vd["q10"]);
            double q50 = ReadDouble(vd["q50"]);
            double q90 = ReadDouble(vd["q90"]);
            double pcol = ReadDouble(vd["p_collapse"]);
            double cvar10 = ReadDouble(vd["cvar10"]);
            string risk = vd["risk_profile"]?.GetValue<string>() ?? "steady_grind";
            result.RiskTag = RiskLabel(risk, zh);
            result.Sparkline = BuildSparkline(vd["hist12"] as JsonArray);

            result.ValueDistSummary = zh
                ? $"估值分布【{result.RiskTag}】 {result.Sparkline}\n中位 {q50:+0.00;-0.00;0.00}（下限q10 {q10:+0.00;-0.00;0.00} / 上限q90 {q90:+0.00;-0.00;0.00}，σ={std:0.00}）｜崩盘尾 P(V<0)={pcol * 100:0.0}%｜CVaR10={cvar10:+0.00;-0.00;0.00}"
                : $"Value Dist [{result.RiskTag}] {result.Sparkline}\nmed {q50:+0.00;-0.00;0.00} (q10 {q10:+0.00;-0.00;0.00}..q90 {q90:+0.00;-0.00;0.00}, σ={std:0.00}) | collapse P(V<0)={pcol * 100:0.0}% | CVaR10={cvar10:+0.00;-0.00;0.00}";

            promptSb.AppendLine($"HL-Gauss Value Distribution (51 bins [-0.5, 2.5]): risk_profile={risk}, mean={mean:0.000}, std={std:0.000}, skew={skew:0.00}, q10={q10:0.000}, q50={q50:0.000}, q90={q90:0.000}, P(V<0)={pcol:0.000}, CVaR10={cvar10:0.000}");
        }

        result.Prompt = promptSb.ToString().TrimEnd();
        return result;
    }

    private static string BuildSparkline(JsonArray? hist)
    {
        if (hist == null || hist.Count == 0) return "";
        double max = 0.0;
        double[] vals = new double[hist.Count];
        for (int i = 0; i < hist.Count; i++)
        {
            vals[i] = ReadDouble(hist[i]);
            if (vals[i] > max) max = vals[i];
        }
        if (max <= 1e-6) return "";
        StringBuilder sb = new StringBuilder(vals.Length + 2);
        sb.Append('[');
        for (int i = 0; i < vals.Length; i++)
        {
            int idx = (int)Math.Round((vals[i] / max) * (SparkChars.Length - 1));
            sb.Append(SparkChars[Math.Clamp(idx, 0, SparkChars.Length - 1)]);
        }
        sb.Append(']');
        return sb.ToString();
    }

    public static string ConvictionLabel(string key, bool zh) => key switch
    {
        "forced" => zh ? "唯一合法" : "Forced",
        "locked" => zh ? "铁必选" : "Locked",
        "clear" => zh ? "明确偏好" : "Clear Edge",
        "leaning" => zh ? "温和倾向" : "Leaning",
        "knife_edge" => zh ? "五五开分歧" : "Knife-Edge",
        _ => key,
    };

    public static string RiskLabel(string key, bool zh) => key switch
    {
        "steady_win" => zh ? "稳健优势" : "Steady Win",
        "steady_grind" => zh ? "均衡拉锯" : "Balanced",
        "high_upside" => zh ? "上限爆发型" : "High Upside",
        "fragile_tail" => zh ? "崩盘长尾" : "Fragile Tail",
        "bimodal_gamble" => zh ? "双峰豪赌" : "Bimodal Gamble",
        "critical_danger" => zh ? "濒危高压" : "Critical Risk",
        _ => key,
    };

    private static string Role(Decision d, LegalAction a)
    {
        bool zh = Labels.Chinese;
        if (a.Verb == Verb.PlayCard)
        {
            CardModel card = a.Source.Card;
            if (card.Type == CardType.Attack) return zh ? "进攻/减员" : "Attack";
            if (card.GainsBlock) return zh ? "防御/承伤" : "Defense";
            if (card.Type == CardType.Power) return zh ? "引擎/启动" : "Setup";
            return zh ? "过牌/资源" : "Utility";
        }
        return a.Verb switch
        {
            Verb.EndTurn => zh ? "结束回合" : "End turn",
            Verb.UsePotion => zh ? "药水窗口" : "Potion",
            Verb.DiscardPotion => zh ? "弃药" : "Discard potion",
            Verb.Travel => a.Source.MapPoint.PointType.ToString(),
            Verb.Skip or Verb.Cancel => zh ? "跳过/保牌序" : "Skip",
            Verb.PickOfferCard or Verb.SelectCard => zh ? "抓取组件" : "Card pick",
            Verb.Proceed => zh ? "推进" : "Proceed",
            Verb.ChooseOption when d.Kind == DecisionKind.Rest => zh ? "火堆分配" : "Rest",
            Verb.ChooseOption when d.Kind == DecisionKind.Shop => zh ? "商店投资" : "Shop",
            Verb.ChooseOption when d.Kind == DecisionKind.Treasure => zh ? "拿取遗物" : "Take Relic",
            Verb.ChooseOption when d.Kind == DecisionKind.Bundle => zh ? "拿取卡包" : "Take Bundle",
            _ => zh ? "其他动作" : "Other",
        };
    }

    private static int ReadInt(JsonNode? node, int fallback) => node != null && node.GetValueKind() == System.Text.Json.JsonValueKind.Number ? (int)node : fallback;
    private static double ReadDouble(JsonNode? node) => node == null || node.GetValueKind() == System.Text.Json.JsonValueKind.Null ? 0 : (double)node;
}
