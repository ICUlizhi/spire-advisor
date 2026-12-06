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
    public string AlternativeLabel = "";
    public LegalAction? Alternative;
    public string Prompt = "";

    public static PolicyAnalysis Create(Decision d, IReadOnlyList<string> labels, JsonObject reply)
    {
        bool zh = Labels.Chinese;
        var actions = new List<(int Row, string Label, double Prob, string Role)>();
        if (reply["actions"] is JsonArray raw)
        {
            foreach (JsonObject item in raw.Cast<JsonObject>())
            {
                if (item["banned"]?.GetValue<bool>() == true) continue;
                int row = item["row"]?.GetValue<int>() ?? -1;
                if (row < 0 || row >= d.Actions.Count) continue;
                double prob = item["prob"]?.GetValue<double>() ?? 0;
                string label = row < labels.Count ? labels[row] : "#" + row;
                actions.Add((row, label, prob, Role(d, d.Actions[row])));
            }
        }
        var result = new PolicyAnalysis();
        if (actions.Count == 0) return result;
        string topRole = actions[0].Role;
        var groups = actions.GroupBy(a => a.Role).Select(g => (Role: g.Key, Prob: g.Sum(a => a.Prob))).OrderByDescending(g => g.Prob).ToList();
        double top3 = actions.Take(3).Sum(a => a.Prob);
        double entropy = ReadDouble(reply["entropy"]);
        double effective = Math.Exp(Math.Min(20, entropy));
        StringBuilder summary = new StringBuilder();
        summary.Append(zh ? "当前策略分布：" : "Policy distribution: ")
            .Append(string.Join(" / ", groups.Take(4).Select(g => $"{g.Role} {g.Prob * 100:0}%")));
        summary.Append(zh ? $"；Top3 占 {top3 * 100:0}%，有效分支约 {effective:0.0} 个。" : $"; top3={top3 * 100:0}%, effective branches={effective:0.0}.");
        result.Summary = summary.ToString();
        var alternate = actions.Skip(1).FirstOrDefault(a => a.Role != topRole);
        if (!string.IsNullOrEmpty(alternate.Label))
        {
            result.Alternative = d.Actions[alternate.Row];
            result.AlternativeLabel = alternate.Label;
        }
        result.Prompt = string.Join("\n", groups.Select(g => $"{g.Role}: {g.Prob:0.000}")) + $"\nTop3 mass={top3:0.000}, entropy={entropy:0.000}, effective branches={effective:0.00}";
        string? guard = reply["ux_guard_reason"]?.GetValue<string>();
        if (!string.IsNullOrEmpty(guard))
        {
            result.Summary += (zh ? "\nUXGuard 改选依据：" : "\nUXGuard override: ") + guard;
            result.Prompt += "\nUXGuard override reason=" + guard;
        }
        return result;
    }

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
            Verb.Travel => zh ? a.Source.MapPoint.PointType.ToString() : a.Source.MapPoint.PointType.ToString(),
            Verb.Skip or Verb.Cancel => zh ? "跳过/保牌序" : "Skip",
            Verb.PickOfferCard or Verb.SelectCard => zh ? "抓取组件" : "Card pick",
            Verb.Proceed => zh ? "推进" : "Proceed",
            Verb.ChooseOption when d.Kind == DecisionKind.Rest => zh ? "火堆分配" : "Rest",
            Verb.ChooseOption when d.Kind == DecisionKind.Shop => zh ? "商店投资" : "Shop",
            _ => zh ? "其他动作" : "Other",
        };
    }

    private static double ReadDouble(JsonNode? node) => node == null || node.GetValueKind() == System.Text.Json.JsonValueKind.Null ? 0 : (double)node;
}
