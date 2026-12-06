using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireHost.Driver;

namespace SpireAdvisor.Learning;

public readonly struct LearningExplanation
{
    public readonly string Intent;
    public readonly string Lesson;
    public readonly string Prompt;

    public LearningExplanation(string intent, string lesson, string prompt)
    {
        Intent = intent;
        Lesson = lesson;
        Prompt = prompt;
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

    public static LearningExplanation Create(Decision d, IReadOnlyList<string> labels, JsonObject reply)
    {
        bool zh = Labels.Chinese;
        JsonArray actions = reply["actions"] as JsonArray ?? new JsonArray();
        int topRow = ReadInt(actions.FirstOrDefault()?["row"], -1);
        int secondRow = actions.Count > 1 ? ReadInt(actions[1]?["row"], -1) : -1;
        LegalAction? top = topRow >= 0 && topRow < d.Actions.Count ? d.Actions[topRow] : null;
        LegalAction? second = secondRow >= 0 && secondRow < d.Actions.Count ? d.Actions[secondRow] : null;
        string topLabel = LabelFor(topRow, labels, zh ? "等待推荐" : "Waiting");
        string secondLabel = secondRow >= 0 ? LabelFor(secondRow, labels, "?") : "";
        double topProb = ReadDouble(actions.FirstOrDefault()?["prob"]);
        double secondProb = actions.Count > 1 ? ReadDouble(actions[1]?["prob"]) : 0;
        PolicyAnalysis policy = PolicyAnalysis.Create(d, labels, reply);
        LegalAction? comparison = policy.Alternative ?? second;
        string comparisonLabel = policy.Alternative != null ? policy.AlternativeLabel : secondLabel;

        StringBuilder intent = new StringBuilder();
        intent.Append(zh ? "首选 " : "Top: ").Append(topLabel).Append(' ').Append((topProb * 100).ToString("0.0")).Append('%');
        if (second != null)
        {
            intent.Append(zh ? "｜次选 " : " | Next: ").Append(secondLabel).Append(' ').Append((secondProb * 100).ToString("0.0")).Append('%');
        }
        intent.AppendLine();
        if (!string.IsNullOrEmpty(policy.Summary)) intent.AppendLine(policy.Summary);
        intent.AppendLine(Reason(d, top));
        if (comparison != null)
        {
            intent.Append(zh ? "与其他分支的分歧：" : "Versus the alternative branch: ").AppendLine(Compare(d, top, comparison, topLabel, comparisonLabel));
        }
        double? pwin = ReadNullableDouble(reply["pwin"]);
        double? hp = ReadNullableDouble(reply["hp_pred"]);
        double? value = ReadNullableDouble(reply["value"]);
        double? floors = ReadNullableDouble(reply["floors_pred"]);
        if (pwin.HasValue || hp.HasValue || value.HasValue || floors.HasValue)
        {
            intent.Append(zh ? "模型读数：" : "Model: ");
            if (pwin.HasValue) intent.Append(zh ? $"胜率 {pwin.Value * 100:0.0}%" : $"P(win) {pwin.Value * 100:0.0}%");
            if (value.HasValue) intent.Append($"，V {value.Value:0.000}");
            if (hp.HasValue) intent.Append(zh ? $"，预计战后生命 {hp.Value * 100:0}%" : $", post-combat HP {hp.Value * 100:0}%");
            if (floors.HasValue) intent.Append(zh ? $"，预计剩余 {floors.Value:0.0} 层" : $", floors left {floors.Value:0.0}");
            intent.AppendLine();
        }

        string lesson = ArchetypeLesson(d.Episode?.Run, top, second);
        string prompt = BuildPrompt(d, labels, reply, lesson) + "\nPolicy role distribution:\n" + policy.Prompt;
        return new LearningExplanation(intent.ToString(), lesson, prompt);
    }

    private static string Reason(Decision d, LegalAction? action)
    {
        bool zh = Labels.Chinese;
        if (action == null) return zh ? "等待模型返回当前合法动作。" : "Waiting for legal actions.";
        LegalAction a = action.Value;
        RunState? run = d.Episode?.Run;
        Player? player = run?.Players.FirstOrDefault();
        if (d.Context is CombatContext cc && run != null)
        {
            return CombatReason(cc, run, a);
        }
        switch (a.Verb)
        {
            case Verb.Travel:
            {
                int hp = player?.Creature.CurrentHp ?? 0;
                int maxHp = Math.Max(1, player?.Creature.MaxHp ?? 1);
                int gold = player?.Gold ?? 0;
                MapPointType type = a.Source.MapPoint.PointType;
                return type switch
                {
                    MapPointType.Elite => zh ? $"当前 {hp}/{maxHp} HP、{gold} 金。首选精英是在用这段生命和药水预算换遗物带来的后续上限；若下一场启动慢，应改走次选的低风险节点，而不是硬吃精英。" : $"At {hp}/{maxHp} HP and {gold} gold, the elite trades current resources for relic scaling. Take the safer alternative if your setup is too slow.",
                    MapPointType.RestSite => zh ? $"当前 {hp}/{maxHp} HP。火堆的价值取决于下一战：血量决定能否继续选精英，锻造则应围绕牌组核心，而不是随手升级一张过渡牌。" : $"At {hp}/{maxHp} HP, rest preserves elite routing while smithing should target a build-defining card, not a temporary one.",
                    MapPointType.Shop => zh ? $"当前 {gold} 金。进商店要先确定缺的是引擎组件、删牌还是关键遗物；买不起关键件时，保留金币给后续商店比买过渡牌更重要。" : $"With {gold} gold, shop only for a real engine piece, removal, or a key relic; otherwise preserve gold for a later shop.",
                    MapPointType.Monster => zh ? $"当前 {hp}/{maxHp} HP。普通战提供补组件和药水的机会，但真正的比较是它会不会消耗下一场精英所需的启动资源。" : $"At {hp}/{maxHp} HP, this fight adds pieces and potions, but only if it does not spend the setup resources needed for the next elite.",
                    _ => zh ? "比较后续节点的顺序：恢复能否放在高战损之后，商店能否赶在核心组件成型前，精英是否处于药水与启动条件都允许的窗口。" : "Sequence recovery after likely HP loss, shops before build completion, and elites only with sufficient potions and setup.",
                };
            }
            case Verb.PickOfferCard:
            case Verb.SelectCard:
            {
                CardModel card = a.Source.Card;
                string relation = CardBuildRelation(run, card);
                return zh ? $"候选牌【{Labels.Card(card)}】：{relation}" : $"[{Labels.Card(card)}]: {relation}";
            }
            case Verb.Skip:
            case Verb.Cancel:
            {
                string offers = string.Join("、", d.Actions.Where(x => x.Verb is Verb.PickOfferCard or Verb.SelectCard).Take(3).Select(x => Labels.Card(x.Source.Card)));
                return zh ? $"跳过的是【{offers}】。这不是‘卡组越薄越好’，而是在保护核心回合的装配率；只有这些牌会稀释主轴或增加启动负担时，跳过才成立。" : $"Skipping [{offers}] protects engine assembly only if these cards dilute the main package or slow its setup.";
            }
            case Verb.ChooseOption when d.Kind == DecisionKind.Rest:
            {
                int hp = player?.Creature.CurrentHp ?? 0;
                int maxHp = Math.Max(1, player?.Creature.MaxHp ?? 1);
                string core = CoreCards(run, 2);
                return hp * 2 < maxHp
                    ? (zh ? $"当前仅 {hp}/{maxHp} HP。恢复的意义是保留下一段精英与火堆的选择权；若硬撑去升级【{core}】，下一场可能先失去整局。" : $"At {hp}/{maxHp} HP, healing preserves route options; upgrading [{core}] risks the run before it pays off.")
                    : (zh ? $"当前 {hp}/{maxHp} HP，仍有承受下一场启动战损的空间。优先升级【{core}】这类会影响之后所有战斗的组件，而不是为假设中的风险提前治疗。" : $"At {hp}/{maxHp} HP, upgrading [{core}] has repeated value while healing only addresses a hypothetical risk.");
            }
            case Verb.ChooseOption when d.Kind == DecisionKind.Shop:
            {
                var entry = a.Source.ShopEntry;
                int gold = player?.Gold ?? 0;
                return zh ? $"购买后约剩 {Math.Max(0, gold - entry.Cost)} 金。关键是这件商品能否立即改变构筑方向或后续节点，而不是剩余金币本身；若只是过渡提升，应留给下一次商店。" : $"About {Math.Max(0, gold - entry.Cost)} gold remains. Buy only if this changes the build or later routing, not merely to spend gold.";
            }
            case Verb.EndTurn:
                return zh ? "此时结束回合应理解为保留下一轮的牌序与资源，而不是因为‘没牌可打’。对照剩余手牌与费用，确认跳过的动作确实没有更好的后续分支。" : "Ending now preserves next-turn resources; compare the remaining hand and energy to ensure no stronger follow-up line is skipped.";
            default:
                return zh ? $"【{Labels.Of(d, d.Actions.IndexOf(a))}】的取舍要落到当前资源与下一节点：它若不能改变后续线路、引擎组件或风险窗口，就没有额外学习价值。" : "Evaluate this option by the follow-up line, engine pieces, and risk window it creates.";
        }
    }

    private static string CombatReason(CombatContext cc, RunState run, LegalAction a)
    {
        bool zh = Labels.Chinese;
        Player player = run.Players[0];
        PlayerCombatState? pcs = player.PlayerCombatState;
        int energy = pcs?.Energy ?? 0;
        int incoming = IncomingDamage(cc, player, out int hits);
        int block = player.Creature.Block;
        string hand = pcs == null ? "" : string.Join("、", pcs.Hand.Cards.Select(Labels.Card));
        if (a.Verb == Verb.PlayCard)
        {
            CardModel card = a.Source.Card;
            int cost = EnergyCost(card);
            string follow = FollowUpCards(pcs, card, energy - cost);
            if (card.Type == CardType.Attack)
            {
                Creature? target = a.Target.IsNone ? null : a.Target.Creature;
                string targetState = target == null ? "" : (zh ? $"{target.Name}（{target.CurrentHp} HP / {target.Block} 格挡）" : $"{target.Name} ({target.CurrentHp} HP/{target.Block} block)");
                int damage = BaseVar(card, "Damage");
                string lethal = target != null && damage > 0
                    ? (damage >= target.CurrentHp + target.Block
                        ? (zh ? $"按基础伤害 {damage} 已覆盖目标当前有效生命，具备直接减员条件。" : $"Base damage {damage} reaches the target's effective HP.")
                        : (zh ? $"基础伤害 {damage} 尚不能直接减员，重点是压低它后续的行动价值。" : $"Base damage {damage} is short of immediate removal."))
                    : "";
                return zh
                    ? $"第 {cc.State.RoundNumber} 回合公开意图约 {incoming} 伤害（{hits} 次）。首选【{Labels.Card(card)}】集火 {targetState}：{lethal} 这决定下轮还要不要为该敌人预留防御。{follow}"
                    : $"Incoming is about {incoming} over {hits} attacks. [{Labels.Card(card)}] targets {targetState}. {lethal} This determines whether that enemy still forces defense next turn. {follow}";
            }
            if (card.GainsBlock)
            {
                int gain = BaseVar(card, "Block");
                int before = Math.Max(0, incoming - block);
                int after = Math.Max(0, incoming - block - gain);
                return zh
                    ? $"公开意图约 {incoming}，当前格挡 {block}，未出牌前预计承伤 {before}。【{Labels.Card(card)}】提供约 {gain} 格挡后，理论承伤降至 {after}。它购买的是后续可继续进攻的空间；若 {after} 仍很高，次选的进攻/药水线路可能更好。{follow}"
                    : $"Incoming {incoming}, block {block}: expected HP loss falls from {before} to {after} with [{Labels.Card(card)}]. If {after} remains high, compare the offensive or potion line. {follow}";
            }
            if (card.Type == CardType.Power)
            {
                return zh
                    ? $"第 {cc.State.RoundNumber} 回合、公开意图约 {incoming}。先出【{Labels.Card(card)}】是在用本轮约 {Math.Max(0, incoming - block)} 的承伤空间换后续每回合的引擎收益；关键检查它能否在剩余战斗中收回成本，以及之后每回合是否有足够动作喂给它。{follow}"
                    : $"On turn {cc.State.RoundNumber} with {incoming} incoming, [{Labels.Card(card)}] spends this turn's survivable HP to improve every later turn. Check remaining fight length and whether later hands can feed the engine. {follow}";
            }
            return zh
                ? $"【{Labels.Card(card)}】费用 {cost}，当前能量 {energy}。它改变的是后续牌序与可行动作，而不是单卡评分。{follow}"
                : $"[{Labels.Card(card)}] costs {cost} of {energy}. Its value is the follow-up sequence it enables. {follow}";
        }
        if (a.Verb == Verb.EndTurn)
        {
            string remaining = pcs == null ? "" : string.Join("、", pcs.Hand.Cards.Where(c => c != null).Take(4).Select(Labels.Card));
            return zh
                ? $"当前仍有 {energy} 能量，手牌为【{hand}】。AI 选择结束，说明它不接受剩余动作带来的牌序、费用或资源代价；这里应重点检查【{remaining}】留到下回合是否会形成更完整的出牌序列。"
                : $"With {energy} energy and [{hand}] remaining, the model rejects their costs in favor of a stronger next-turn sequence.";
        }
        if (a.Verb == Verb.UsePotion)
        {
            return zh
                ? $"公开意图约 {incoming}，当前格挡 {block}。这瓶药水是在换后续线路：若能直接改变减员、斩杀或引擎启动时点就值得；若只把承伤推迟一回合，应与次选的永久收益比较。"
                : $"With {incoming} incoming and {block} block, use the potion only if it changes removal, lethal, or engine timing—not merely to delay HP loss.";
        }
        return zh ? $"公开意图约 {incoming}，当前能量 {energy}、格挡 {block}、手牌【{hand}】。比较动作时应看它们如何改变下一轮，而不是只看本回合数值。" : $"Incoming {incoming}, energy {energy}, block {block}, hand [{hand}]. Compare actions by their next-turn consequences.";
    }

    private static string Compare(Decision d, LegalAction? top, LegalAction? second, string topLabel, string secondLabel)
    {
        bool zh = Labels.Chinese;
        if (top == null || second == null) return "";
        LegalAction a = top.Value;
        LegalAction b = second.Value;
        if (a.Verb == Verb.PlayCard && b.Verb == Verb.PlayCard && a.Source.Card == b.Source.Card && !a.Target.Equals(b.Target))
        {
            Creature x = a.Target.Creature;
            Creature y = b.Target.Creature;
            return zh
                ? $"同一张牌打 {x.Name}（{x.CurrentHp} HP）还是 {y.Name}（{y.CurrentHp} HP）。首选是在优化减员顺序；判断依据是各自下一步意图和能否本轮击杀，而不是目标血量越低越机械优先。"
                : $"The same card targets {x.Name} ({x.CurrentHp} HP) or {y.Name} ({y.CurrentHp} HP). Compare their next intents and removal thresholds.";
        }
        if (a.Verb == Verb.PlayCard && b.Verb == Verb.PlayCard)
        {
            return zh
                ? $"【{topLabel}】与【{secondLabel}】代表两条出牌顺序。先检查首选打完后剩余费用能接什么，再检查次选是否会错过减员或引擎启动窗口；不要只比较两张牌的即时伤害。"
                : $"Compare the legal follow-ups and remaining energy after each line, plus removal and engine timing—not just immediate damage.";
        }
        if (a.Verb is Verb.PickOfferCard or Verb.SelectCard && b.Verb is Verb.PickOfferCard or Verb.SelectCard)
        {
            return zh
                ? $"【{topLabel}】与【{secondLabel}】要按现有组件分工比较：一个可能补引擎，另一个可能补启动或防御。若功能重复，优先考虑牌序稀释；若功能互补，才谈得上构筑上限。"
                : "Compare their actual roles in the deck: engine, setup, or defense. Prefer the missing role rather than a generic power rating.";
        }
        if (a.Verb == Verb.Travel && b.Verb == Verb.Travel)
        {
            return zh
                ? $"【{topLabel}】与【{secondLabel}】的区别是后续资源顺序：精英先看启动条件，火堆先看下一战需求，商店先看能否买到真正的构筑组件。"
                : "Compare the resource sequence: elite setup requirements, rest needs for the next fight, and whether the shop offers a real build piece.";
        }
        return zh
            ? $"【{topLabel}】与【{secondLabel}】概率接近时，应保留自己的判断：首选只是模型在整局估值上略占优势，并非唯一可打线路。"
            : "When probabilities are close, the top choice is only a slight model preference, not the only viable line.";
    }

    private static string ArchetypeLesson(RunState? run, LegalAction? top, LegalAction? second)
    {
        bool zh = Labels.Chinese;
        if (run == null || run.Players.Count == 0) return zh ? "开始一局后会分析当前构筑。" : "Build analysis appears after a run starts.";
        Player player = run.Players[0];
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
        StringBuilder sb = new StringBuilder();
        sb.Append(zh ? $"牌组 {player.Deck.Cards.Count} 张。" : $"Deck: {player.Deck.Cards.Count} cards. ");
        if (complete.Count > 0)
        {
            var main = complete[0];
            sb.Append(zh
                ? $"可称【{main.Rule.Name}】：启动件【{string.Join("、", main.Setup)}】，收益件【{string.Join("、", main.Payoff)}】。后续补{main.Rule.Next}。"
                : $"[{main.Rule.Name}] has both setup and payoff pieces. Next: {main.Rule.Next}.");
        }
        else
        {
            sb.Append(zh ? "尚未成型，不贴流派标签。" : "No complete engine; do not assign an archetype yet.");
            foreach (var item in partial.Take(2))
            {
                if (item.Setup.Count > 0)
                {
                    sb.Append(zh ? $" 【{item.Rule.Name}】只有启动件【{string.Join("、", item.Setup)}】，还缺兑现收益。" : $" [{item.Rule.Name}] has setup but no payoff.");
                }
                else
                {
                    sb.Append(zh ? $" 【{item.Rule.Name}】只有收益件【{string.Join("、", item.Payoff)}】，还缺启动手段。" : $" [{item.Rule.Name}] has payoff but no setup.");
                }
            }
        }
        if (top.HasValue && top.Value.Source.Kind == RefKind.Card)
        {
            sb.Append(zh ? "\n本次首选：" + CardBuildRelation(run, top.Value.Source.Card) : "");
            if (second.HasValue && second.Value.Source.Kind == RefKind.Card)
            {
                sb.Append(zh ? "\n次选：" + CardBuildRelation(run, second.Value.Source.Card) : "");
            }
        }
        return sb.ToString();
    }

    private static List<string> MatchingCards(Player player, string[] ids)
    {
        return player.Deck.Cards.Where(c => Matches(c, ids)).Select(Labels.Card).Distinct().Take(3).ToList();
    }

    private static string CardBuildRelation(RunState? run, CardModel card)
    {
        bool zh = Labels.Chinese;
        if (run == null) return Labels.Card(card);
        Player player = run.Players[0];
        foreach (ArchetypeRule rule in Rules)
        {
            bool setup = Matches(card, rule.Setup);
            bool payoff = Matches(card, rule.Payoff);
            if (!setup && !payoff) continue;
            string role = setup ? (zh ? "启动件" : "setup") : (zh ? "收益件" : "payoff");
            bool otherSide = setup ? MatchingCards(player, rule.Payoff).Count > 0 : MatchingCards(player, rule.Setup).Count > 0;
            return zh
                ? $"【{Labels.Card(card)}】是【{rule.Name}】的{role}；另一侧{(otherSide ? "已有组件，可以按完整联动评估" : "尚缺组件，单拿这张还不能称为成型流派")}。"
                : $"[{Labels.Card(card)}] is {role} for [{rule.Name}]; the other side is {(otherSide ? "present" : "missing")}.";
        }
        return zh
            ? $"【{Labels.Card(card)}】未进入已识别的联动。先明确它负责启动、过牌、费用、防御还是收尾，不因为一张泛用强卡就硬归入某个流派。"
            : $"[{Labels.Card(card)}] has no recognized engine link; evaluate its actual role instead of forcing an archetype.";
    }

    private static string FollowUpCards(PlayerCombatState? pcs, CardModel used, int remainingEnergy)
    {
        if (pcs == null) return "";
        string next = string.Join("、", pcs.Hand.Cards.Where(c => c != used && EnergyCost(c) <= remainingEnergy).Take(3).Select(Labels.Card));
        return Labels.Chinese
            ? $" 出后约剩 {Math.Max(0, remainingEnergy)} 能量，可继续接【{next}】；若只能留下无法形成联动的低费动作，首选的价值也要重新评估。"
            : $" About {Math.Max(0, remainingEnergy)} energy remains for [{next}].";
    }

    private static int IncomingDamage(CombatContext cc, Player player, out int hits)
    {
        int total = 0;
        hits = 0;
        foreach (Creature enemy in cc.Creatures.Where(c => c.IsEnemy && c.IsAlive))
        {
            if (enemy.Monster == null) continue;
            foreach (AbstractIntent intent in enemy.Monster.NextMove.Intents)
            {
                if (intent is not AttackIntent attack) continue;
                try
                {
                    int single = Math.Max(0, attack.GetSingleDamage(new[] { player.Creature }, enemy));
                    int repeats = Math.Max(1, attack.Repeats);
                    total += single * repeats;
                    hits += repeats;
                }
                catch { }
            }
        }
        return total;
    }

    private static int EnergyCost(CardModel card)
    {
        try { return Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.Local)); }
        catch { return 0; }
    }

    private static int BaseVar(CardModel card, string name)
    {
        try
        {
            dynamic vars = card.DynamicVars;
            dynamic value = name == "Damage" ? vars.Damage : vars.Block;
            return Math.Max(0, (int)value.BaseValue);
        }
        catch { return 0; }
    }

    private static string CoreCards(RunState? run, int count)
    {
        if (run == null) return "?";
        IEnumerable<CardModel> cards = run.Players[0].Deck.Cards.Where(c => c.Type == CardType.Power);
        if (!cards.Any()) cards = run.Players[0].Deck.Cards.Where(c => c.Id.Entry.Contains("STRIKE") == false && c.Id.Entry.Contains("DEFEND") == false);
        return string.Join("、", cards.Take(count).Select(Labels.Card));
    }

    private static bool Matches(CardModel card, string[] keys)
    {
        string id = card.Id.Entry.ToUpperInvariant();
        return keys.Any(k => id.Contains(k, StringComparison.Ordinal));
    }

    private static string LabelFor(int row, IReadOnlyList<string> labels, string fallback) => row >= 0 && row < labels.Count ? labels[row] : fallback;

    private static string BuildPrompt(Decision d, IReadOnlyList<string> labels, JsonObject reply, string lesson)
    {
        bool zh = Labels.Chinese;
        RunState? run = d.Episode?.Run;
        StringBuilder sb = new StringBuilder();
        sb.AppendLine(zh
            ? "你是《杀戮尖塔2》高手教练。读者不需要基础规则科普，也不接受‘调整节奏、提高协同、换取后续收益’这类没有具体对象的空话。必须引用局面中的具体牌名、目标、费用、HP、公开意图、手牌和首选/次选，分析未来 2–4 回合与后续楼层的可执行线路。输出：1 首选动作后应接什么及为什么；2 首选与次选分别会错过什么；3 可量化的风险与替代线；4 当前构筑缺的具体组件。不要声称读取隐藏信息或保证绝对最优，控制在 700 字内。"
            : "Coach an expert using concrete card names, targets, costs, HP, intents, hand, and runner-up choices. Give executable follow-up lines for the next 2–4 turns and later floors, explicit tradeoffs, measurable risks, and missing build pieces. Avoid generic tempo/synergy language and basic rules.");
        sb.AppendLine("Decision: " + Labels.Kind(d.Kind));
        if (run != null)
        {
            Player p = run.Players[0];
            sb.AppendLine($"Character={Labels.CharacterName(p.Character.Id.Entry)}, Act={run.CurrentActIndex + 1}, Floor={run.TotalFloor}, Ascension={run.AscensionLevel}, HP={p.Creature.CurrentHp}/{p.Creature.MaxHp}, Gold={p.Gold}");
            sb.AppendLine("Deck=" + string.Join(", ", p.Deck.Cards.Select(Labels.Card)));
            sb.AppendLine("Relics=" + string.Join(", ", p.Relics.Select(r => CleanText(r.Title))));
        }
        if (d.Context is CombatContext cc)
        {
            var pcs = run?.Players[0].PlayerCombatState;
            sb.AppendLine($"Combat turn={cc.State.RoundNumber}, Energy={pcs?.Energy}, Block={run?.Players[0].Creature.Block}");
            if (pcs != null) sb.AppendLine("Hand=" + string.Join(", ", pcs.Hand.Cards.Select(Labels.Card)));
            if (run != null) sb.AppendLine("Public incoming damage estimate=" + IncomingDamage(cc, run.Players[0], out int hits) + $" over {hits} attacks");
            foreach (var creature in cc.Creatures.Where(c => c.IsEnemy && c.IsAlive))
            {
                string intents = creature.Monster == null ? "" : string.Join("/", creature.Monster.NextMove.Intents.Select(IntentText));
                sb.AppendLine($"Enemy={creature.Name}, HP={creature.CurrentHp}/{creature.MaxHp}, Block={creature.Block}, Intent={intents}");
            }
        }
        sb.AppendLine("Ranked actions:");
        if (reply["actions"] is JsonArray actions)
        {
            foreach (var a in actions.Take(5))
            {
                int row = ReadInt(a?["row"], -1);
                sb.AppendLine($"- {LabelFor(row, labels, "?")}: probability={ReadDouble(a?["prob"]):0.000}, delta_logit={ReadDouble(a?["delta_logit"]):0.00}");
            }
        }
        sb.AppendLine($"PWin={ReadNullableDouble(reply["pwin"])?.ToString("0.000") ?? "unknown"}, Value={ReadNullableDouble(reply["value"])?.ToString("0.000") ?? "unknown"}, PostCombatHP={ReadNullableDouble(reply["hp_pred"])?.ToString("0.000") ?? "unknown"}");
        sb.AppendLine("Local build observation: " + lesson);
        return sb.ToString();
    }

    private static string IntentText(AbstractIntent intent) => intent is AttackIntent attack ? $"{intent.IntentType} x{attack.Repeats}" : intent.IntentType.ToString();

    private static string CleanText(LocString? text)
    {
        if (text == null || text.IsEmpty) return "?";
        string raw;
        try { raw = text.GetFormattedText(); }
        catch { raw = text.LocEntryKey ?? "?"; }
        StringBuilder sb = new StringBuilder(raw.Length);
        int depth = 0;
        foreach (char ch in raw)
        {
            if (ch == '[') depth++;
            else if (ch == ']' && depth > 0) depth--;
            else if (depth == 0) sb.Append(ch);
        }
        return sb.ToString().Trim();
    }

    private static int ReadInt(JsonNode? node, int fallback) => node != null && node.GetValueKind() == System.Text.Json.JsonValueKind.Number ? (int)node : fallback;
    private static double ReadDouble(JsonNode? node) => ReadNullableDouble(node) ?? 0;
    private static double? ReadNullableDouble(JsonNode? node) => node == null || node.GetValueKind() == System.Text.Json.JsonValueKind.Null ? null : (double)node;
}
