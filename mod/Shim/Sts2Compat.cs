using System;
using System.Collections.Generic;
using System.Linq.Expressions;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;

namespace SpireHost.Driver;

/// <summary>
/// Runtime & compile-time compatibility shims between STS2 v0.114.0 and v0.115.0 so a single SpireAdvisor.dll
/// builds cleanly and runs identically on both beta patches with zero per-call reflection overhead.
/// </summary>
internal static class Sts2Compat
{
    private static readonly Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>> s_damagePreview;
    private static readonly Func<Player, CardTag, bool> s_hasMelody;
    private static readonly Func<Player, bool> s_hasChoMelody;
    private static readonly Func<Player, bool> s_hasKiMelody;
    private static readonly Func<ConductorsBaton, bool> s_batonArmed;

    static Sts2Compat()
    {
        s_damagePreview = BuildDamagePreviewDelegate();
        s_hasMelody = BindMelodyTagDelegate();
        s_hasChoMelody = BindMelodyFlagDelegate("HasChoMelody", "PlayedChoThisTurn");
        s_hasKiMelody = BindMelodyFlagDelegate("HasKiMelody", "PlayedKiThisTurn");
        s_batonArmed = BuildBatonArmedDelegate();
    }

    public static List<DamageResult> GetDamageResultsPreview(
        IRunState runState,
        ICombatState? combatState,
        Creature target,
        decimal damage,
        ValueProp props,
        Creature? dealer,
        CardModel? cardSource) =>
        s_damagePreview(runState, combatState, target, damage, props, dealer, cardSource);

    public static bool HasMelody(Player player, CardTag tag) => s_hasMelody(player, tag);

    public static bool HasChoMelody(Player player) => s_hasChoMelody(player);

    public static bool HasKiMelody(Player player) => s_hasKiMelody(player);

    public static bool ConductorsBatonArmed(ConductorsBaton baton) => s_batonArmed(baton);

    private static Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>> BuildDamagePreviewDelegate()
    {
        MethodInfo? mi = null;
        foreach (MethodInfo m in typeof(CreatureCmd).GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static))
        {
            if (m.Name == "GetDamageResultsPreview")
            {
                mi = m;
                break;
            }
        }
        if (mi == null)
        {
            return static (_, _, _, _, _, _, _) => new List<DamageResult>();
        }
        ParameterInfo[] ps = mi.GetParameters();
        var pRun = Expression.Parameter(typeof(IRunState), "runState");
        var pCombat = Expression.Parameter(typeof(ICombatState), "combatState");
        var pTarget = Expression.Parameter(typeof(Creature), "target");
        var pDmg = Expression.Parameter(typeof(decimal), "damage");
        var pProps = Expression.Parameter(typeof(ValueProp), "props");
        var pDealer = Expression.Parameter(typeof(Creature), "dealer");
        var pCard = Expression.Parameter(typeof(CardModel), "cardSource");
        if (ps.Length == 7)
        {
            var call = Expression.Call(mi, pRun, pCombat, pTarget, pDmg, pProps, pDealer, pCard);
            return Expression.Lambda<Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>>(
                call, pRun, pCombat, pTarget, pDmg, pProps, pDealer, pCard).Compile();
        }
        if (ps.Length == 8)
        {
            // v0.115.0+: 8th parameter is DamagePreviewTiming (Immediate = 1).
            Type timingType = ps[7].ParameterType;
            object timingVal = timingType.IsEnum ? Enum.ToObject(timingType, 1) : Activator.CreateInstance(timingType)!;
            var call = Expression.Call(mi, pRun, pCombat, pTarget, pDmg, pProps, pDealer, pCard, Expression.Constant(timingVal, timingType));
            return Expression.Lambda<Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>>(
                call, pRun, pCombat, pTarget, pDmg, pProps, pDealer, pCard).Compile();
        }
        return static (_, _, _, _, _, _, _) => new List<DamageResult>();
    }

    private static Func<Player, CardTag, bool> BindMelodyTagDelegate()
    {
        MethodInfo? mi = typeof(MelodyCmd).GetMethod("HasMelody", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static, new[] { typeof(Player), typeof(CardTag) })
            ?? typeof(MelodyCmd).GetMethod("PlayedThisTurn", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static, new[] { typeof(Player), typeof(CardTag) });
        if (mi != null)
        {
            return (Func<Player, CardTag, bool>)Delegate.CreateDelegate(typeof(Func<Player, CardTag, bool>), mi);
        }
        return static (_, _) => false;
    }

    private static Func<Player, bool> BindMelodyFlagDelegate(string v115Name, string v114Name)
    {
        MethodInfo? mi = typeof(MelodyCmd).GetMethod(v115Name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static, new[] { typeof(Player) })
            ?? typeof(MelodyCmd).GetMethod(v114Name, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static, new[] { typeof(Player) });
        if (mi != null)
        {
            return (Func<Player, bool>)Delegate.CreateDelegate(typeof(Func<Player, bool>), mi);
        }
        return static _ => false;
    }

    private static Func<ConductorsBaton, bool> BuildBatonArmedDelegate()
    {
        FieldInfo? fBool = typeof(ConductorsBaton).GetField("_triggeredThisTurn", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
        if (fBool != null && fBool.FieldType == typeof(bool))
        {
            var p = Expression.Parameter(typeof(ConductorsBaton), "b");
            return Expression.Lambda<Func<ConductorsBaton, bool>>(Expression.Not(Expression.Field(p, fBool)), p).Compile();
        }
        FieldInfo? fSet = typeof(ConductorsBaton).GetField("_triggeredCompletions", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
        PropertyInfo? pCount = fSet?.FieldType.GetProperty("Count");
        if (fSet != null && pCount != null)
        {
            var p = Expression.Parameter(typeof(ConductorsBaton), "b");
            var setExpr = Expression.Field(p, fSet);
            var isNull = Expression.Equal(setExpr, Expression.Constant(null, fSet.FieldType));
            var zeroCount = Expression.Equal(Expression.Property(setExpr, pCount), Expression.Constant(0));
            return Expression.Lambda<Func<ConductorsBaton, bool>>(Expression.OrElse(isNull, zeroCount), p).Compile();
        }
        return static _ => false;
    }
}
