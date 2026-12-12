using System;
using System.Collections.Generic;
using System.Text;
using Godot;
using SpireAdvisor.Decisions;
using SpireAdvisor.Learning;

namespace SpireAdvisor.Ui;

public sealed class LearningPanel
{
    private readonly CanvasLayer _layer;
    private readonly Panel _panel;
    private readonly VBoxContainer _root;
    private readonly HBoxContainer _tabBar;
    private readonly Button[] _tabButtons = new Button[4];
    private readonly ScrollContainer _scroll;
    private readonly VBoxContainer _body;

    // Compact summary & always-visible last-move review flash
    private readonly Label _titleLabel;
    private readonly Label _summary;
    private readonly Label _reviewBanner;

    // Tab 0: High-level Intent, Distributions, Counterfactuals, Causal Ablation
    private readonly VBoxContainer _tabIntent;
    private readonly Label _deepBadge;
    private readonly Button _reExplainBtn;
    private readonly Button _copyIntentBtn;
    private readonly HFlowContainer _compareBar;
    private readonly Label _intentLabel;

    // Tab 1: Post-Move Review & Run Key Divergences
    private readonly VBoxContainer _tabReview;
    private readonly Label _reviewScorecardLabel;
    private readonly Button _revPrevBtn;
    private readonly Button _revNextBtn;
    private readonly Button _revWorstBtn;
    private readonly Button _exportReviewBtn;
    private readonly Label _reviewTargetHeader;
    private readonly Label _reviewLatestLabel;
    private readonly Label _reviewHistoryLabel;
    private readonly Button _kimiReviewBtn;

    // Tab 2: Build, Brick Odds & Archetype
    private readonly VBoxContainer _tabBuild;
    private readonly Label _buildLabel;

    // Tab 3: On-Demand Kimi Grandmaster Coaching
    private readonly VBoxContainer _tabKimi;
    private readonly Button _kimiFastBtn;
    private readonly Button _kimiDeepBtn;
    private readonly Button _kimiDivBtn;
    private readonly Button _copyKimiBtn;
    private readonly Label _kimiStatus;
    private readonly Label _kimiText;

    private readonly Button _blindButton;
    private readonly Button _expandButton;
    private readonly float _scale;
    private readonly Vector2 _savedPos;
    private bool _dragging;
    private Vector2 _dragOffset;
    private bool _positioned;
    private bool _expanded;
    private int _activeTab;
    private bool _blindMode;
    private int _divergenceCount;
    private StepReviewEntry? _latestReview;
    private readonly List<StepReviewEntry> _divergences = new List<StepReviewEntry>();
    private int _selectedDivIndex = -1;

    public Action? CloseRequested;
    public Action? OpenSettingsRequested;
    public Action? BlindToggleRequested;
    public Action? DeepExplainRequested;
    public Action<int>? CompareBranchRequested;
    public Action<bool>? KimiRequested; // bool deep
    public Action<StepReviewEntry?, bool?>? KimiReviewRequested; // explicit divergence (or null=default), deep override (or null=config)
    public Action? ExportReviewRequested;
    public Action<Vector2>? Moved;
    public bool Visible => _layer.Visible;

    private StepReviewEntry? ActiveReviewTarget =>
        (_selectedDivIndex >= 0 && _selectedDivIndex < _divergences.Count)
            ? _divergences[_selectedDivIndex]
            : _latestReview;

    public LearningPanel(Node parent, float scale, Vector2 savedPos)
    {
        _scale = Math.Clamp(scale, 0.65f, 1.8f);
        _savedPos = savedPos;
        bool zh = Labels.Chinese;
        _layer = new CanvasLayer { Layer = 92, Name = "SpireAdvisorLearning", Visible = false };
        parent.AddChild(_layer);

        _panel = new Panel
        {
            MouseFilter = Control.MouseFilterEnum.Stop,
            SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin,
            SizeFlagsVertical = Control.SizeFlags.ShrinkBegin,
            ClipContents = true,
        };
        StyleBoxFlat box = new StyleBoxFlat
        {
            BgColor = new Color(0.042f, 0.062f, 0.078f, 0.95f),
            BorderColor = new Color(Hud.Good, 0.88f),
            ShadowColor = new Color(0, 0, 0, 0.60f),
            ShadowSize = (int)(14 * _scale),
        };
        box.SetBorderWidthAll(Math.Max(1, (int)(2 * _scale)));
        box.SetCornerRadiusAll((int)(10 * _scale));
        box.SetContentMarginAll(12 * _scale);
        _panel.AddThemeStyleboxOverride("panel", box);
        _layer.AddChild(_panel);

        _root = new VBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin,
            SizeFlagsVertical = Control.SizeFlags.ShrinkBegin,
        };
        _root.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _panel.AddChild(_root);

        // ---- Header Row ----
        HBoxContainer head = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        head.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _root.AddChild(head);
        _titleLabel = MakeLabel(head, zh ? "◎ 高阶学习" : "◎ Grandmaster Coach", 14, Hud.Good, true);
        Control spacer = new Control { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        head.AddChild(spacer);
        MakeLabel(head, "F5", 11, Hud.GoldDim);
        _blindButton = MakeButton(head, zh ? "盲练" : "Blind", Hud.Gold);
        _blindButton.Pressed += () => BlindToggleRequested?.Invoke();
        _expandButton = MakeButton(head, zh ? "展开" : "Open", Hud.Good);
        _expandButton.Pressed += ToggleExpanded;
        Button close = MakeButton(head, "✕", Hud.Gold);
        close.Pressed += () =>
        {
            _layer.Visible = false;
            CloseRequested?.Invoke();
        };

        // ---- Always-visible Post-Move Review Banner (hidden when empty) ----
        _reviewBanner = MakeLabel(_root, "", 12, Hud.Gold, true);
        _reviewBanner.Visible = false;

        // ---- Compact Summary (visible when collapsed) ----
        _summary = MakeLabel(_root, zh ? "等待当前推荐…" : "Waiting for recommendation…", 12, Hud.Cream);

        // ---- Tab Bar (visible when expanded) ----
        _tabBar = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _tabBar.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _root.AddChild(_tabBar);
        string[] tabNames = zh
            ? new[] { "高阶意图", "复盘(0)", "构筑", "Kimi教练" }
            : new[] { "Intent", "Review(0)", "Build", "Kimi" };
        for (int i = 0; i < 4; i++)
        {
            int tabIdx = i;
            Button tb = MakeButton(_tabBar, tabNames[i], i == 0 ? Hud.Good : Hud.Gold);
            tb.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            tb.Pressed += () => SelectTab(tabIdx);
            _tabButtons[i] = tb;
        }

        // ---- Scrollable Expanded Body ----
        _scroll = new ScrollContainer
        {
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
            VerticalScrollMode = ScrollContainer.ScrollMode.Auto,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Pass,
            Visible = false,
        };
        _root.AddChild(_scroll);
        _body = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        _body.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _scroll.AddChild(_body);

        // Tab 0: Intent & Distributions
        _tabIntent = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        _tabIntent.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _body.AddChild(_tabIntent);
        HBoxContainer intentTools = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        intentTools.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _tabIntent.AddChild(intentTools);
        _deepBadge = MakeLabel(intentTools, zh ? "即时分布就绪" : "Instant dist ready", 11, Hud.Muted);
        _deepBadge.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _reExplainBtn = MakeButton(intentTools, zh ? "↻ 反事实/因果归因" : "↻ Deep Explain", Hud.Good);
        _reExplainBtn.Pressed += () => DeepExplainRequested?.Invoke();
        _copyIntentBtn = MakeButton(intentTools, zh ? "📋 复制" : "📋 Copy", Hud.Cream);
        _copyIntentBtn.Pressed += () => CopyToClipboard(_intentLabel?.Text ?? "", _copyIntentBtn);
        _compareBar = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false,
        };
        _compareBar.AddThemeConstantOverride("h_separation", (int)(5 * _scale));
        _compareBar.AddThemeConstantOverride("v_separation", (int)(4 * _scale));
        _tabIntent.AddChild(_compareBar);
        _intentLabel = MakeLabel(_tabIntent, "", 13, Hud.Cream);

        // Tab 1: Post-Move Review & Divergences
        _tabReview = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _tabReview.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _body.AddChild(_tabReview);
        _reviewScorecardLabel = MakeLabel(_tabReview, zh ? "本局统计：尚无出手记录" : "Run accuracy: no moves recorded yet", 12, Hud.Good, true);
        HBoxContainer revNav = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        revNav.AddThemeConstantOverride("separation", (int)(4 * _scale));
        _tabReview.AddChild(revNav);
        _revPrevBtn = MakeButton(revNav, zh ? "◀ 上条" : "◀ Prev", Hud.Gold);
        _revPrevBtn.Disabled = true;
        _revPrevBtn.Pressed += () => StepSelectedDivergence(-1);
        _revNextBtn = MakeButton(revNav, zh ? "▶ 下条" : "▶ Next", Hud.Gold);
        _revNextBtn.Disabled = true;
        _revNextBtn.Pressed += () => StepSelectedDivergence(1);
        _revWorstBtn = MakeButton(revNav, zh ? "🔥 最大失误" : "🔥 Worst", Hud.Bad);
        _revWorstBtn.Disabled = true;
        _revWorstBtn.Pressed += SelectWorstDivergence;
        _exportReviewBtn = MakeButton(revNav, zh ? "💾 导出复盘" : "💾 Export", Hud.Cream);
        _exportReviewBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _exportReviewBtn.Pressed += () => ExportReviewRequested?.Invoke();

        HBoxContainer revTools = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        revTools.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _tabReview.AddChild(revTools);
        _kimiReviewBtn = MakeButton(revTools, zh ? "🔍 Kimi 复盘上步分歧" : "🔍 Kimi Review Divergence", Hud.Gold);
        _kimiReviewBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _kimiReviewBtn.Pressed += () =>
        {
            SelectTab(3);
            KimiReviewRequested?.Invoke(ActiveReviewTarget, null);
        };
        _reviewTargetHeader = MakeLabel(_tabReview, zh ? "上一步复盘" : "Last Move Review", 12, Hud.Gold, true);
        _reviewLatestLabel = MakeLabel(_tabReview, zh ? "出手一步后，此处会立即给出评级与实测 Δ胜率 / Δq10。" : "Make a move to see realized ΔP(Win), ΔV, Δq10, and move grade.", 13, Hud.Cream);
        _tabReview.AddChild(new HSeparator { MouseFilter = Control.MouseFilterEnum.Ignore });
        MakeLabel(_tabReview, zh ? "本局关键分歧榜" : "Run Key Divergences", 12, Hud.Gold, true);
        _reviewHistoryLabel = MakeLabel(_tabReview, zh ? "暂无重大分歧，发挥很稳。" : "No major divergences recorded yet.", 12, Hud.Muted);

        // Tab 2: Build & Deck Diagnostics
        _tabBuild = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _tabBuild.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _body.AddChild(_tabBuild);
        _buildLabel = MakeLabel(_tabBuild, "", 13, Hud.Cream);

        // Tab 3: Kimi Grandmaster Coach
        _tabKimi = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        _tabKimi.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _body.AddChild(_tabKimi);
        HBoxContainer kimiRow1 = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        kimiRow1.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _tabKimi.AddChild(kimiRow1);
        _kimiFastBtn = MakeButton(kimiRow1, zh ? "⚡ Kimi 速解" : "⚡ Fast Coach", Hud.Good);
        _kimiFastBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _kimiFastBtn.Pressed += () => KimiRequested?.Invoke(false);
        _kimiDeepBtn = MakeButton(kimiRow1, zh ? "🧠 深度推演" : "🧠 Deep Think", Hud.Gold);
        _kimiDeepBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _kimiDeepBtn.Pressed += () => KimiRequested?.Invoke(true);
        HBoxContainer kimiRow2 = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        kimiRow2.AddThemeConstantOverride("separation", (int)(5 * _scale));
        _tabKimi.AddChild(kimiRow2);
        _kimiDivBtn = MakeButton(kimiRow2, zh ? "🔍 复盘上步分歧" : "🔍 Review Last Move", Hud.Gold);
        _kimiDivBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _kimiDivBtn.Pressed += () => KimiReviewRequested?.Invoke(ActiveReviewTarget, null);
        _copyKimiBtn = MakeButton(kimiRow2, zh ? "📋 复制" : "📋 Copy", Hud.Cream);
        _copyKimiBtn.Pressed += () => CopyToClipboard(_kimiText?.Text ?? "", _copyKimiBtn);
        Button settingsBtn = MakeButton(kimiRow2, zh ? "⚙ Token (F11)" : "⚙ Token (F11)", Hud.Cream);
        settingsBtn.Pressed += () => OpenSettingsRequested?.Invoke();

        _kimiStatus = MakeLabel(_tabKimi, "", 12, Hud.Mid);
        _kimiText = MakeLabel(_tabKimi, zh
            ? "点击「⚡ Kimi 速解」（流式直出）或「🧠 深度推演」（含推理链）结合全概率分布、反事实 Δ胜率、因果归因与真实卡牌文本生成高阶讲解；不会自动上传或扣费。"
            : "Click Fast (streaming) or Deep Think (with reasoning) for grounded grandmaster coaching using all distributions, counterfactuals, causal drivers, and exact card texts.",
            13, Hud.Muted);

        _panel.GuiInput += OnGuiInput;
        SelectTab(0);
    }

    public void SetEnabled(bool enabled)
    {
        _layer.Visible = enabled;
        if (enabled) FitToViewport();
    }

    public void SetBlindMode(bool blind)
    {
        _blindMode = blind;
        bool zh = Labels.Chinese;
        _titleLabel.Text = blind
            ? (zh ? "◎ 高阶学习 · 盲练" : "◎ Coach · Blind Quiz")
            : (zh ? "◎ 高阶学习" : "◎ Grandmaster Coach");
        _blindButton.Text = blind ? (zh ? "盲练:开" : "Blind:ON") : (zh ? "盲练" : "Blind");
        Color bAccent = blind ? Hud.Good : Hud.Gold;
        _blindButton.AddThemeColorOverride("font_color", bAccent);
        StyleBoxFlat st = new StyleBoxFlat
        {
            BgColor = blind ? new Color(Hud.Good, 0.22f) : new Color(Hud.Gold, 0.10f),
            BorderColor = new Color(bAccent, blind ? 0.85f : 0.48f),
        };
        st.SetBorderWidthAll(1);
        st.SetCornerRadiusAll((int)(5 * _scale));
        st.SetContentMarginAll(5 * _scale);
        _blindButton.AddThemeStyleboxOverride("normal", st);
        FitToViewport();
    }

    public void Toggle() => SetEnabled(!Visible);

    private void ToggleExpanded()
    {
        _expanded = !_expanded;
        _tabBar.Visible = _expanded;
        _scroll.Visible = _expanded;
        _summary.Visible = !_expanded;
        _expandButton.Text = Labels.Chinese ? (_expanded ? "收起" : "展开") : (_expanded ? "Close" : "Open");
        FitToViewport();
    }

    public void SelectTab(int index)
    {
        _activeTab = Math.Clamp(index, 0, 3);
        _tabIntent.Visible = _activeTab == 0;
        _tabReview.Visible = _activeTab == 1;
        _tabBuild.Visible = _activeTab == 2;
        _tabKimi.Visible = _activeTab == 3;
        for (int i = 0; i < 4; i++)
        {
            Color accent = i == _activeTab ? Hud.Good : Hud.GoldDim;
            _tabButtons[i].AddThemeColorOverride("font_color", accent);
            StyleBoxFlat st = new StyleBoxFlat
            {
                BgColor = i == _activeTab ? new Color(Hud.Good, 0.22f) : new Color(Hud.Gold, 0.06f),
                BorderColor = new Color(accent, i == _activeTab ? 0.85f : 0.35f),
            };
            st.SetBorderWidthAll(1);
            st.SetCornerRadiusAll((int)(5 * _scale));
            st.SetContentMarginAll(5 * _scale);
            _tabButtons[i].AddThemeStyleboxOverride("normal", st);
        }
        _scroll.ScrollVertical = 0;
        FitToViewport();
    }

    public void SetExplanation(LearningExplanation exp, bool deepPending)
    {
        bool zh = Labels.Chinese;
        if (_blindMode)
        {
            _summary.Text = zh
                ? "盲练模式：先自主决策，出手后自动揭晓评级、Δ胜率与分歧原因（展开可偷看）。"
                : "Blind Quiz: decide first; grade & ΔP(Win) reveal right after you act (expand to peek).";
        }
        else
        {
            _summary.Text = exp.CompactHeadline;
        }
        _intentLabel.Text = exp.Intent;
        _buildLabel.Text = exp.Build;
        _copyIntentBtn.Text = zh ? "📋 复制" : "📋 Copy";
        RebuildCompareBar(exp.CompareBranches, zh);
        if (deepPending)
        {
            _deepBadge.Text = zh ? "⟳ 正在计算反事实 Δ胜率 与 因果屏蔽归因…" : "⟳ Computing counterfactuals & causal ablation…";
            _deepBadge.AddThemeColorOverride("font_color", Hud.Gold);
        }
        else if (exp.HasDeepExplain)
        {
            _deepBadge.Text = zh
                ? $"✓ 深度归因已就绪（反事实+因果+注意力 · {exp.ExplainMs:0}ms）"
                : $"✓ Deep explain ready ({exp.ExplainMs:0}ms)";
            _deepBadge.AddThemeColorOverride("font_color", Hud.Good);
        }
        else
        {
            _deepBadge.Text = zh ? "即时全分布已就绪（可点击右侧计算反事实与因果归因）" : "Instant distributions ready (click Deep Explain)";
            _deepBadge.AddThemeColorOverride("font_color", Hud.Muted);
        }
        FitToViewport();
    }

    private void RebuildCompareBar(IReadOnlyList<CompareBranchOption> branches, bool zh)
    {
        foreach (Node child in _compareBar.GetChildren())
        {
            _compareBar.RemoveChild(child);
            child.QueueFree();
        }
        if (branches == null || branches.Count == 0)
        {
            _compareBar.Visible = false;
            return;
        }
        _compareBar.Visible = true;
        Label prefix = MakeLabel(_compareBar, zh ? "对比分支:" : "Compare vs:", 11, Hud.Muted);
        prefix.AutowrapMode = TextServer.AutowrapMode.Off;
        prefix.SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin;
        prefix.VerticalAlignment = VerticalAlignment.Center;
        foreach (CompareBranchOption opt in branches)
        {
            int targetRow = opt.Row;
            string txt = opt.Copies > 1
                ? $"{opt.ShortLabel}×{opt.Copies} {opt.Prob * 100:0}%"
                : $"{opt.ShortLabel} {opt.Prob * 100:0}%";
            Color accent = opt.IsSelected ? Hud.Good : Hud.Gold;
            Button btn = MakeButton(_compareBar, txt, accent);
            btn.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(11 * _scale)));
            StyleBoxFlat st = new StyleBoxFlat
            {
                BgColor = opt.IsSelected ? new Color(Hud.Good, 0.24f) : new Color(Hud.Gold, 0.08f),
                BorderColor = new Color(accent, opt.IsSelected ? 0.90f : 0.45f),
            };
            st.SetBorderWidthAll(1);
            st.SetCornerRadiusAll((int)(5 * _scale));
            st.SetContentMarginAll(4 * _scale);
            btn.AddThemeStyleboxOverride("normal", st);
            btn.Pressed += () => CompareBranchRequested?.Invoke(targetRow);
        }
    }

    public void SetDecisionChangedResetKimi()
    {
        bool zh = Labels.Chinese;
        _kimiFastBtn.Disabled = false;
        _kimiDeepBtn.Disabled = false;
        _kimiDivBtn.Disabled = false;
        _kimiReviewBtn.Disabled = false;
        _kimiText.Text = zh
            ? "局面已更新。点击「⚡ Kimi 速解」或「🧠 深度推演」按需生成讲解。"
            : "Decision updated. Click Fast Coach or Deep Think on demand.";
        _kimiStatus.Text = "";
        _scroll.ScrollVertical = 0;
    }

    public void SetStepReview(StepReviewEntry latest, IReadOnlyList<StepReviewEntry> keyDivergences, RunReviewStats stats)
    {
        bool zh = Labels.Chinese;
        _latestReview = latest;
        _divergences.Clear();
        _divergences.AddRange(keyDivergences);
        _selectedDivIndex = -1;
        _divergenceCount = _divergences.Count;
        _tabButtons[1].Text = zh ? $"复盘({_divergenceCount})" : $"Review({_divergenceCount})";
        _reviewScorecardLabel.Text = stats.Format(zh);
        _exportReviewBtn.Text = zh ? "💾 导出复盘" : "💾 Export";

        _reviewBanner.Visible = true;
        _reviewBanner.Text = (zh ? "上步：" : "Last: ") + latest.SummaryLine;
        Color bannerColor = latest.Grade switch
        {
            "top" => Hud.Good,
            "book" => new Color(0.55f, 0.88f, 0.98f),
            "inaccuracy" => Hud.Gold,
            "mistake" => new Color(1.0f, 0.65f, 0.25f),
            "blunder" => Hud.Bad,
            _ => Hud.Cream,
        };
        _reviewBanner.AddThemeColorOverride("font_color", bannerColor);

        RefreshReviewSelection();
        FitToViewport();
    }

    private void StepSelectedDivergence(int delta)
    {
        if (_divergences.Count == 0) return;
        if (_selectedDivIndex < 0)
        {
            _selectedDivIndex = delta < 0 ? _divergences.Count - 1 : 0;
        }
        else
        {
            _selectedDivIndex = (_selectedDivIndex + delta + _divergences.Count) % _divergences.Count;
        }
        RefreshReviewSelection();
        FitToViewport();
    }

    private void SelectWorstDivergence()
    {
        if (_divergences.Count == 0) return;
        int bestIdx = 0;
        for (int i = 1; i < _divergences.Count; i++)
        {
            StepReviewEntry cur = _divergences[i];
            StepReviewEntry best = _divergences[bestIdx];
            double curLoss = cur.Stochastic ? 0.0 : cur.DeltaPwin;
            double bestLoss = best.Stochastic ? 0.0 : best.DeltaPwin;
            if (curLoss < bestLoss - 1e-6 || (Math.Abs(curLoss - bestLoss) <= 1e-6 && cur.HumanDeltaLogit < best.HumanDeltaLogit))
            {
                bestIdx = i;
            }
        }
        _selectedDivIndex = bestIdx;
        RefreshReviewSelection();
        FitToViewport();
    }

    private void RefreshReviewSelection()
    {
        bool zh = Labels.Chinese;
        bool hasDivs = _divergences.Count > 0;
        _revPrevBtn.Disabled = !hasDivs;
        _revNextBtn.Disabled = !hasDivs;
        _revWorstBtn.Disabled = !hasDivs;

        if (_selectedDivIndex >= 0 && _selectedDivIndex < _divergences.Count)
        {
            StepReviewEntry sel = _divergences[_selectedDivIndex];
            int displayIdx = _selectedDivIndex + 1;
            _reviewTargetHeader.Text = zh
                ? $"关键分歧 #{displayIdx}/{_divergences.Count}（历史浏览）"
                : $"Key Divergence #{displayIdx}/{_divergences.Count}";
            _reviewLatestLabel.Text = sel.DetailText;
            _kimiReviewBtn.Text = zh
                ? $"🔍 Kimi 复盘分歧 #{displayIdx}/{_divergences.Count}"
                : $"🔍 Kimi Review #{displayIdx}/{_divergences.Count}";
            _kimiDivBtn.Text = zh ? $"🔍 复盘分歧 #{displayIdx}" : $"🔍 Review #{displayIdx}";
        }
        else
        {
            _reviewTargetHeader.Text = zh ? "上一步复盘" : "Last Move Review";
            _reviewLatestLabel.Text = _latestReview != null
                ? _latestReview.DetailText
                : (zh ? "出手一步后，此处会立即给出评级与实测 Δ胜率 / Δq10。" : "Make a move to see realized ΔP(Win), ΔV, Δq10, and move grade.");
            _kimiReviewBtn.Text = zh ? "🔍 Kimi 复盘上步分歧" : "🔍 Kimi Review Divergence";
            _kimiDivBtn.Text = zh ? "🔍 复盘上步分歧" : "🔍 Review Last Move";
        }

        if (!hasDivs)
        {
            _reviewHistoryLabel.Text = zh ? "本局暂无明显分歧，发挥稳健。" : "No key divergences recorded in this run.";
        }
        else
        {
            StringBuilder sb = new StringBuilder();
            int start = Math.Max(0, _divergences.Count - 10);
            if (_selectedDivIndex >= 0 && _selectedDivIndex < start)
            {
                start = _selectedDivIndex;
            }
            int end = Math.Min(_divergences.Count, start + 10);
            for (int i = end - 1; i >= start; i--)
            {
                string bullet = i == _selectedDivIndex ? "▸" : "•";
                sb.AppendLine($"{bullet} #{i + 1} {_divergences[i].SummaryLine}");
            }
            _reviewHistoryLabel.Text = sb.ToString().TrimEnd();
        }
    }

    public void SetExportFeedback(string text)
    {
        _exportReviewBtn.Text = text;
    }

    public void ClearRunReviews()
    {
        bool zh = Labels.Chinese;
        _latestReview = null;
        _divergences.Clear();
        _selectedDivIndex = -1;
        _divergenceCount = 0;
        _tabButtons[1].Text = zh ? "复盘(0)" : "Review(0)";
        _reviewBanner.Visible = false;
        _reviewBanner.Text = "";
        _reviewScorecardLabel.Text = zh ? "本局统计：尚无出手记录" : "Run accuracy: no moves recorded yet";
        _exportReviewBtn.Text = zh ? "💾 导出复盘" : "💾 Export";
        RefreshReviewSelection();
    }

    public void SetWaiting()
    {
        bool zh = Labels.Chinese;
        _summary.Text = zh ? "等待当前推荐…" : "Waiting for recommendation…";
        _intentLabel.Text = zh ? "等待当前决策的模型推荐…" : "Waiting for model recommendation…";
        _buildLabel.Text = "";
        _deepBadge.Text = "";
        _kimiStatus.Text = "";
        RebuildCompareBar(Array.Empty<CompareBranchOption>(), zh);
    }

    public void SetKimiBusy(bool deep)
    {
        bool zh = Labels.Chinese;
        _kimiFastBtn.Disabled = true;
        _kimiDeepBtn.Disabled = true;
        _kimiDivBtn.Disabled = true;
        _kimiReviewBtn.Disabled = true;
        _kimiStatus.Text = deep
            ? (zh ? "🧠 Kimi 深度推演中（结合全分布+反事实+因果归因）…" : "🧠 Kimi deep thinking…")
            : (zh ? "⚡ Kimi 速解中…" : "⚡ Kimi fast coaching…");
        _kimiText.Text = "";
        if (!_expanded) ToggleExpanded();
        SelectTab(3);
    }

    public void SetKimiStreamProgress(string status, string partialText)
    {
        _kimiStatus.Text = status;
        if (!string.IsNullOrEmpty(partialText))
        {
            _kimiText.Text = partialText;
        }
    }

    public void SetKimiResult(string text)
    {
        _kimiFastBtn.Disabled = false;
        _kimiDeepBtn.Disabled = false;
        _kimiDivBtn.Disabled = false;
        _kimiReviewBtn.Disabled = false;
        _kimiStatus.Text = Labels.Chinese ? "✓ 讲解已生成（基于公开局面与 SpireNet 分布）" : "✓ Coaching generated from public state & SpireNet distributions";
        _kimiText.Text = text;
        _copyKimiBtn.Text = Labels.Chinese ? "📋 复制" : "📋 Copy";
        FitToViewport();
    }

    private static void CopyToClipboard(string text, Button btn)
    {
        if (string.IsNullOrWhiteSpace(text)) return;
        try
        {
            DisplayServer.ClipboardSet(text);
            btn.Text = Labels.Chinese ? "✓ 已复制" : "✓ Copied";
        }
        catch { }
    }

    public void SetKimiError(string text)
    {
        _kimiFastBtn.Disabled = false;
        _kimiDeepBtn.Disabled = false;
        _kimiDivBtn.Disabled = false;
        _kimiReviewBtn.Disabled = false;
        _kimiStatus.Text = text;
        _kimiText.Text = Labels.Chinese ? "本地全分布、反事实与因果归因仍可正常使用。" : "Local distributions, counterfactuals, and causal attribution remain available.";
        if (!_expanded) ToggleExpanded();
        SelectTab(3);
    }

    private void FitToViewport()
    {
        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0 || vp.Y <= 0) vp = new Vector2(1920, 1080);
        float width = _expanded
            ? Math.Clamp(500 * _scale, 380, Math.Min(680 * _scale, vp.X - 32))
            : Math.Clamp(380 * _scale, 300, Math.Min(480 * _scale, vp.X - 32));
        float innerW = width - 32 * _scale;
        _panel.CustomMinimumSize = new Vector2(width, 0);
        _summary.CustomMinimumSize = new Vector2(innerW, 0);
        _reviewBanner.CustomMinimumSize = new Vector2(innerW, 0);
        _compareBar.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _intentLabel.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _reviewScorecardLabel.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _reviewTargetHeader.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _reviewLatestLabel.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _reviewHistoryLabel.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _buildLabel.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _kimiText.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);
        _kimiStatus.CustomMinimumSize = new Vector2(innerW - 8 * _scale, 0);

        float scrollH = _expanded ? Math.Clamp(vp.Y * 0.42f, 240, 440 * _scale) : 0;
        _scroll.CustomMinimumSize = _expanded ? new Vector2(innerW, scrollH) : Vector2.Zero;

        float compactH = (_reviewBanner.Visible ? 186 : 142) * _scale;
        float contentMinH = _expanded
            ? scrollH + (_reviewBanner.Visible ? 148 : 112) * _scale
            : Math.Max(compactH, _root.GetCombinedMinimumSize().Y + 28 * _scale);
        float targetHeight = Math.Min(contentMinH, vp.Y - 48);
        _panel.Size = new Vector2(width, targetHeight);
        _root.Position = new Vector2(12 * _scale, 12 * _scale);
        _root.Size = new Vector2(width - 24 * _scale, targetHeight - 24 * _scale);
        if (!_positioned)
        {
            _positioned = true;
            _panel.Position = _savedPos.X >= 0 && _savedPos.Y >= 0
                ? _savedPos
                : new Vector2(24, Math.Min(260 * _scale, Math.Max(24, vp.Y - _panel.Size.Y - 24)));
        }
        Vector2 p = _panel.Position;
        p.X = Math.Clamp(p.X, 0, Math.Max(0, vp.X - _panel.Size.X));
        p.Y = Math.Clamp(p.Y, 0, Math.Max(0, vp.Y - _panel.Size.Y));
        _panel.Position = p;
    }

    private Label MakeLabel(Control parent, string text, int size, Color color, bool bold = false)
    {
        Label label = new Label
        {
            Text = text,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        Font? font = bold ? Hud.BoldFont ?? Hud.BodyFont : Hud.BodyFont;
        if (font != null) label.AddThemeFontOverride("font", font);
        label.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(size * _scale)));
        label.AddThemeColorOverride("font_color", color);
        label.AddThemeColorOverride("font_outline_color", new Color(0, 0, 0, 0.85f));
        label.AddThemeConstantOverride("outline_size", Math.Max(1, (int)(2 * _scale)));
        parent.AddChild(label);
        return label;
    }

    private Button MakeButton(Control parent, string text, Color accent)
    {
        Button button = new Button
        {
            Text = text,
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
        };
        if (Hud.BodyFont != null) button.AddThemeFontOverride("font", Hud.BodyFont);
        button.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(12 * _scale)));
        button.AddThemeColorOverride("font_color", accent);
        StyleBoxFlat normal = new StyleBoxFlat { BgColor = new Color(accent, 0.10f), BorderColor = new Color(accent, 0.48f) };
        normal.SetBorderWidthAll(1);
        normal.SetCornerRadiusAll((int)(5 * _scale));
        normal.SetContentMarginAll(5 * _scale);
        button.AddThemeStyleboxOverride("normal", normal);
        parent.AddChild(button);
        return button;
    }

    private void OnGuiInput(InputEvent e)
    {
        if (e is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                _dragging = true;
                _dragOffset = mb.GlobalPosition - _panel.Position;
            }
            else if (_dragging)
            {
                _dragging = false;
                Moved?.Invoke(_panel.Position);
            }
        }
        else if (e is InputEventMouseMotion mm && _dragging)
        {
            Vector2 vp = _panel.GetViewportRect().Size;
            Vector2 p = mm.GlobalPosition - _dragOffset;
            p.X = Math.Clamp(p.X, 0, Math.Max(0, vp.X - _panel.Size.X));
            p.Y = Math.Clamp(p.Y, 0, Math.Max(0, vp.Y - 40));
            _panel.Position = p;
            _panel.AcceptEvent();
        }
    }
}
