using System;
using Godot;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Ui;

public sealed class LearningPanel
{
    private readonly CanvasLayer _layer;
    private readonly Panel _panel;
    private VBoxContainer _root = null!;
    private readonly ScrollContainer _scroll;
    private readonly Label _summary;
    private readonly Label _intent;
    private readonly Label _lesson;
    private readonly Label _kimiText;
    private readonly Label _status;
    private readonly Button _kimiButton;
    private readonly Button _expandButton;
    private readonly HBoxContainer _actions;
    private readonly float _scale;
    private bool _dragging;
    private Vector2 _dragOffset;
    private bool _positioned;
    private bool _expanded;

    public Action? CloseRequested;
    public Action? KimiRequested;
    public bool Visible => _layer.Visible;

    public LearningPanel(Node parent, float scale)
    {
        _scale = Math.Clamp(scale, 0.65f, 1.8f);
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
            BgColor = new Color(0.045f, 0.065f, 0.075f, 0.94f),
            BorderColor = new Color(Hud.Good, 0.88f),
            ShadowColor = new Color(0, 0, 0, 0.55f),
            ShadowSize = (int)(14 * _scale),
        };
        box.SetBorderWidthAll(Math.Max(1, (int)(2 * _scale)));
        box.SetCornerRadiusAll((int)(10 * _scale));
        box.SetContentMarginAll(13 * _scale);
        _panel.AddThemeStyleboxOverride("panel", box);
        _layer.AddChild(_panel);

        _root = new VBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsHorizontal = Control.SizeFlags.ShrinkBegin,
            SizeFlagsVertical = Control.SizeFlags.ShrinkBegin,
        };
        VBoxContainer root = _root;
        root.AddThemeConstantOverride("separation", (int)(7 * _scale));
        _panel.AddChild(root);
        HBoxContainer head = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        root.AddChild(head);
        MakeLabel(head, zh ? "◎ 学习 · 高阶思路" : "◎ Expert Learning", 15, Hud.Good, true);
        Control spacer = new Control { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        head.AddChild(spacer);
        MakeLabel(head, "F5", 11, Hud.GoldDim);
        _expandButton = MakeButton(head, zh ? "展开" : "Open", Hud.Good);
        _expandButton.Pressed += ToggleExpanded;
        Button close = MakeButton(head, "✕", Hud.Gold);
        close.Pressed += () =>
        {
            _layer.Visible = false;
            CloseRequested?.Invoke();
        };

        _actions = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
        root.AddChild(_actions);
        _kimiButton = MakeButton(_actions, zh ? "Kimi 深入讲解" : "Ask Kimi", Hud.Good);
        _kimiButton.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _kimiButton.Pressed += () => KimiRequested?.Invoke();
        Button settings = MakeButton(_actions, zh ? "Token 设置 (F11)" : "Token Settings (F11)", Hud.Gold);
        settings.Pressed += () => OpenSettingsRequested?.Invoke();

        _summary = MakeLabel(root, zh ? "等待当前推荐…" : "Waiting for the current recommendation…", 12, Hud.Cream);
        _summary.AutowrapMode = TextServer.AutowrapMode.WordSmart;

        _scroll = new ScrollContainer
        {
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
            VerticalScrollMode = ScrollContainer.ScrollMode.Auto,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Pass,
            Visible = false,
        };
        root.AddChild(_scroll);
        VBoxContainer body = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        body.AddThemeConstantOverride("separation", (int)(6 * _scale));
        _scroll.AddChild(body);

        MakeLabel(body, zh ? "后续高阶意图" : "High-Level Intent", 13, Hud.Gold, true);
        _intent = MakeLabel(body, "", 14, Hud.Cream);
        MakeLabel(body, zh ? "流派与构筑学习" : "Build & Archetype", 13, Hud.Gold, true);
        _lesson = MakeLabel(body, "", 14, Hud.Cream);
        HSeparator sep = new HSeparator { MouseFilter = Control.MouseFilterEnum.Ignore };
        body.AddChild(sep);
        MakeLabel(body, "Kimi · " + (zh ? "深入讲解" : "Detailed Coaching"), 13, Hud.Gold, true);
        _kimiText = MakeLabel(body, zh ? "点击按钮后生成；不会自动发送局面或消耗 Token。" : "Generated only on demand; no automatic game-state upload or token use.", 13, Hud.Muted);
        _status = MakeLabel(body, "", 12, Hud.Mid);

        _panel.GuiInput += OnGuiInput;
    }

    public Action? OpenSettingsRequested;

    public void SetEnabled(bool enabled)
    {
        _layer.Visible = enabled;
        if (enabled) FitToViewport();
    }

    public void Toggle() => SetEnabled(!Visible);

    private void ToggleExpanded()
    {
        _expanded = !_expanded;
        _scroll.Visible = _expanded;
        _actions.Visible = _expanded;
        _summary.Visible = !_expanded;
        _expandButton.Text = Labels.Chinese ? (_expanded ? "收起" : "展开") : (_expanded ? "Close" : "Open");
        FitToViewport();
    }

    public void SetExplanation(string intent, string lesson)
    {
        int firstBreak = intent.IndexOf('\n');
        string firstLine = firstBreak >= 0 ? intent.Substring(0, firstBreak) : intent;
        _summary.Text = firstLine + (Labels.Chinese ? "\n点击展开高阶分析" : "\nOpen for expert analysis");
        _intent.Text = intent;
        _lesson.Text = lesson;
        _kimiText.Text = Labels.Chinese
            ? "局面已更新。需要更细的原因、风险和替代路线时，再点击 Kimi 深入讲解。"
            : "New decision. Ask Kimi for detailed reasoning, risks, and alternatives when needed.";
        _status.Text = "";
        _scroll.ScrollVertical = 0;
        FitToViewport();
    }

    public void SetWaiting()
    {
        _summary.Text = Labels.Chinese ? "等待当前推荐…" : "Waiting for the current recommendation…";
        _intent.Text = Labels.Chinese ? "等待当前决策的模型推荐…" : "Waiting for the current recommendation…";
        _lesson.Text = "";
        _kimiText.Text = "";
        _status.Text = "";
    }

    public void SetKimiBusy()
    {
        _kimiButton.Disabled = true;
        _status.Text = Labels.Chinese ? "Kimi 正在分析当前公开局面…" : "Kimi is analyzing the public game state…";
        _kimiText.Text = "";
    }

    public void SetKimiResult(string text)
    {
        _kimiButton.Disabled = false;
        _status.Text = Labels.Chinese ? "讲解已生成；仅供学习参考。" : "Explanation generated for learning reference.";
        _kimiText.Text = text;
        FitToViewport();
    }

    public void SetKimiError(string text)
    {
        _kimiButton.Disabled = false;
        _status.Text = text;
        _kimiText.Text = Labels.Chinese ? "本地即时讲解仍可正常使用。" : "Local instant explanations remain available.";
    }

    private void FitToViewport()
    {
        Vector2 vp = _panel.GetViewportRect().Size;
        if (vp.X <= 0 || vp.Y <= 0) vp = new Vector2(1920, 1080);
        float width = _expanded
            ? Math.Clamp(440 * _scale, 340, Math.Min(620 * _scale, vp.X - 32))
            : Math.Clamp(320 * _scale, 270, Math.Min(390 * _scale, vp.X - 32));
        _panel.CustomMinimumSize = new Vector2(width, 0);
        _summary.CustomMinimumSize = new Vector2(width - 30 * _scale, 0);
        _scroll.CustomMinimumSize = _expanded
            ? new Vector2(width - 30 * _scale, Math.Clamp(vp.Y * 0.30f, 180, 340 * _scale))
            : Vector2.Zero;
        foreach (Node node in ((VBoxContainer)_scroll.GetChild(0)).GetChildren())
        {
            if (node is Label label) label.CustomMinimumSize = new Vector2(width - 36 * _scale, 0);
        }
        float targetHeight = _expanded ? Math.Min(480 * _scale, vp.Y - 48) : 130 * _scale;
        _panel.Size = new Vector2(width, targetHeight);
        _root.Position = new Vector2(13 * _scale, 13 * _scale);
        _root.Size = new Vector2(width - 26 * _scale, targetHeight - 26 * _scale);
        if (!_positioned)
        {
            _positioned = true;
            _panel.Position = new Vector2(24, Math.Min(300 * _scale, Math.Max(24, vp.Y - _panel.Size.Y - 24)));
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
        normal.SetContentMarginAll(6 * _scale);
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
            else _dragging = false;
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
