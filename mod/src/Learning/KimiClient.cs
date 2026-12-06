using System;
using System.Collections.Generic;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace SpireAdvisor.Learning;

public readonly struct KimiEndpoint
{
    public readonly string BaseUrl;
    public readonly string ApiKey;
    public readonly string Model;
    public readonly string Source;

    public KimiEndpoint(string baseUrl, string apiKey, string model, string source)
    {
        BaseUrl = baseUrl;
        ApiKey = apiKey;
        Model = model;
        Source = source;
    }

    public bool HasKey => ApiKey.Length > 0;
}

public sealed class KimiClient : IDisposable
{
    private const string DefaultBaseUrl = "https://api.moonshot.cn/v1";
    private const string DefaultModel = "kimi-k3";

    // Generous connection timeout; actual streaming cancellation is governed by caller's CancellationToken.
    private readonly HttpClient _http = new HttpClient { Timeout = TimeSpan.FromSeconds(120) };

    public static KimiEndpoint ResolveEndpoint(Config cfg)
    {
        string envKey = (Environment.GetEnvironmentVariable("KIMI_API_KEY")
            ?? Environment.GetEnvironmentVariable("MOONSHOT_API_KEY")
            ?? "").Trim();
        string envBase = (Environment.GetEnvironmentVariable("KIMI_BASE_URL")
            ?? Environment.GetEnvironmentVariable("MOONSHOT_BASE_URL")
            ?? Environment.GetEnvironmentVariable("OPENAI_BASE_URL")
            ?? "").Trim().TrimEnd('/');
        string envModel = (Environment.GetEnvironmentVariable("KIMI_MODEL") ?? "").Trim();

        string cfgKey = (cfg.KimiApiKey ?? "").Trim();
        string cfgBase = (cfg.KimiBaseUrl ?? "").Trim().TrimEnd('/');
        string cfgModel = (cfg.KimiModel ?? "").Trim();

        if (envKey.Length > 0)
        {
            string baseUrl = cfgBase.Length > 0 ? cfgBase : (envBase.Length > 0 ? envBase : DefaultBaseUrl);
            string model = cfgModel.Length > 0 ? cfgModel : (envModel.Length > 0 ? envModel : DefaultModel);
            return new KimiEndpoint(baseUrl, envKey, model, "env");
        }

        if (cfgKey.Length > 0)
        {
            string baseUrl = cfgBase.Length > 0 ? cfgBase : (envBase.Length > 0 ? envBase : DefaultBaseUrl);
            string model = cfgModel.Length > 0 ? cfgModel : DefaultModel;
            return new KimiEndpoint(baseUrl, cfgKey, model, "config");
        }

        // Local Kimi CLI fallback (~/.kimi/config.toml) so developers with Kimi CLI configured get plug-and-play coaching.
        if (TryReadLocalKimiCli(out string cliBase, out string cliKey, out string cliModel))
        {
            string baseUrl = cfgBase.Length > 0 ? cfgBase : (envBase.Length > 0 ? envBase : cliBase);
            string model = cfgModel.Length > 0 ? cfgModel : (cliModel.Length > 0 ? cliModel : DefaultModel);
            return new KimiEndpoint(baseUrl, cliKey, model, "kimi-cli");
        }

        return new KimiEndpoint(
            cfgBase.Length > 0 ? cfgBase : (envBase.Length > 0 ? envBase : DefaultBaseUrl),
            "",
            cfgModel.Length > 0 ? cfgModel : DefaultModel,
            "none");
    }

    public static string ResolveApiKey(Config cfg) => ResolveEndpoint(cfg).ApiKey;
    public static bool HasApiKey(Config cfg) => ResolveEndpoint(cfg).HasKey;

    public async Task<string> ExplainAsync(
        Config cfg,
        string prompt,
        CancellationToken cancellationToken,
        bool? deepOverride = null,
        Action<int>? onThinkingChars = null,
        Action<string>? onStreamContent = null)
    {
        KimiEndpoint ep = ResolveEndpoint(cfg);
        if (!ep.HasKey)
        {
            throw new InvalidOperationException("missing_api_key");
        }
        bool deep = deepOverride ?? string.Equals(cfg.KimiThinkingMode, "deep", StringComparison.OrdinalIgnoreCase);

        string systemPrompt = Decisions.Labels.Chinese
            ? "你是《杀戮尖塔2》顶级 A10 高手教练，正在解读一个 92% 胜率超人 RL 模型（SpireNet）的完整概率分布、HL-Gauss 估值分位数（q10/q50/q90/崩盘尾）、反事实 Δ胜率、因果探针（含满盾无伤/多1费/金币/充能球/屏蔽归因）与末层定向注意力。\n" +
              "硬性要求：\n" +
              "1. 读者是老牌尖塔高手，禁止基础规则科普，禁止‘调整节奏、提升协同、增加上限’等无具体对象的空话。\n" +
              "2. 严格忠于输入给出的卡牌文本、能量费用、敌方意图与统计：战斗内严禁假设打出超出当前可用能量的组合；斩杀场上最后一名敌人后战斗立刻结束，你不会承受该敌人的本回合意图伤害；严禁凭《杀戮尖塔1》记忆编造未出现在输入中的卡牌名、遗物名或 Boss 机制（尤其储君/亡灵契约师/愚者为2代新角色）——后续构筑只引用输入中已有牌名或抽象功能位（如‘低费高效防/过牌/激发件’）。\n" +
              "3. 仔细核对因果归因的正负方向与动作语义：输入已写明变动某因子后首选优势是缩小、扩大还是翻转，绝不要说反；弃牌选择中【弃置 X】=丢掉 X、保留其余手牌；复盘模式务必先核清【你的选择】与【模型首选】分别是谁，严禁把双方立场说反。\n" +
              "4. 若某张候选牌被模型给极低概率（如 <5%），正面解释此刻为何放弃它，严禁在构筑建议里自相矛盾地说它当下最高优先级；若策略与反事实有边际分歧，点出‘策略直觉 vs 后置估值’。\n" +
              "5. 游戏内纯文本渲染：严禁使用任何 Markdown 语法（禁止 **、###、` 等符号），总字数严格控制在 240-330 字（每段仅 1-2 句）：\n" +
              "   • 常规决策用 4 段：【高阶意图】【核心分歧】【风险窗口】【构筑演进】\n" +
              "   • 若输入开头是【复盘模式】，改用 3 段：【核心漏洞】【翻盘条件】【高阶判据】"
            : "You are an elite Slay the Spire 2 A10 grandmaster coach interpreting a 92%-winrate RL model's full policy distribution, HL-Gauss value quantiles (q10/q50/q90/collapse tail), counterfactual ΔP(Win)/Δq10, causal probes (full-block, +1 energy, gold budget, orbs, group ablations), and action-specific attention.\n" +
              "Rules:\n" +
              "1. Reader is a veteran — no basic rules, no generic tempo/synergy platitudes.\n" +
              "2. Stay strictly faithful to the provided card texts, available Energy, intents, and model stats: never assume spending more Energy than available; killing the last living enemy ends combat immediately (0 incoming damage taken); NEVER invent STS1 card/relic names or boss mechanics not present in the input (Regent, Necrobinder, Fool are new STS2 classes — refer to functional roles rather than guessing unseen card names).\n" +
              "3. Respect the exact direction of causal probes and action polarity: on discard prompts, 'Discard X' means losing X and keeping the rest; in review mode, verify which move was the player's vs the model's Top-1 so you never invert them.\n" +
              "4. If an offered card was heavily rejected by the model, explain why right now instead of contradicting yourself in build advice.\n" +
              "5. Plain text ONLY (NO Markdown **, ###, or backticks), strictly 160-220 words (1-2 tight sentences per block):\n" +
              "   - Standard decision: [Intent], [Tradeoff], [Risk Window], [Build Trajectory]\n" +
              "   - Post-move review: [Core Flaw], [When Alt Wins], [Reusable Heuristic]";

        string endpointUrl = ep.BaseUrl.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase)
            ? ep.BaseUrl
            : ep.BaseUrl + "/chat/completions";

        Dictionary<string, object> payload = BuildPayload(ep.Model, systemPrompt, prompt, deep, compatFallback: false, stream: true);
        (HttpStatusCode status, string resultOrErr) = await SendStreamingAsync(
            endpointUrl, ep.ApiKey, payload, cancellationToken, onThinkingChars, onStreamContent).ConfigureAwait(false);

        // Auto-recover if an endpoint rejects thinking / reasoning_effort / temperature with HTTP 400.
        if (status == HttpStatusCode.BadRequest && ShouldRetryCompat(resultOrErr))
        {
            Dictionary<string, object> compat = BuildPayload(ep.Model, systemPrompt, prompt, deep: true, compatFallback: true, stream: true);
            (status, resultOrErr) = await SendStreamingAsync(
                endpointUrl, ep.ApiKey, compat, cancellationToken, onThinkingChars, onStreamContent).ConfigureAwait(false);
        }

        if ((int)status < 200 || (int)status >= 300)
        {
            string msg = ExtractApiError(resultOrErr, status);
            throw new HttpRequestException($"HTTP {(int)status}: {msg}");
        }

        string clean = CleanPlainText(resultOrErr);
        if (string.IsNullOrWhiteSpace(clean))
        {
            throw new InvalidDataException("LLM returned an empty explanation; try Fast mode.");
        }
        return clean;
    }

    private static Dictionary<string, object> BuildPayload(
        string model,
        string systemPrompt,
        string userPrompt,
        bool deep,
        bool compatFallback,
        bool stream)
    {
        var messages = new[]
        {
            new { role = "system", content = systemPrompt },
            new { role = "user", content = userPrompt },
        };
        var payload = new Dictionary<string, object>
        {
            ["model"] = model,
            ["messages"] = messages,
            ["temperature"] = (deep || compatFallback) ? 1.0 : 0.6,
            ["max_tokens"] = deep ? 3200 : 1200,
            ["stream"] = stream,
        };
        if (!compatFallback)
        {
            if (deep)
            {
                payload["reasoning_effort"] = "medium";
            }
            else
            {
                payload["thinking"] = new Dictionary<string, string> { ["type"] = "disabled" };
            }
        }
        return payload;
    }

    private static bool ShouldRetryCompat(string errorBody)
    {
        if (string.IsNullOrEmpty(errorBody)) return false;
        return errorBody.Contains("temperature", StringComparison.OrdinalIgnoreCase)
            || errorBody.Contains("thinking", StringComparison.OrdinalIgnoreCase)
            || errorBody.Contains("reasoning_effort", StringComparison.OrdinalIgnoreCase)
            || errorBody.Contains("unknown field", StringComparison.OrdinalIgnoreCase)
            || errorBody.Contains("extra_forbidden", StringComparison.OrdinalIgnoreCase);
    }

    private async Task<(HttpStatusCode Status, string BodyOrContent)> SendStreamingAsync(
        string url,
        string apiKey,
        Dictionary<string, object> payload,
        CancellationToken ct,
        Action<int>? onThinkingChars,
        Action<string>? onStreamContent)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, url);
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        request.Headers.UserAgent.ParseAdd("KimiCLI/1.0");
        request.Content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");

        using HttpResponseMessage response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
        {
            string errBody = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return (response.StatusCode, errBody);
        }

        string mediaType = response.Content.Headers.ContentType?.MediaType ?? "";
        if (!mediaType.Contains("event-stream", StringComparison.OrdinalIgnoreCase))
        {
            // Non-streaming JSON response fallback
            string jsonBody = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return (response.StatusCode, ExtractNonStreamContent(jsonBody));
        }

        StringBuilder contentBuf = new StringBuilder();
        int thinkingChars = 0;
        long lastUiTick = 0;

        await using Stream stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        while (!ct.IsCancellationRequested)
        {
            string? line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
            if (line == null) break;
            if (!line.StartsWith("data:", StringComparison.Ordinal)) continue;
            string data = line.Substring(5).Trim();
            if (data.Length == 0) continue;
            if (data == "[DONE]") break;

            try
            {
                using JsonDocument doc = JsonDocument.Parse(data);
                if (!doc.RootElement.TryGetProperty("choices", out JsonElement choices) || choices.GetArrayLength() == 0)
                    continue;
                JsonElement first = choices[0];
                if (!first.TryGetProperty("delta", out JsonElement delta) || delta.ValueKind != JsonValueKind.Object)
                    continue;

                bool updated = false;
                if (delta.TryGetProperty("reasoning_content", out JsonElement rc) && rc.ValueKind == JsonValueKind.String)
                {
                    string? rcs = rc.GetString();
                    if (!string.IsNullOrEmpty(rcs))
                    {
                        thinkingChars += rcs.Length;
                        updated = true;
                    }
                }
                if (delta.TryGetProperty("content", out JsonElement ctEl) && ctEl.ValueKind == JsonValueKind.String)
                {
                    string? chunk = ctEl.GetString();
                    if (!string.IsNullOrEmpty(chunk))
                    {
                        contentBuf.Append(chunk);
                        updated = true;
                    }
                }

                long now = Environment.TickCount64;
                if (updated && now - lastUiTick >= 120)
                {
                    lastUiTick = now;
                    if (contentBuf.Length > 0)
                    {
                        onStreamContent?.Invoke(CleanPlainText(contentBuf.ToString()));
                    }
                    else if (thinkingChars > 0)
                    {
                        onThinkingChars?.Invoke(thinkingChars);
                    }
                }
            }
            catch (JsonException)
            {
                // Ignore partial/keepalive SSE comments
            }
        }
        return (response.StatusCode, contentBuf.ToString());
    }

    private static string ExtractNonStreamContent(string body)
    {
        using JsonDocument doc = JsonDocument.Parse(body);
        if (doc.RootElement.TryGetProperty("choices", out JsonElement choices) && choices.GetArrayLength() > 0)
        {
            if (choices[0].TryGetProperty("message", out JsonElement msg)
                && msg.TryGetProperty("content", out JsonElement txt)
                && txt.ValueKind == JsonValueKind.String)
            {
                return txt.GetString() ?? "";
            }
        }
        return "";
    }

    private static string ExtractApiError(string body, HttpStatusCode status)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            if (doc.RootElement.TryGetProperty("error", out JsonElement err)
                && err.ValueKind == JsonValueKind.Object
                && err.TryGetProperty("message", out JsonElement m)
                && m.ValueKind == JsonValueKind.String)
            {
                return m.GetString() ?? status.ToString();
            }
        }
        catch { }
        return status.ToString();
    }

    private static string CleanPlainText(string raw)
    {
        if (string.IsNullOrEmpty(raw)) return "";
        string s = raw.Replace("**", "").Replace("__", "").Replace("`", "");
        StringBuilder sb = new StringBuilder(s.Length);
        foreach (string line in s.Split('\n'))
        {
            string trimmed = line.TrimEnd();
            string stripped = trimmed.TrimStart();
            while (stripped.StartsWith('#'))
            {
                stripped = stripped.Substring(1).TrimStart();
            }
            sb.AppendLine(stripped);
        }
        return sb.ToString().Trim();
    }

    private static bool TryReadLocalKimiCli(out string baseUrl, out string apiKey, out string model)
    {
        baseUrl = "";
        apiKey = "";
        model = "";
        try
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (string.IsNullOrWhiteSpace(home)) return false;
            string tomlPath = Path.Combine(home, ".kimi", "config.toml");
            if (!File.Exists(tomlPath)) return false;

            string text = File.ReadAllText(tomlPath);
            string? currentSection = null;
            string? defaultModel = null;
            var providerBase = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var providerKey = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var modelToProvider = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var modelToId = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

            foreach (string rawLine in text.Split('\n'))
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line.StartsWith('#')) continue;
                if (line.StartsWith('[') && line.EndsWith(']'))
                {
                    currentSection = line.Substring(1, line.Length - 2).Trim();
                    continue;
                }
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                string k = line.Substring(0, eq).Trim().Trim('"');
                string v = UnquoteToml(line.Substring(eq + 1).Trim());
                if (currentSection == null)
                {
                    if (k == "default_model") defaultModel = v;
                }
                else if (currentSection.StartsWith("providers.", StringComparison.Ordinal))
                {
                    string pname = currentSection.Substring("providers.".Length).Trim('"');
                    if (k == "base_url") providerBase[pname] = v.TrimEnd('/');
                    else if (k == "api_key") providerKey[pname] = v;
                }
                else if (currentSection.StartsWith("models.", StringComparison.Ordinal))
                {
                    string mname = currentSection.Substring("models.".Length).Trim('"');
                    if (k == "provider") modelToProvider[mname] = v;
                    else if (k == "model") modelToId[mname] = v;
                }
            }

            string? chosenProvider = null;
            string? chosenModelId = null;
            if (!string.IsNullOrEmpty(defaultModel) && modelToProvider.TryGetValue(defaultModel, out string? dp)
                && providerKey.TryGetValue(dp, out string? dk) && !string.IsNullOrEmpty(dk))
            {
                chosenProvider = dp;
                modelToId.TryGetValue(defaultModel, out chosenModelId);
            }
            else
            {
                foreach (var kv in providerKey)
                {
                    if (!string.IsNullOrEmpty(kv.Value) && providerBase.TryGetValue(kv.Key, out string? pb) && !string.IsNullOrEmpty(pb))
                    {
                        chosenProvider = kv.Key;
                        break;
                    }
                }
            }

            if (chosenProvider == null) return false;
            if (!providerKey.TryGetValue(chosenProvider, out string? foundKey) || string.IsNullOrEmpty(foundKey)) return false;
            if (!providerBase.TryGetValue(chosenProvider, out string? foundBase) || string.IsNullOrEmpty(foundBase)) return false;

            baseUrl = foundBase;
            apiKey = foundKey;
            model = !string.IsNullOrEmpty(chosenModelId) ? chosenModelId : DefaultModel;
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static string UnquoteToml(string v)
    {
        int hash = v.IndexOf(" #", StringComparison.Ordinal);
        if (hash >= 0) v = v.Substring(0, hash).Trim();
        if (v.Length >= 2 && ((v[0] == '"' && v[^1] == '"') || (v[0] == '\'' && v[^1] == '\'')))
        {
            return v.Substring(1, v.Length - 2);
        }
        return v;
    }

    public void Dispose() => _http.Dispose();
}
