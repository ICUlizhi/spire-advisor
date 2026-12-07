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
            ? "你是一个真正会打《杀戮尖塔2》的高手，不是数据播报员。把输入里的模型统计翻译成自然中文，像坐在另一位高手旁边复盘。\n" +
              "只讲三件事：这一步为什么值得这么打；接下来一两步具体怎么接；另一个选择在什么情况下会更好、主要风险是什么。需要时再补一句当前构筑真正缺什么。\n" +
              "必须引用具体牌名、目标、费用、HP、敌方意图或首选/次选来支撑结论，但不要念‘概率分布、反事实、估值分位、因果探针、注意力’这些术语，不要复述整份数据。把数字变成‘这一轮会不会死、能不能斩杀、下回合剩几费能接哪张’这种直白的判断。\n" +
              "禁止基础规则科普和‘调整节奏、提升协同、增加上限、优化资源’之类空话。禁止 Markdown、报告式标题和分点模板，像正常说话一样写 2-4 个短段，控制在 260 字以内。\n" +
              "严格忠于输入：不能超过当前能量假设组合；最后一名敌人死亡后战斗立刻结束，不再承受它的意图；弃置 X 就是丢掉 X；复盘时先分清玩家选择与模型首选；不得编造输入没有的卡牌、遗物或 Boss 机制。"
            : "You are an expert Slay the Spire 2 player, not a statistics narrator. Explain the model data in natural, direct language to another expert: why this move, what to play next, when the alternative is better, and the main risk. Cite concrete cards, targets, costs, HP, and intents, but never recite metric names or the whole input. No basic rules, generic tempo/synergy talk, Markdown, report headings, or templates. Use 2-4 short paragraphs. Respect energy limits, immediate combat end on the final kill, discard semantics, and never invent cards or mechanics.";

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
