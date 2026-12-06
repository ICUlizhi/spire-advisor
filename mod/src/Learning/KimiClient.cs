using System;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace SpireAdvisor.Learning;

public sealed class KimiClient : IDisposable
{
    private readonly HttpClient _http = new HttpClient { Timeout = TimeSpan.FromSeconds(75) };

    public static string ResolveApiKey(Config cfg)
    {
        string? key = Environment.GetEnvironmentVariable("KIMI_API_KEY");
        if (string.IsNullOrWhiteSpace(key)) key = Environment.GetEnvironmentVariable("MOONSHOT_API_KEY");
        if (string.IsNullOrWhiteSpace(key)) key = cfg.KimiApiKey;
        return key?.Trim() ?? "";
    }

    public static bool HasApiKey(Config cfg) => ResolveApiKey(cfg).Length > 0;

    public async Task<string> ExplainAsync(Config cfg, string prompt, CancellationToken cancellationToken)
    {
        string key = ResolveApiKey(cfg);
        if (key.Length == 0) throw new InvalidOperationException("missing_api_key");
        string model = string.IsNullOrWhiteSpace(cfg.KimiModel) ? "kimi-k3" : cfg.KimiModel.Trim();
        var payload = new
        {
            model,
            messages = new[]
            {
                new { role = "system", content = "你是《杀戮尖塔2》高手教练。读者不需要基础规则科普，只分析后续回合与楼层的战略意图、动作序列、引擎协同、资源转换和流派成型。只根据公开局面，不编造卡牌效果、隐藏信息或必然结论。" },
                new { role = "user", content = prompt },
            },
            temperature = 0.2,
            max_tokens = 1000,
        };
        using var request = new HttpRequestMessage(HttpMethod.Post, "https://api.moonshot.cn/v1/chat/completions");
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", key);
        request.Content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json");
        using HttpResponseMessage response = await _http.SendAsync(request, cancellationToken).ConfigureAwait(false);
        string body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        using JsonDocument doc = JsonDocument.Parse(body);
        if (!response.IsSuccessStatusCode)
        {
            string errorMessage = doc.RootElement.TryGetProperty("error", out JsonElement error) && error.TryGetProperty("message", out JsonElement msg)
                ? msg.GetString() ?? response.ReasonPhrase ?? "request failed"
                : response.ReasonPhrase ?? "request failed";
            throw new HttpRequestException($"HTTP {(int)response.StatusCode}: {errorMessage}");
        }
        string? content = doc.RootElement.TryGetProperty("choices", out JsonElement choices) && choices.GetArrayLength() > 0
            && choices[0].TryGetProperty("message", out JsonElement message) && message.TryGetProperty("content", out JsonElement text)
                ? text.GetString()
                : null;
        if (string.IsNullOrWhiteSpace(content)) throw new InvalidDataException("Kimi returned an empty explanation");
        return content.Trim();
    }

    public void Dispose() => _http.Dispose();
}
