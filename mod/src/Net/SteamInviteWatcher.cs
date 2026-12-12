using System;
using System.Linq.Expressions;
using System.Reflection;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Platform.Steam;
using LinqExpr = System.Linq.Expressions.Expression;

namespace SpireAdvisor.Net;

/// <summary>Snapshot of a received Steam multiplayer lobby invite.</summary>
public readonly struct SteamInvite
{
    public readonly ulong InviterId;
    public readonly ulong LobbyId;
    public readonly double ReceivedMs;

    public SteamInvite(ulong inviterId, ulong lobbyId, double receivedMs)
    {
        InviterId = inviterId;
        LobbyId = lobbyId;
        ReceivedMs = receivedMs;
    }
}

/// <summary>
/// Listens for Steamworks <c>LobbyInvite_t</c> callbacks (fired immediately when a Steam friend sends
/// an invite, before any click in Steam Overlay) using runtime reflection against STS2's already-loaded
/// <c>Steamworks.NET</c> assembly so the mod keeps zero extra compile-time assembly references.
/// </summary>
public sealed class SteamInviteWatcher : IDisposable
{
    private readonly object _sync = new object();
    private IDisposable? _callback;
    private bool _registered;
    private bool _failedPermanently;
    private bool _disposed;
    private bool _hasPending;
    private SteamInvite _pending;

    public bool IsRegistered => _registered;

    /// <summary>
    /// Lazily registers <c>Steamworks.Callback&lt;LobbyInvite_t&gt;</c> once STS2 has initialized Steamworks.
    /// Safe to call every frame; becomes a single bool check after registration.
    /// </summary>
    public void EnsureRegistered()
    {
        if (_registered || _failedPermanently || _disposed)
        {
            return;
        }
        try
        {
            // Wait until STS2 itself has created its SteamJoinCallbackHandler (meaning SteamAPI is initialized).
            if (NGame.Instance?._joinCallbackHandler == null)
            {
                return;
            }

            Assembly? swAsm = typeof(SteamJoinCallbackHandler)
                .GetField("_steamJoinCallback", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
                ?.FieldType.Assembly;
            if (swAsm == null)
            {
                foreach (Assembly a in AppDomain.CurrentDomain.GetAssemblies())
                {
                    if (string.Equals(a.GetName().Name, "Steamworks.NET", StringComparison.OrdinalIgnoreCase))
                    {
                        swAsm = a;
                        break;
                    }
                }
            }
            if (swAsm == null)
            {
                _failedPermanently = true;
                Log.Warn("steam invite watcher: Steamworks.NET assembly not loaded; auto-accept Steam invites unavailable");
                return;
            }

            Type? lobbyInviteType = swAsm.GetType("Steamworks.LobbyInvite_t");
            Type? callbackOpenType = swAsm.GetType("Steamworks.Callback`1");
            if (lobbyInviteType == null || callbackOpenType == null)
            {
                _failedPermanently = true;
                Log.Warn("steam invite watcher: LobbyInvite_t or Callback<T> not found in Steamworks.NET");
                return;
            }

            Type callbackType = callbackOpenType.MakeGenericType(lobbyInviteType);
            MethodInfo? createMethod = callbackType.GetMethod("Create", BindingFlags.Public | BindingFlags.Static);
            if (createMethod == null)
            {
                _failedPermanently = true;
                Log.Warn("steam invite watcher: Callback<LobbyInvite_t>.Create not found");
                return;
            }

            Type delegateType = createMethod.GetParameters()[0].ParameterType;
            FieldInfo? fUser = lobbyInviteType.GetField("m_ulSteamIDUser", BindingFlags.Public | BindingFlags.Instance);
            FieldInfo? fLobby = lobbyInviteType.GetField("m_ulSteamIDLobby", BindingFlags.Public | BindingFlags.Instance);
            FieldInfo? fGame = lobbyInviteType.GetField("m_ulGameID", BindingFlags.Public | BindingFlags.Instance);
            MethodInfo? onInviteMethod = typeof(SteamInviteWatcher).GetMethod(
                nameof(OnLobbyInvite),
                BindingFlags.Instance | BindingFlags.NonPublic);
            if (fUser == null || fLobby == null || fGame == null || onInviteMethod == null)
            {
                _failedPermanently = true;
                Log.Warn("steam invite watcher: LobbyInvite_t fields missing");
                return;
            }

            ParameterExpression param = LinqExpr.Parameter(lobbyInviteType, "ev");
            MethodCallExpression call = LinqExpr.Call(
                LinqExpr.Constant(this),
                onInviteMethod,
                LinqExpr.Field(param, fUser),
                LinqExpr.Field(param, fLobby),
                LinqExpr.Field(param, fGame));
            Delegate handler = LinqExpr.Lambda(delegateType, call, param).Compile();

            object? cbObj = createMethod.Invoke(null, new object[] { handler });
            _callback = cbObj as IDisposable;
            _registered = cbObj != null;
            if (_registered)
            {
                Log.Info($"steam invite watcher: registered Callback<LobbyInvite_t> (appId={SteamInitializer.steamAppId})");
            }
            else
            {
                _failedPermanently = true;
                Log.Warn("steam invite watcher: Callback<LobbyInvite_t>.Create returned null");
            }
        }
        catch (Exception e)
        {
            _failedPermanently = true;
            Log.Warn("steam invite watcher: registration failed: " + e.Message);
        }
    }

    private void OnLobbyInvite(ulong inviterId, ulong lobbyId, ulong gameId)
    {
        if (_disposed || lobbyId == 0)
        {
            return;
        }
        // CGameID packs the 24-bit AppID in the low bits (bits 0..23).
        ulong appId = gameId & 0xFFFFFFUL;
        if (gameId != 0 && appId != SteamInitializer.steamAppId)
        {
            return;
        }
        long nowMs = Environment.TickCount64;
        lock (_sync)
        {
            _pending = new SteamInvite(inviterId, lobbyId, nowMs);
            _hasPending = true;
        }
        Log.Info($"steam invite received: lobby={lobbyId} from={inviterId} appId={appId}");
    }

    public bool TryPeek(out SteamInvite invite)
    {
        lock (_sync)
        {
            if (_hasPending)
            {
                invite = _pending;
                return true;
            }
        }
        invite = default;
        return false;
    }

    public bool TryTake(out SteamInvite invite)
    {
        lock (_sync)
        {
            if (_hasPending)
            {
                invite = _pending;
                _hasPending = false;
                return true;
            }
        }
        invite = default;
        return false;
    }

    public void Clear()
    {
        lock (_sync)
        {
            _hasPending = false;
        }
    }

    public void Dispose()
    {
        _disposed = true;
        Clear();
        try
        {
            _callback?.Dispose();
        }
        catch
        {
        }
        _callback = null;
        _registered = false;
    }
}
