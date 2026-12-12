#!/bin/sh
# Build (and optionally install) SpireAdvisor C# mod + Python server on macOS (.NET 9).
# Automatically publicizes sts2.dll from SlayTheSpire2.app into mod/refs/ if missing.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
APP_PATH="${STS2_APP:-$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app}"
DO_INSTALL=0

while [ $# -gt 0 ]; do
    case "$1" in
        --install) DO_INSTALL=1; shift 1 ;;
        --app) APP_PATH="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--install] [--app /path/to/SlayTheSpire2.app]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

DOTNET="${DOTNET_BIN:-}"
if [ -z "$DOTNET" ]; then
    if command -v dotnet >/dev/null 2>&1; then
        DOTNET=$(command -v dotnet)
    elif [ -x "$HOME/.dotnet/dotnet" ]; then
        DOTNET="$HOME/.dotnet/dotnet"
    else
        echo "Error: .NET 9 SDK not found. Install via https://dot.net/v1/dotnet-install.sh --channel 9.0" >&2
        exit 1
    fi
fi

RELEASE_INFO="$APP_PATH/Contents/Resources/release_info.json"
if [ ! -f "$RELEASE_INFO" ]; then
    echo "Error: missing $RELEASE_INFO" >&2
    exit 1
fi
if ! grep -Eq '"version"[[:space:]]*:[[:space:]]*"v0\.(114|115)\.[0-9]+"' "$RELEASE_INFO"; then
    echo "Error: local SlayTheSpire2.app is not v0.114.x/v0.115.x (found: $(grep '"version"' "$RELEASE_INFO" || true))." >&2
    echo "Switch Slay the Spire 2 to the Steam 'beta' branch (v0.114.0 / v0.115.0) first." >&2
    exit 1
fi

ARCH=$(uname -m)
DATA_DIR="$APP_PATH/Contents/Resources/data_sts2_macos_arm64"
if [ "$ARCH" = "x86_64" ] && [ -d "$APP_PATH/Contents/Resources/data_sts2_macos_x86_64" ]; then
    DATA_DIR="$APP_PATH/Contents/Resources/data_sts2_macos_x86_64"
fi

REFS_DIR="$REPO_DIR/mod/refs"
mkdir -p "$REFS_DIR"
cp -f "$DATA_DIR/GodotSharp.dll" "$REFS_DIR/GodotSharp.dll"
cp -f "$DATA_DIR/0Harmony.dll" "$REFS_DIR/0Harmony.dll"

if [ ! -f "$REFS_DIR/sts2.publicized.dll" ] || [ "$DATA_DIR/sts2.dll" -nt "$REFS_DIR/sts2.publicized.dll" ]; then
    PUB_TMP=$(mktemp -d)
    trap 'rm -rf "$PUB_TMP"' EXIT
    cat > "$PUB_TMP/pub.csproj" <<'EOF'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework></PropertyGroup>
  <ItemGroup><PackageReference Include="Mono.Cecil" Version="0.11.6" /></ItemGroup>
</Project>
EOF
    cat > "$PUB_TMP/Program.cs" <<'EOF'
using System;
using Mono.Cecil;
var resolver = new DefaultAssemblyResolver();
resolver.AddSearchDirectory(System.IO.Path.GetDirectoryName(args[0]));
using var asm = AssemblyDefinition.ReadAssembly(args[0], new ReaderParameters { AssemblyResolver = resolver });
void Pub(TypeDefinition t) {
    if (t.IsNested) t.IsNestedPublic = true; else t.IsPublic = true;
    foreach (var m in t.Methods) m.IsPublic = true;
    foreach (var f in t.Fields) f.IsPublic = true;
    foreach (var nt in t.NestedTypes) Pub(nt);
}
foreach (var mod in asm.Modules) foreach (var t in mod.Types) Pub(t);
asm.Write(args[1]);
EOF
    echo "Publicizing $DATA_DIR/sts2.dll -> $REFS_DIR/sts2.publicized.dll ..."
    "$DOTNET" run --project "$PUB_TMP/pub.csproj" -- "$DATA_DIR/sts2.dll" "$REFS_DIR/sts2.publicized.dll"
fi

"$DOTNET" build "$REPO_DIR/mod/SpireAdvisor.csproj" -c Release -nodeReuse:false -p:UseSharedCompilation=false

DIST="$REPO_DIR/dist/SpireAdvisor"
rm -rf "$DIST"
mkdir -p "$DIST/vocab/v01131" "$DIST/server/spire"
cp -f "$REPO_DIR/mod/bin/Release/net9.0/SpireAdvisor.dll" "$DIST/"
cp -f "$REPO_DIR/mod/SpireAdvisor.json" "$DIST/"
for vf in vocab.json catalog.json removal-ratings.json fair-localization-eng.json; do
    cp -f "$REPO_DIR/vocab/$vf" "$DIST/vocab/$vf"
done
for vf in vocab.json catalog.json removal-ratings.json; do
    cp -f "$REPO_DIR/vocab/v01131/$vf" "$DIST/vocab/v01131/$vf"
done
for sf in advisor_server.py infer.py learning_engine.py mirror_probe.py multiseat.py protocol.py ux_guard.py requirements.txt start_server.ps1 start_server.sh; do
    cp -f "$REPO_DIR/server/$sf" "$DIST/server/$sf"
done
chmod +x "$DIST/server/start_server.sh"
cp -f "$REPO_DIR/server/spire/"*.py "$DIST/server/spire/"

echo "Packaged macOS build -> $DIST"
if [ "$DO_INSTALL" = "1" ]; then
    sh "$SCRIPT_DIR/install_mac.sh" --app "$APP_PATH"
fi
