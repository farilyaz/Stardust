#!/bin/sh
# Installs the Stardust chess engine from its GitHub releases.
#
#   curl -fsSL https://stardustchess.online/install.sh | sh
#
# Settings, as environment variables (for `curl ... | sh`, put them before `sh`):
#   STARDUST_VERSION       a release tag such as v2.0.0 (default: the newest v... release)
#   STARDUST_INSTALL_DIR   where the binary goes (default: ~/.local/bin)
#   STARDUST_TARGET        a build name such as linux-x86-64 (default: detected)
#   STARDUST_DRY_RUN=1     print what would be downloaded and installed, change nothing
#   STARDUST_DOWNLOAD_URL  a mirror holding the release files (needs STARDUST_VERSION)
#
# On Windows, download the .zip for your CPU from the releases page instead.
set -eu

NAME=stardust             # the engine's name; release files are named after it
REPO=farilyaz/Stardust    # the GitHub repository that publishes releases
VERSION=${STARDUST_VERSION:-latest}
DIR=${STARDUST_INSTALL_DIR:-$HOME/.local/bin}
TARGET=${STARDUST_TARGET:-}
DRY=${STARDUST_DRY_RUN:-0}

say() { printf '%s\n' "$*" >&2; }
die() { say "error: $*"; exit 1; }

if command -v curl >/dev/null 2>&1; then
  get() { curl -fsSL --retry 3 -o "$2" "$1"; }
  exists() { curl -fsIL -o /dev/null "$1"; }
  feed() { curl -fsSL --retry 3 "https://github.com/$REPO/releases.atom"; }
elif command -v wget >/dev/null 2>&1; then
  get() { wget -q -O "$2" "$1"; }
  exists() { wget -q --spider "$1"; }
  feed() { wget -q -O - "https://github.com/$REPO/releases.atom"; }
else
  die "need curl or wget"
fi

# Pick the build for this machine.
if [ -z "$TARGET" ]; then
  os=$(uname -s)
  arch=$(uname -m)
  case "$os" in
    Darwin)
      # A shell running under Rosetta reports x86_64 on Apple silicon.
      if [ "$arch" = arm64 ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
        TARGET=macos-arm64
      else
        TARGET=macos-x86-64
      fi ;;
    Linux)
      case "$arch" in
        x86_64 | amd64)
          if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then TARGET=linux-x86-64-avx2; else TARGET=linux-x86-64; fi ;;
        aarch64 | arm64)
          # Android (Termux) and Alpine lack the C library the normal build uses.
          if [ "$(uname -o 2>/dev/null)" = Android ] || [ -f /etc/alpine-release ]; then TARGET=linux-arm64-musl; else TARGET=linux-arm64; fi ;;
        *) die "no prebuilt binary for Linux on $arch; build from source with: cargo install --git https://github.com/$REPO stardust" ;;
      esac ;;
    MINGW* | MSYS* | CYGWIN*)
      die "on Windows, download the .zip from https://github.com/$REPO/releases/latest" ;;
    *) die "no prebuilt binary for $os; build from source with: cargo install --git https://github.com/$REPO stardust" ;;
  esac
fi

if [ "$VERSION" = latest ]; then
  # Not GitHub's own "latest": a release with another kind of name, like starbreaker-5.0, can be that.
  list=$(feed) || die "could not reach github.com"
  VERSION=$(printf '%s\n' "$list" | sed -n 's|.*/releases/tag/\(v[0-9][0-9.]*\)".*|\1|p' | sort -t. -k1.2,1n -k2,2n -k3,3n | tail -1)
  [ -n "$VERSION" ] || die "could not find a release of $REPO"
fi

base=${STARDUST_DOWNLOAD_URL:-https://github.com/$REPO/releases/download/$VERSION}
asset="$NAME-$VERSION-$TARGET"
say "Installing $NAME $VERSION ($TARGET) into $DIR"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT INT TERM

# Releases from the one that added archives on ship $asset.tar.gz; older ones only the bare binary.
if exists "$base/$asset.tar.gz"; then
  file="$asset.tar.gz"
elif exists "$base/$asset"; then
  file="$asset"
else
  die "release $VERSION has no build named $asset (see https://github.com/$REPO/releases)"
fi

if [ "$DRY" = 1 ]; then
  say "dry run: would download $base/$file"
  say "dry run: would install $DIR/$NAME"
  exit 0
fi

get "$base/$file" "$tmp/$file" || die "download failed: $base/$file"

if get "$base/SHA256SUMS" "$tmp/SHA256SUMS" 2>/dev/null; then
  want=$(awk -v f="$file" '$2 == f || $2 == "*" f { print $1 }' "$tmp/SHA256SUMS")
  if command -v sha256sum >/dev/null 2>&1; then
    have=$(sha256sum "$tmp/$file" | awk '{ print $1 }')
  else
    have=$(shasum -a 256 "$tmp/$file" | awk '{ print $1 }')
  fi
  [ -n "$want" ] || die "$file is not listed in SHA256SUMS"
  [ "$want" = "$have" ] || die "checksum mismatch for $file"
  say "Checksum verified"
else
  say "warning: release $VERSION has no SHA256SUMS; skipping the checksum check"
fi

mkdir -p "$DIR"
case "$file" in
  *.tar.gz)
    tar -xzf "$tmp/$file" -C "$tmp"
    src="$tmp/$asset" ;;
  *)
    mkdir "$tmp/bare"
    mv "$tmp/$file" "$tmp/bare/$NAME"
    src="$tmp/bare" ;;
esac
[ -f "$src/$NAME" ] || die "$file has no $NAME in it"
chmod +x "$src/$NAME"
mv -f "$src/$NAME" "$DIR/$NAME"
# A file downloaded by a browser is quarantined on macOS; curl downloads are not, but clear it anyway.
[ "$(uname -s)" = Darwin ] && xattr -d com.apple.quarantine "$DIR/$NAME" 2>/dev/null || true
say "Installed $DIR/$NAME"

run=$NAME
case ":$PATH:" in
  *":$DIR:"*) ;;
  *)
    run=$DIR/$NAME
    say "$DIR is not on your PATH yet. To type just $NAME, add this line to your shell's settings:"
    say "  export PATH=\"$DIR:\$PATH\"" ;;
esac
say ""
say "Play:            $run"
say "Everything else: $run help"
