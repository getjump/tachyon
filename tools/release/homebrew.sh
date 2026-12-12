#!/usr/bin/env bash
# Writes the Homebrew formula for a published release to stdout, from the
# release's SHA256SUMS. The formula installs the prebuilt engine archive
# (tachyon-cli, tachyon-worker and, on Apple Silicon, MLX) into libexec and
# links the binaries into bin.
#
# usage: tools/release/homebrew.sh --version X.Y.Z --repo OWNER/NAME --sums FILE
set -euo pipefail

version='' repo='' sums=''
while [ $# -gt 0 ]; do
  case "$1" in
    --version) version=$2; shift 2 ;;
    --repo) repo=$2; shift 2 ;;
    --sums) sums=$2; shift 2 ;;
    *) echo "homebrew: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$version" ] && [ -n "$repo" ] && [ -f "$sums" ] \
  || { echo "homebrew: --version, --repo and --sums FILE are required" >&2; exit 2; }

block() {
  local target=$1 file sha
  file="tachyon-$version-$target.tar.gz"
  sha=$(awk -v f="$file" '$2 == f || $2 == "*" f {print $1}' "$sums")
  [ -n "$sha" ] || { echo "homebrew: $file is not in $sums" >&2; exit 1; }
  printf '      url "https://github.com/%s/releases/download/v%s/%s"\n      sha256 "%s"\n' \
    "$repo" "$version" "$file" "$sha"
}

mac_arm=$(block aarch64-apple-darwin)
mac_intel=$(block x86_64-apple-darwin)
linux_arm=$(block aarch64-unknown-linux-gnu)
linux_intel=$(block x86_64-unknown-linux-gnu)

cat <<EOF
class Tachyon < Formula
  desc "Latency-first LLM inference engine and server"
  homepage "https://github.com/$repo"
  version "$version"
  license "Apache-2.0"

  on_macos do
    on_arm do
$mac_arm
    end
    on_intel do
$mac_intel
    end
  end

  on_linux do
    on_arm do
$linux_arm
    end
    on_intel do
$linux_intel
    end
  end

  def install
    libexec.install Dir["*"]
    bin.install_symlink libexec/"bin/tachyon-cli", libexec/"bin/tachyon-worker"
  end

  test do
    assert_equal "tachyon-cli #{version}", shell_output("#{bin}/tachyon-cli --version").strip
  end
end
EOF
