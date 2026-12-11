#!/usr/bin/env bash
# Packs a built tachyon-cli into a release archive.
#
# usage: tools/release/package.sh --target TRIPLE --version X.Y.Z --bin PATH \
#          [--bin PATH ...] --out DIR [--mlx-lib DIR]
#
# --mlx-lib is the MLX library directory the binary was linked against (for a
# pip install: <venv>/lib/python3.*/site-packages/mlx/lib). The archive then
# carries libmlx, its dependencies and mlx.metallib in lib/, and the binaries
# that link MLX find them through @executable_path/../lib instead of the build
# machine's paths. Prints the archive path.
set -euo pipefail

target='' version='' bins=() out='' mlx_lib=''
while [ $# -gt 0 ]; do
  case "$1" in
    --target) target=$2; shift 2 ;;
    --version) version=$2; shift 2 ;;
    --bin) bins+=("$2"); shift 2 ;;
    --out) out=$2; shift 2 ;;
    --mlx-lib) mlx_lib=$2; shift 2 ;;
    *) echo "package: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$target" ] && [ -n "$version" ] && [ ${#bins[@]} -gt 0 ] && [ -n "$out" ] \
  || { echo "package: --target, --version, --bin and --out are required" >&2; exit 2; }
for bin in "${bins[@]}"; do
  [ -f "$bin" ] || { echo "package: no binary at $bin" >&2; exit 1; }
done

root=$(cd "$(dirname "$0")/../.." && pwd)
name="tachyon-$version-$target"
stage="$out/$name"
rm -rf "$stage"
mkdir -p "$stage/bin"
cp "${bins[@]}" "$stage/bin/"
cp "$root/LICENSE" "$root/NOTICE" "$root/README.md" "$stage/"
cp -R "$root/third_party" "$stage/third_party"

if [ -n "$mlx_lib" ]; then
  mkdir -p "$stage/lib"
  cp "$mlx_lib/libmlx.dylib" "$mlx_lib/mlx.metallib" "$stage/lib/"
  # libmlx links its siblings through @rpath; bring every one it names.
  for dep in $(otool -L "$mlx_lib/libmlx.dylib" | awk '/@rpath\//{print $1}' | sed 's|@rpath/||'); do
    [ "$dep" = libmlx.dylib ] || cp "$mlx_lib/$dep" "$stage/lib/"
  done
  # Binaries that link MLX: drop the build machine's rpaths, point at the
  # bundled lib/, re-sign.
  for exe in "$stage"/bin/*; do
    grep -q '@rpath/libmlx' < <(otool -L "$exe") || continue
    for rp in $(otool -l "$exe" | awk '/cmd LC_RPATH/{getline; getline; print $2}' | sort -u); do
      case "$rp" in @*) ;; *) install_name_tool -delete_rpath "$rp" "$exe" 2>/dev/null || true ;; esac
    done
    install_name_tool -add_rpath @executable_path/../lib "$exe"
    codesign --force --sign - "$exe"
  done
fi

case "$target" in
  *windows*)
    archive="$out/$name.zip"
    (cd "$out" && 7z a -tzip -bso0 "$name.zip" "$name")
    ;;
  *)
    archive="$out/$name.tar.gz"
    COPYFILE_DISABLE=1 tar -C "$out" -czf "$archive" "$name"
    ;;
esac
echo "$archive"
