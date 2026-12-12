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

# macOS: the archive must run on its own and wherever the desktop app installs.
# Every Mach-O loads only system libraries and files in lib/, through rpaths
# relative to itself; the newest minimum macOS among them (MLX wheels set it)
# may not exceed bundle.macOS.minimumSystemVersion of the desktop app, which
# downloads this archive.
case "$target" in
  *apple-darwin)
    conf="$root/rust/tachyon-desktop/tauri.conf.json"
    floor=$(plutil -extract bundle.macOS.minimumSystemVersion raw -o - "$conf" 2>/dev/null) \
      || { echo "package: no bundle.macOS.minimumSystemVersion in $conf" >&2; exit 1; }
    machos=()
    while IFS= read -r -d '' f; do
      case "$(file -b "$f")" in Mach-O*) machos+=("$f") ;; esac
    done < <(find "$stage" -type f -print0)
    need=0
    for f in "${machos[@]}"; do
      rel=${f#"$stage"/}
      for rp in $(otool -l "$f" | awk '/cmd LC_RPATH/{getline; getline; print $2}'); do
        case "$rp" in @*) ;; *) echo "package: $rel has rpath $rp outside the archive" >&2; exit 1 ;; esac
      done
      while read -r dep _; do
        case "$dep" in
          /System/Library/* | /usr/lib/*) ;;
          @rpath/* | @executable_path/* | @loader_path/*)
            [ -f "$stage/lib/${dep##*/}" ] || { echo "package: $rel needs $dep, not in lib/" >&2; exit 1; } ;;
          *) echo "package: $rel links $dep outside the archive" >&2; exit 1 ;;
        esac
      done < <(otool -L "$f" | tail -n +2)
      v=$(otool -l "$f" | awk '/cmd LC_BUILD_VERSION/{b=1} b && $1=="minos"{print $2; exit}
                               /cmd LC_VERSION_MIN_MACOSX/{m=1} m && $1=="version"{print $2; exit}')
      [ -n "$v" ] && need=$(printf '%s\n%s\n' "$need" "$v" | sort -V | tail -1)
    done
    if [ "$(printf '%s\n%s\n' "$need" "$floor" | sort -V | tail -1)" != "$floor" ]; then
      echo "package: $name needs macOS $need, the desktop app declares $floor (tauri.conf.json)" >&2
      exit 1
    fi
    echo "package: $name runs on macOS $need or newer (app minimum $floor)" >&2
    ;;
esac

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
