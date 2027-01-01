#!/bin/sh
# The builder appends a SHA-256 pinned tar.gz after the final exit.
set -eu
umask 077

case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in
    zh*|ZH*) lang=zh-CN ;;
    *) lang=en ;;
esac
mode=install
expect=
options=0
for arg do
    if [ "$expect" = lang ]; then
        lang=$arg
        expect=
    elif [ "$expect" = value ]; then
        expect=
    else
        case "$arg" in
            --lang) expect=lang ;;
            --lang=*) lang=${arg#--lang=} ;;
            --prefix|--wheel-dir) expect=value; options=$((options+1)) ;;
            -h|--help) mode=help ;;
            --verify) mode=verify; options=$((options+1)) ;;
            *) options=$((options+1)) ;;
        esac
    fi
done
if [ "$expect" = lang ] || { [ "$lang" != en ] && [ "$lang" != zh-CN ]; }; then
    echo 'Usage / 用法  --lang en|zh-CN' >&2
    exit 2
fi
say() { if [ "$lang" = en ]; then printf '%s\n' "$2"; else printf '%s\n' "$1"; fi; }
fail() { say "$1" "$2" >&2; exit 1; }
if [ "$mode" = help ]; then
    if [ "$lang" = en ]; then
        cat <<'HELP'
LP-LatentPilot · Linux x86_64 · NVIDIA CUDA 13.0
Usage  sh ./LP-LatentPilot.run [options]
  --lang en|zh-CN   Setup language and initial canvas language
  --prefix DIR      New or empty directory (default ~/LP-LatentPilot)
  --wheel-dir DIR   Use matching local packages only, with no network access
  --official        Skip mirrors and download from official sources
  --prepare         Install the same CUDA environment without a GPU check
  --no-desktop      Skip the application menu shortcut
  --start           Open the trainer after installation
  --verify          Check the embedded payload only
  -h, --help        Show this help
HELP
    else
        cat <<'HELP'
LP-LatentPilot · Linux x86_64 · NVIDIA CUDA 13.0
用法  sh ./LP-LatentPilot.run [选项]
  --lang zh-CN|en    安装语言及画布初始语言
  --prefix 目录      安装到新目录或空目录，默认 ~/LP-LatentPilot
  --wheel-dir 目录   仅从本地目录安装匹配的依赖，不联网
  --official         直接从官方源下载，默认先尝试镜像
  --prepare          在未挂载 GPU 的机器上预装相同的 CUDA 环境
  --no-desktop       不创建当前用户的应用菜单快捷方式
  --start            安装成功后启动
  --verify           仅校验内置安装文件
  -h, --help         显示帮助
HELP
    fi
    exit 0
fi
if [ "$mode" = verify ] && [ "$options" != 1 ]; then
    fail '--verify 只能与 --lang 一起使用。' 'Only --lang can accompany --verify.'
fi
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail '需要 Linux x86_64。' 'Linux x86_64 is required.'
for cmd in tail sha256sum tar gzip mkdir mktemp getconf; do
    command -v "$cmd" >/dev/null 2>&1 || fail "请先安装 $cmd。" "Install $cmd first."
done
libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
case "$libc" in
    'glibc '*) v=${libc#* }; major=${v%%.*}; minor=${v#*.}
        if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "${minor%%.*}" -lt 28 ]; }; then
            fail '需要 glibc 2.28 或更高版本。' 'glibc 2.28 or later is required.'
        fi ;;
    *) fail '需要带 glibc 的 Linux 发行版。' 'Use a Linux distribution with glibc.' ;;
esac
tmp=$(mktemp -d -- "${TMPDIR:-/tmp}/lp-install.XXXXXXXXXX") || fail '无法创建临时目录。' 'Cannot create a temporary directory.'
trap 'rm -rf -- "$tmp"' EXIT
trap 'exit 130' INT TERM HUP
tail -c +@@OFFSET@@ -- "$0" > "$tmp/payload.tar.gz"
hash=$(sha256sum < "$tmp/payload.tar.gz")
[ "${hash%% *}" = '@@DIGEST@@' ] || fail '安装文件校验失败，文件可能损坏或不完整。' 'The installer is incomplete or damaged. Check its SHA-256 hash.'
if [ "$mode" = verify ]; then
    say 'LP-LatentPilot · 安装文件 SHA-256 校验通过。' 'LP-LatentPilot · Payload SHA-256 verified.'
    exit 0
fi
tar --no-same-owner -xzf "$tmp/payload.tar.gz" -C "$tmp"
mkdir -p "$tmp/app/local/runtime"
tar --no-same-owner -xzf "$tmp/python.tar.gz" -C "$tmp/app/local/runtime" --strip-components=1
python="$tmp/app/local/runtime/bin/python3.12"
[ -x "$python" ] || fail '临时目录无法执行文件，请设置 TMPDIR 指向可执行的目录。' 'Set TMPDIR to a directory that allows execution.'
"$python" -I -B -X utf8 "$tmp/app/tools/linux/installer.py" "$@"
exit 0
