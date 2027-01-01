#!/bin/sh
# The builder appends a SHA-256 pinned tar.gz after the final exit.
set -eu
umask 077

fail() { printf '%s\n' "$*" >&2; exit 1; }
case "${1:-}" in
    -h|--help)
        cat <<'HELP'
LP-LatentPilot · Linux x86_64 · NVIDIA CUDA 13.0
用法  sh ./LP-LatentPilot.run [选项]
  --prefix 目录      安装到新目录或空目录，默认 ~/LP-LatentPilot
  --wheel-dir 目录   仅从本地目录安装匹配的依赖，不联网
  --official         直接从官方源下载，默认先尝试镜像
  --prepare          在未挂载 GPU 的机器上预装相同的 CUDA 环境
  --no-desktop       不创建当前用户的应用菜单快捷方式
  --start            安装成功后启动
  --verify           仅校验内置安装文件
  -h, --help         显示帮助
HELP
        exit 0 ;;
esac
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail '需要 Linux x86_64。'
for cmd in tail sha256sum tar gzip mkdir mktemp getconf; do
    command -v "$cmd" >/dev/null 2>&1 || fail "请先安装 $cmd。"
done
libc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
case "$libc" in
    'glibc '*) v=${libc#* }; major=${v%%.*}; minor=${v#*.}
        if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "${minor%%.*}" -lt 28 ]; }; then
            fail '需要 glibc 2.28 或更高版本。'
        fi ;;
    *) fail '需要带 glibc 的 Linux 发行版。' ;;
esac
tmp=$(mktemp -d -- "${TMPDIR:-/tmp}/lp-install.XXXXXXXXXX") || fail '无法创建临时目录。'
trap 'rm -rf -- "$tmp"' EXIT
trap 'exit 130' INT TERM HUP
tail -c +@@OFFSET@@ -- "$0" > "$tmp/payload.tar.gz"
hash=$(sha256sum < "$tmp/payload.tar.gz")
[ "${hash%% *}" = '@@DIGEST@@' ] || fail '安装文件校验失败，文件可能损坏或不完整。'
if [ "${1:-}" = --verify ]; then
    [ "$#" = 1 ] || fail '--verify 需要单独使用。'
    echo 'LP-LatentPilot · 安装文件 SHA-256 校验通过。'
    exit 0
fi
tar --no-same-owner -xzf "$tmp/payload.tar.gz" -C "$tmp"
mkdir -p "$tmp/app/local/runtime"
tar --no-same-owner -xzf "$tmp/python.tar.gz" -C "$tmp/app/local/runtime" --strip-components=1
python="$tmp/app/local/runtime/bin/python3.12"
[ -x "$python" ] || fail '临时目录无法执行文件，请设置 TMPDIR 指向可执行的目录。'
"$python" -I -B -X utf8 "$tmp/app/tools/linux/installer.py" "$@"
exit 0
