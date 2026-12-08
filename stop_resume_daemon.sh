#!/usr/bin/env bash
set -u
printf '%s\n' '后台模式已禁用；不会执行宽泛终止。请使用run_foreground_loop.sh前台运行。' >&2
exit 2
