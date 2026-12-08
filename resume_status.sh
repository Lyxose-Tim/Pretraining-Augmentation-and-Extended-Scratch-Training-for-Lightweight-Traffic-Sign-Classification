#!/usr/bin/env bash
set -euo pipefail
cd /root/experiments/traffic_signs
/root/experiments/traffic_signs/resume_pipeline.sh --status
if [[ -f results/schedule/heartbeat.json ]]; then echo '--heartbeat--'; cat results/schedule/heartbeat.json; fi
if [[ -f results/schedule/daemon.pid ]]; then pid=$(cat results/schedule/daemon.pid); if kill -0 "$pid" 2>/dev/null; then ps -p "$pid" -o pid=,etimes=,cmd=; else echo "daemon_pid=$pid not alive"; fi; fi
