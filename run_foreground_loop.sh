#!/usr/bin/env bash
set -uo pipefail
cd /root/experiments/traffic_signs
if [[ "${1:-}" == "--phase" && ( "${2:-}" == "3" || "${2:-}" == "4" ) ]]; then
  phase="$2"; shift 2
  exec /opt/conda/bin/python /root/experiments/traffic_signs/scripts/phase34_driver.py --phase "$phase" "$@"
fi
if [[ "${1:-}" == "--phase" && "${2:-}" == "2" ]]; then
  shift 2
  exec /opt/conda/bin/python /root/experiments/traffic_signs/scripts/phase2_driver.py "$@"
fi
exec /opt/conda/bin/python /root/experiments/traffic_signs/scripts/foreground_driver.py "$@"
