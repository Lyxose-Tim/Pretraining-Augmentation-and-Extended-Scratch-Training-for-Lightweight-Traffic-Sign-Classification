#!/usr/bin/env bash
set -uo pipefail
cd /root/experiments/traffic_signs
exec /opt/conda/bin/python /root/experiments/traffic_signs/resume_pipeline.py "$@"
