#!/bin/bash



















set -euo pipefail
ROOT=$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)
PY=${PYTHON:-python3}
seed=$(cd "$1" && pwd); metrics=${2:-}
run=$(dirname "$seed"); name="$(basename "$run")_$(basename "$seed")"
ep=$seed
if [ ! -f "$ep/states/manifest.json" ]; then
  found=$(find "$seed" -mindepth 2 -maxdepth 4 -path '*/states/manifest.json' -not -path '*/source/*' | sort | head -2)
  [ "$(printf '%s\n' "$found" | grep -c .)" = 1 ] || { echo "need exactly one recorded episode under $seed, found: ${found:-none}" >&2; exit 2; }
  ep=$(dirname "$(dirname "$found")")
fi
[ -f "$ep/episode.json" ] || { echo "not a recorded episode (no episode.json): $ep" >&2; exit 2; }
cd "$ROOT"
rel=$(realpath -s --relative-to="$ROOT" "$ep"); case $rel in ../*) ;; *) ep=$rel ;; esac
limit=${LIMIT_FRAMES:+--limit $LIMIT_FRAMES}
hc_end=${LIMIT_FRAMES:+--end $("$PY" -c "print(${LIMIT_FRAMES} * 4 / 24)")}
export PYTHONPATH="$ROOT:$ROOT/scripts/run${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=${MUJOCO_GL:-osmesa} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

export REPLAY_TABLE_VIEW=diagonal REPLAY_TABLE_CAM=0.5,0,0.25,2.3,215,-28 REPLAY_HUMAN_WORD=1



export REPLAY_SKINNED=${REPLAY_SKINNED:-1}
IFS=$'\t' read -r condition task tag title < <("$PY" scripts/run/video_label.py "$ep")
echo "episode $ep: task $task, condition $condition, label '$tag'"
export REPLAY_TITLE=$title REPLAY_CONDITION=$tag



[ "$task" != unknown ] && export REPLAY_TASK=$task
case $condition in
  robot)
    REPLAY_ROBOT_CAMS=1 "$PY" scripts/run/replay_grid.py "$ep" --mode dialogue --speed 4 \
      --out "$run/${name}_robotcams_t1_4x.mp4" ${metrics:+--metrics-json "$metrics"} $limit
    "$PY" scripts/run/fruit_skewer/robot_headcam.py "$ep" "$run/${name}_robot_headcam_4x.mp4" --speed 4 --fps 24 --tag "$tag" $hc_end
    ;;
  solo|pair)
    eyes=$([ "$condition" = pair ] && echo 1 || echo 0)
    REPLAY_HUMAN_ROW=1 REPLAY_PARTNER_EYES=$eyes "$PY" scripts/run/replay_grid.py "$ep" --mode dialogue --speed 4 \
      --out "$run/${name}_humanrow_4x.mp4" ${metrics:+--metrics-json "$metrics"} $limit
    ;;
  *) echo "unsupported condition '$condition' (robot, solo, pair)" >&2; exit 2 ;;
esac
