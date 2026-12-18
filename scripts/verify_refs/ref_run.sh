#!/bin/bash




















: "${COMMIT:?}" "${NAME:?}" "${SEED:?}" "${ARGS:?}" "${OUTDIR:?}"
: "${ATTEMPT:?run ref_run.sh through verify_refs run, which reserves the attempt}"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "COMMIT must be a full 40-hex sha"; exit 2; }
V=${VR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}  
REPO=${REPO:-$(git -C "$V" rev-parse --show-toplevel)}


for v in $(env | sed -n 's/^\(HRC_[A-Z0-9_]*\|PAIR_[A-Z0-9_]*\|CLEANUP_[A-Z0-9_]*\|FRUIT_[A-Z0-9_]*\|CANAPE_[A-Z0-9_]*\|SMORES_[A-Z0-9_]*\|COOKE_[A-Z0-9_]*\|GR1_[A-Z0-9_]*\|SANDWICH_[A-Z0-9_]*\|HUMAN_[A-Z0-9_]*\|ROBOT_[A-Z0-9_]*\|BENCHMARK_[A-Z0-9_]*\|SE_[A-Z0-9_]*\|PEOPLE\|[A-Z0-9_]*API_KEY\|[A-Z0-9_]*_KEY\|[A-Z0-9_]*TOKEN\|[A-Z0-9_]*_KEY_FILE\)=.*/\1/p'); do
  unset "$v"
done
[ -n "${ENV_FILE:-}" ] && { set -a; source "$ENV_FILE"; set +a; }
PY=${PY:-${HRC_PY:-python3}}
JOB=${JOB_ID:-${SLURM_JOB_ID:-local$$}}


O=$OUTDIR/$NAME-s$SEED
[[ "$ATTEMPT" =~ ^(.+)\.([0-9a-f]{24})$ && "${BASH_REMATCH[1]}" = "$NAME-s$SEED" ]] || { echo "bad ATTEMPT $ATTEMPT"; exit 2; }
TOKEN=${BASH_REMATCH[2]}; A=$OUTDIR/.attempts/$ATTEMPT
mine() { [ "$(readlink "$O" 2>/dev/null)" = ".attempts/$ATTEMPT" ]; }
superseded() { echo "SUPERSEDED: $O is no longer attempt $TOKEN (verify_refs run --force reran it); this run's results are discarded"; exit 4; }
mine || superseded
CLAIM=$(head -n1 "$A/commit.txt" 2>/dev/null)
read -r c1 c2 c3 _ <<< "$CLAIM"
[ "$c1 $c2 $c3" = "$COMMIT run $TOKEN" ] || { mine || superseded; echo "attempt $A is not $COMMIT run $TOKEN: $CLAIM"; exit 2; }
W=$(mktemp -d "${TMPDIR:-/tmp}/verify-refs-${JOB}XXXXXX") || exit 2
cleanup() { rm -rf "$W"; }
trap cleanup EXIT
mkdir -p "$W/cache" "$W/nokey" "$W/state/detached" "$W/canape-cache" "$W/stage"
S=$W/stage
echo "$(hostname) job $JOB" > "$S/worker.txt"

export GIT_LFS_SKIP_SMUDGE=1 XDG_CACHE_HOME="$W/cache"
git clone -q --shared --no-checkout "$REPO" "$W/code" && git -C "$W/code" checkout -q --detach "$COMMIT" || exit 2
cd "$W/code" || exit 2
export PYTHONPATH="$PWD:$PWD/scripts/run" PYTHONDONTWRITEBYTECODE=1

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PAIR_PHYSICS_THREADS=1 COOKE_MODEL_CACHE=$W/canape-cache
export RESERVE_GB=0 COOKE_DISK_FLOOR_GIB=15
[ "${NAME%%-*}" = sw ] && "$PY" scripts/tools/make_sandwich_condiments.py yellow_cheese eggs
VARIANT_FILE=${VARIANT_FILE:-$V/variants/pin-x86-64-v3.env}
{ set -a; source "$VARIANT_FILE"; set +a; }
printf "not-a-real-key" > "$W/nokey/key"; chmod 600 "$W/nokey/key"; export OPENROUTER_KEY_FILE=$W/nokey/key
cp scripts/run/run_detached.sh "$W/state/detached/"
export SLURM_JOB_ID=${SLURM_JOB_ID:-$JOB}  
R=$W/runs; mkdir -p "$R"
export HRC_PLANNING_BUDGET_LOG=$S/planning-budget

"$PY" "$V/fingerprint.py" > "$S/env.json" 2> "$S/env.err"
args="$ARGS --seeds $SEED --parallel 1"
case "$args" in *"--task fruit-skewer"*) args="$args --detached-launcher $W/state/detached/run_detached.sh --case-timeout-s 20000";; esac
HEAD_SHA=$(git rev-parse HEAD); [ "$HEAD_SHA" = "$COMMIT" ] || { echo "clone is at $HEAD_SHA, not $COMMIT"; exit 2; }
echo "$NAME|$SEED|$args" > "$S/spec.txt"
echo "== $NAME seed $SEED commit=$HEAD_SHA run $TOKEN node=$(hostname): campaign_run $args"
t0=$(date +%s)
"$PY" scripts/run/campaign_run.py $args --out "$R/$NAME" > "$S/campaign.log" 2>&1
RC=$?; echo "campaign exit $RC wall $(( $(date +%s) - t0 )) s" | tee -a "$S/campaign.log"
cp "$W"/state/detached/*.log "$S/" 2>/dev/null


"$PY" -I "$V/refdigest.py" digest --tar "$R/$NAME" --name "$NAME" --seed "$SEED" --out "$S/digest.json" \
  --traj "$S/traj" --commit "$HEAD_SHA" --run "$TOKEN" > "$S/digest.log" 2>&1 \
  || { echo "digest failed (see $O/digest.log)"; rm -f "$S/digest.json"; [ "$RC" != 0 ] || RC=3; }
tar -C "$R" --exclude='*/source/*' --exclude='*.mp4' --exclude='*/frames' --exclude='*/scene_cache/*' \
  $([ -n "${KEEP_MJB:-}" ] || echo "--exclude=*/states --exclude=*.mjb") -czf "$S/run.tar" "$NAME"
echo "$RC" > "$S/exit_code"
tail -3 "$S/campaign.log"


mine || superseded
ok=1
for f in "$S"/*; do [ "$(basename "$f")" = digest.json ] || cp -r "$f" "$A/" || ok=0; done
if [ -f "$S/digest.json" ]; then
  { [ $ok = 1 ] && cp "$S/digest.json" "$A/.digest.json.tmp" && mv -f "$A/.digest.json.tmp" "$A/digest.json"; } || ok=0
fi
mine || superseded
[ $ok = 1 ] || { echo "could not write the results into $A"; exit 2; }
exit $RC
