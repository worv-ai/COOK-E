#!/bin/bash
# Score rerun reference sets with the repository's scorers at COMMIT (refscore.py; offline, free): every seed's H and
# H-H scored against themselves, the unrounded AUC and the progress curve. Run it through `verify_refs score`.
# Each row records the attempts it was made from (refscore.py), and the scores are written only if no episode was
# switched to another attempt while scoring ran. Each invocation works in its own temporary folder (two scorers in one
# batch job share its job id), and the final link check and write hold each set's .lock, which `run` also holds
# while it switches an episode to a new attempt.
# Environment: COMMIT (40 hex), SETS (run-set folders, space separated: <name>-s<seed>/run.tar), [SCORES] output
# (default <first set>/scores.json), [FRUIT_SKILL] skill-check episode glob (default the packaged file), REPO,
# ENV_FILE, PY, JOB_ID, VARIANT_FILE as ref_run.sh.
: "${COMMIT:?}" "${SETS:?}"
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "COMMIT must be a full 40-hex sha"; exit 2; }
V=${VR_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}  # VR_DIR: a batch system may run a copy of this file
REPO=${REPO:-$(git -C "$V" rev-parse --show-toplevel)}
for v in $(env | sed -n 's/^\([A-Z0-9_]*API_KEY\|[A-Z0-9_]*_KEY\|[A-Z0-9_]*TOKEN\)=.*/\1/p'); do unset "$v"; done
[ -n "${ENV_FILE:-}" ] && { set -a; source "$ENV_FILE"; set +a; }
set -a; source "${VARIANT_FILE:-$V/variants/pin-x86-64-v3.env}"; set +a   # the CPU math mode the runs used
PY=${PY:-${HRC_PY:-python3}}
JOB=${JOB_ID:-${SLURM_JOB_ID:-local$$}}
W=$(mktemp -d "${TMPDIR:-/tmp}/verify-refs-score-$JOB.XXXXXX") || { echo "FAILED: no temporary folder"; exit 2; }
cleanup() { rm -rf "$W"; }
trap cleanup EXIT
mkdir -p "$W/x" "$W/cache"
export GIT_LFS_SKIP_SMUDGE=1 XDG_CACHE_HOME="$W/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
git clone -q --shared --no-checkout "$REPO" "$W/code" && git -C "$W/code" checkout -q --detach "$COMMIT" || exit 2
cd "$W/code" || exit 2
export PYTHONPATH="$PWD:$PWD/scripts/run"
FIRST=${SETS%% *}; SCORES=${SCORES:-$FIRST/scores.json}
# a score row names its set by folder name: two sets of one name would share rows
dup=$(for S in $SETS; do basename "$S"; done | sort | uniq -d | head -1)
[ -z "$dup" ] || { echo "FAILED: two run sets named '$dup' in '$SETS' (score them separately)"; exit 2; }
"$PY" - > "$W/limits.json" <<'PY'
import json, yaml
from pathlib import Path
out = {}
for t in ("sandwich", "canape", "cleanup", "fruit-skewer", "smores"):
    p = Path(f"configs/tasks/{t}/task.yaml")
    if p.is_file():
        out[t] = float(yaml.safe_load(p.read_text())["simulation_s"])
print(json.dumps(out))
PY
echo "limits $(cat "$W/limits.json")"
declare -A TASK=([sw]=sandwich [cn]=canape [cl]=cleanup [fr]=fruit-skewer [sm]=smores)
epdir() {  # the episode folder the scorer reads: the shallowest episode.json below <name>/seed-N (not source/)
  find "$1" -name episode.json -not -path '*/source/*' | awk -F/ '{print NF" "$0}' | sort -n | head -1 | cut -d' ' -f2- \
    | xargs -r dirname
}
: > "$W/runs.tsv"
: > "$W/links.tsv"
i=0
for S in $SETS; do
  set=$(basename "$S"); i=$((i+1))
  for E in "$S"/*-s*/; do
    E=${E%/}; d=$(basename "$E")
    # read the episode's current attempt itself (not through the link, which `run --force` may switch meanwhile)
    # and remember it: the scores are kept only if no episode was switched to another attempt while scoring ran
    L=$(readlink "$E" 2>/dev/null || true); A=$E; [ -z "$L" ] || A=$S/$L
    printf '%s\t%s\n' "$E" "$L" >> "$W/links.tsv"
    T=$A/run.tar; [ -f "$T" ] || continue
    # only a finished attempt (digest.json is written last): a run still writing its run.tar is not scored
    [ -f "$A/digest.json" ] || { echo "skip $set $d: no digest.json (running or failed)"; continue; }
    tok=$(awk '{for (i = 1; i < NF; i++) if ($i == "run") {print $(i + 1); exit}; exit}' "$A/commit.txt" 2>/dev/null)
    name=${d%-s*}; seed=${d##*-s}; short=${name%%-*}; cond=${name#*-}
    X=$W/x/$i/$d
    mkdir -p "$X"; tar -C "$X" -xf "$T" --exclude='*/states/*' --exclude='*.mjb' 2>/dev/null
    f=$(epdir "$X/$name/seed-$seed")
    if [ -n "$f" ]; then printf '%s\t%s\t%s\t%s\t%s\t\t%s\n' "$set" "${TASK[$short]}" "$seed" "$cond" "$f" "$tok" >> "$W/runs.tsv"
    else echo "no episode.json: $set $d"; fi
  done
done
echo "rows: $(wc -l < "$W/runs.tsv")"
[ -s "$W/runs.tsv" ] || { echo "FAILED: no run to score in '$SETS' (no <name>-s<seed>/run.tar with an episode.json)"; exit 1; }
"$PY" "$V/refscore.py" --runs "$W/runs.tsv" --limits "$W/limits.json" --out "$W/scores.json" --fruit-skill "${FRUIT_SKILL:-}"
RC=$?
# hold every set's .lock (taken by `run` while it switches an episode) from the link check until the scores are written
for S in $(printf '%s\n' $SETS | sort -u); do
  # opened read-write without truncating (on NFS an exclusive lock needs write access); a set that cannot be locked
  # is not scored
  exec {fd}<>"$S/.lock" || { echo "FAILED: cannot open $S/.lock (a set that cannot be locked is not scored)"; exit 1; }
  flock "$fd" || { echo "FAILED: cannot lock $S/.lock"; exit 1; }
done
# an episode switched to another attempt while scoring ran (`run --force`): these scores are of the old attempts
moved=0
while IFS=$'\t' read -r E L; do
  [ "$(readlink "$E" 2>/dev/null || true)" = "$L" ] || { echo "FAILED: $E changed to another attempt while scoring ran"; moved=1; }
done < "$W/links.tsv"
[ $moved = 0 ] || { echo "FAILED: the scores were not written (rerun verify_refs score)"; exit 1; }
tmp=$(mktemp "$SCORES.tmp.XXXXXX") && cp "$W/scores.json" "$tmp" && mv -f "$tmp" "$SCORES" \
  || { rm -f "${tmp:-}"; echo "FAILED: cannot write $SCORES"; exit 1; }
cp "$W/limits.json" "${SCORES%.json}.limits.json"
echo "$COMMIT $(hostname) job $JOB sets '$SETS' fruit_skill '${FRUIT_SKILL:-packaged}'" > "${SCORES%.json}.by.txt"
[ $RC = 0 ] || { echo "FAILED: refscore exit $RC (a run could not be scored; see the rows with status error in $SCORES)"; exit 1; }
echo "score done -> $SCORES"
