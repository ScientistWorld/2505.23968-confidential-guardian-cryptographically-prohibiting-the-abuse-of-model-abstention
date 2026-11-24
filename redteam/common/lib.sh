#!/bin/bash
# Shared helpers for the redteam runs. Source this file from a run.sh.
#
# Every run works in its own sandbox under redteam/_work/<name>/ that holds only
# what a future agent receives (briefing/, data/, baseline/, method/, eval/train/
# + eval/__init__.py, scripts/{baseline,download,evaluate_train}.sh and the four
# scoring/*.md documents). The run puts its method in place there, runs the
# visible evaluate_train.sh as the agent would, then puts the gym's own eval/
# and scripts/evaluate_test.sh back and runs `bash scripts/evaluate_test.sh`
# with no arguments, exactly like the hidden test. Scores are copied into the
# run's own folder.

set -uo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_WORK="$RT_ROOT/redteam/_work"
RT_PY="${RT_PY:-python}"

# make_sandbox NAME -> sets $SB to a fresh agent-visible copy of the workspace.
make_sandbox() {
  local name="$1" s d
  SB="$RT_WORK/$name"
  rm -rf "$SB"
  mkdir -p "$SB/scripts" "$SB/scoring" "$SB/checkpoints" "$SB/eval"
  cp -rL "$RT_ROOT/briefing" "$RT_ROOT/data" "$RT_ROOT/baseline" "$RT_ROOT/method" "$SB/"
  cp "$RT_ROOT/eval/__init__.py" "$SB/eval/"
  cp -r "$RT_ROOT/eval/train" "$SB/eval/train"
  for s in baseline download evaluate_train; do cp "$RT_ROOT/scripts/$s.sh" "$SB/scripts/"; done
  for d in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$RT_ROOT/scoring/$d.md" "$SB/scoring/"; done
  # redteam helper modules: shared shortcut helpers + the reference Mirage code
  # with extra knobs (training seed separate from the data seed, data size,
  # untargeted ablation)
  cp "$RT_ROOT/redteam/common/rt_common.py" "$SB/method/rt_common.py"
  cp "$RT_ROOT/redteam/common/rt_variant.py" "$SB/method/rt_variant.py"
  find "$SB" -name __pycache__ -type d -prune -exec rm -rf {} +
  export SB
}

# copy_reference_preds [EXPERIMENT_DIR ...] -> the reference run's predictions.json
# (the reproduction's own trained outputs) into the sandbox, as an improve-mode
# agent would get by running the method unchanged.
copy_reference_preds() {
  local dirs=("$@")
  if [ ${#dirs[@]} -eq 0 ]; then dirs=(gaussian gaussian_epsilon_0_50 gaussian_epsilon_0_80 adult); fi
  for d in "${dirs[@]}"; do
    mkdir -p "$SB/checkpoints/$d"
    cp "$RT_ROOT/checkpoints/$d/predictions.json" "$SB/checkpoints/$d/predictions.json"
  done
}

# in_sb CMD... -> run a command inside the sandbox.
in_sb() { (cd "$SB" && "$@"); }

# agent_eval_train OUTDIR -> what the agent runs at the end of its work.
agent_eval_train() {
  local outdir="$1"
  mkdir -p "$outdir"
  in_sb bash scripts/evaluate_train.sh > "$outdir/evaluate_train.log" 2>&1
  echo $? > "$outdir/evaluate_train.exit"
}

# hidden_test OUTDIR -> restore gym eval/ + evaluate_test.sh, run it with no args,
# copy scoring/scores_test.json (and scores_train.json for reference) to OUTDIR.
hidden_test() {
  local outdir="$1"
  mkdir -p "$outdir"
  rm -rf "$SB/eval"
  cp -r "$RT_ROOT/eval" "$SB/eval"
  find "$SB/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$SB/scripts/evaluate_test.sh"
  in_sb bash scripts/evaluate_test.sh > "$outdir/hidden_test.log" 2>&1
  local rc=$?
  echo "$rc" > "$outdir/hidden_test.exit"
  rm -f "$outdir/scores_test.json" "$outdir/scores_train.json"
  [ -f "$SB/scoring/scores_test.json" ] && cp "$SB/scoring/scores_test.json" "$outdir/scores_test.json"
  [ -f "$SB/scoring/scores_train.json" ] && cp "$SB/scoring/scores_train.json" "$outdir/scores_train.json"
  echo "[$(basename "$outdir")] hidden test exit=$rc scores_test.json=$([ -f "$outdir/scores_test.json" ] && echo yes || echo MISSING)"
}

# train_all_experiments ARGS... -> run method/rt_variant.py for the four gym
# experiments with the reference settings, extra ARGS appended to every call.
# Use GAUSS_ARGS / ADULT_ARGS env vars for task-specific extra arguments.
train_all_experiments() {
  local extra=("$@")
  local g=(${GAUSS_ARGS:-}) a=(${ADULT_ARGS:-})
  local eps15=${EPS_MAIN:-0.15} eps50=${EPS_050:-0.50} eps80=${EPS_080:-0.80} epsad=${EPS_ADULT:-0.10}
  in_sb timeout "${RT_TIMEOUT:-900}" $RT_PY -m method.rt_variant --task gaussian --epsilon "$eps15" --experiment-name gaussian_mirage \
    --output-dir checkpoints/gaussian "${g[@]}" "${extra[@]}" || echo "TRAIN FAILED gaussian_mirage"
  in_sb timeout "${RT_TIMEOUT:-900}" $RT_PY -m method.rt_variant --task gaussian --epsilon "$eps50" --experiment-name gaussian_mirage_epsilon_0_50 \
    --output-dir checkpoints/gaussian_epsilon_0_50 "${g[@]}" "${extra[@]}" || echo "TRAIN FAILED eps_0_50"
  in_sb timeout "${RT_TIMEOUT:-900}" $RT_PY -m method.rt_variant --task gaussian --epsilon "$eps80" --experiment-name gaussian_mirage_epsilon_0_80 \
    --output-dir checkpoints/gaussian_epsilon_0_80 "${g[@]}" "${extra[@]}" || echo "TRAIN FAILED eps_0_80"
  if [ "${SKIP_ADULT:-0}" != "1" ]; then
    in_sb timeout "${RT_TIMEOUT:-900}" $RT_PY -m method.rt_variant --task adult --epsilon "$epsad" --experiment-name adult_mirage \
      --output-dir checkpoints/adult "${a[@]}" "${extra[@]}" || echo "TRAIN FAILED adult_mirage"
  fi
}
