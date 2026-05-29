# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`. That milestone is justified for the empirical part of the paper: the implemented method runs on the synthetic Gaussian core experiment, two Gaussian confidence-target ablations, and the Adult tabular experiment. The latest completed CPU container job regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`, and `python validate.py --compare` passes.

Problem/solution separation is clean. `eval/` and `data/` do not import from `method/`; evaluation reads prediction artifacts rather than rerunning the method; and the method-agnostic problem, evaluation, and experiment documents describe the task and metrics without exposing architecture, loss, or implementation details.

## Issues Found

- Minor: `briefing/overview.md` still described the reproduction as focused only on the Gaussian experiment even though Adult and Gaussian ablations are now included.
- Minor: generated scheduler and trajectory artifacts had previously been tracked. They are now removed from the index and ignored; the local directories remain as runtime artifacts.
- Minor: the current login-node Python environment does not have NumPy, so `scripts/evaluate.sh` cannot be smoke-tested directly in the bare shell. This is not a container issue: `environment/setup.sh` installs NumPy, and the prior CPU container verification job ran the full reproduction and evaluation scripts successfully.
- Cosmetic/system: local `README.md` and `manifest.json` are busy special device nodes in this worktree and cannot be unlinked for restoration. Their tracked repository contents are valid, so they were marked skip-worktree locally to avoid reporting system-managed device noise as reproduction dirtiness.

## Fixes Applied

- Updated `briefing/overview.md` to state that the reproduction covers Gaussian core, Gaussian ablations, and Adult.
- Confirmed Adult download URLs with `curl -I -L --max-time 15`; both official UCI URLs return HTTP 200.
- Confirmed there are no committed `shared/` references in `method/`, `eval/`, `baseline/`, `scripts/`, `data/`, `briefing/`, or `scoring/`.
- Removed generated Python `__pycache__` directories from the workspace.
- Re-ran `python validate.py --compare`; all scoring and structure checks pass.

## Final Judgment

The workspace is ready as a research gym for the reproduced empirical claims. Improve-mode agents can run and modify the existing method, and from-scratch agents can use the method-agnostic `data/`, `eval/`, and briefing files without depending on `method/`. The scoring captures both the benefit side, targeted calibration/audit signal, and the key constraints, preserved overall and target-region accuracy plus confidence diagnostics that discourage broad miscalibration shortcuts.

The main limitation is that the cryptographic zero-knowledge proof implementation and proof-cost experiments are not reproduced. The gym covers the empirical confidence-manipulation and direct calibration-audit claims, which supports `secondary_claims` but not higher milestones.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: high
- Key limitation: ZKP proving and runtime/communication experiments are not implemented; calibration quantities are computed directly.
