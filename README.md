# Confidential Guardian: Cryptographically Prohibiting the Abuse of Model Abstention

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.23968"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.23968-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.23968](https://arxiv.org/abs/2505.23968) |
|:---|:---|
| **Domain** | Trustworthy ML / calibration / model auditing |
| **TL;DR** | The paper shows that confidence-based abstention can be maliciously manipulated and proposes calibration auditing with verified inference as a defense. |

## Summary

The paper studies a threat where a model provider lowers confidence for targeted inputs so an abstention mechanism can disadvantage those inputs while preserving accuracy. Mirage implements this by fine-tuning with a KL target distribution that is close to uniform but still biased toward the correct class. Confidential Guardian audits the deployed model by checking calibration on a reference set, with a zero-knowledge proof protocol to prevent fabricated outputs while keeping model weights private. The reproduction covers the paper's synthetic Gaussian mixture experiment, two Gaussian confidence-target ablations, and the Adult tabular experiment.

## Problem

Can a classifier with an abstention option be audited to determine whether low-confidence decisions reflect legitimate uncertainty rather than artificial confidence suppression in a targeted input region?

## The paper's method

The paper introduces Mirage, an uncertainty-inducing training objective that lowers confidence in a chosen input region while preserving the predicted label, and Confidential Guardian, a calibration audit framed as a zero-knowledge proof of verified inference and bin-wise calibration.

## Key results of the paper

- On the Gaussian mixture benchmark, the paper reports accuracy essentially unchanged after Mirage, 97.62% to 97.58%.
- Target-region accuracy remains 100.0%, while ECE rises from 0.0327 to 0.0910.
- The calibration gap in the targeted confidence bin reaches 0.3721, providing the audit signal.
- On Adult, the reproduced run preserves overall accuracy while increasing ECE and the targeted confidence-bin calibration gap relative to the calibrated baseline.

## Run it

```bash
pip install sciworld
sw research 2505.23968 --mode innovate --agent claude-code
sw evaluate 2505.23968
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

