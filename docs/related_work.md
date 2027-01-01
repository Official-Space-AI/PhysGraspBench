# Related work

What PhysGraspBench shares with other manipulation benchmarks, where its conventions come from, and what is its own.

**DexBench** (RLWRLD, https://github.com/RLWRLD/DexBench, `docs/Eval_Protocol.md`, `docs/Leaderboard_Submission.md`)
is the closest relative. It is built on IsaacLab-Arena with Newton physics. Its cells hold 120 frozen rows in row
files listed with their SHA-256. Its scorer refuses bad input with exit code 2, and its sweep is a robustness section
that never enters the score. We adopted these conventions and none of its code, tasks, objects, scenes or text.

What is ours:
- a soft object (VBD) whose force is scored against a force limit, at every substep;
- the policy commands only the jaw, on a fixed arm path;
- held-out stiffness grades of the same shape, texture and colour;
- a touch track with a modelled force sensor.

Counting a row whose simulation breaks down as a failure is our own rule.

## Conventions shared with other benchmarks

| Convention | Where else | Ours |
|---|---|---|
| Fixed, hashed rows per cell | DexBench (row files listed with SHA-256 and row count); COLOSSEUM (a fixed set of 25 episodes per perturbation). Taking rows in seed order and listing the rejected ones is ours | `freeze.py`, `docs/frozen_starts.md` |
| Tracks with declared inputs; a privileged track never ranks with the others | BEHAVIOR Challenge 2025 (winners picked per track, standard and privileged); ManiSkill-ViTac 2025 (each track evaluated on its own); TacSL (the critic sees privileged state, the actor only what the real robot has) | `protocol.TRACKS`, `runner/manifest.py` |
| Robustness sweeps kept out of the score | DexBench. COLOSSEUM does the opposite: it ranks models on how much the perturbations change their success | section 11 |
| Success and success-within-the-limit reported apart | ManiPhysicsBench (SR, Safe SR, preservation rate); SoftVTBench's early version, arXiv 2607.04234 (Goal Success and Safety Success) | PG-T2 `reported`: force compliance, success and compliant, violations among placed episodes |
| A peak over the limit fails even if the force comes back down; sustained-exceedance sensitivity beside it | SoftVTBench, arXiv 2608.18701 (peak deformation over its tolerance, recovered or not; a deformation, not a force); strain-bounded fruit grasping (arXiv 2608.23983, damage when strain stays high for five consecutive ticks) | section 2; transient allowances 0.05, 0.1, 0.2 s in section 11 |
| Numeric success criterion | GRASPA (lifted 0.15 m and held 5 s); CALVIN (lifted at least 5 cm) | PG-T1 criterion B |
| Run manifest and model card: checkpoint hash, image digest, GPU, latency | DexBench `Leaderboard_Submission.md`; BEHAVIOR 2025 submission page (image digest) | `results.py` |
| Paired comparison on the same rows | DexBench `Eval_Protocol.md` section 13 (every model replays the same start states, so two models' results on a cell are a paired comparison); RoboArena (matched initial conditions per A/B pair) | PG-T2 primary comparison |
| A table of interval half-widths by cell size, at p = 0.5 | DexBench `Eval_Protocol.md` section 10 (±12.3 points at 60 rows, ±8.8 at 120). Adding the column at 0.9 and the 50- and 30-row lines is ours | `eval_protocol.md` section 10 |
| Report statuses `complete`, `partial` and `non-headline` | DexBench `Eval_Protocol.md` section 10 (its report statuses). Ours are per result and per model as well as per file | `results.py`, `eval_protocol.md` section 12 |
| The task score as the unweighted mean of the cells | DexBench `Eval_Protocol.md` sections 10 and 13 (the macro-average; no cell weighs more than another) | `eval_protocol.md` section 10, where the cells on the same starts count as one |
| k/n with an interval, never a bare percentage; failed runs stay in the denominator | Kress-Gazit et al. 2024 (arXiv 2409.09491) for the count and the interval; DexBench `Leaderboard_Submission.md` (every prescribed rollout kept, failures and policy errors included) | `results.py` |

## Taken from other work

- **Failure classes in the results file.** Every failed row is counted under one class. Source: Kress-Gazit et al. 2024 (describe failure modes) and
  the YCB protocols (ask submitters for the reasons of failed attempts).
- **Sample size and pairing.** Rows are fixed before any model runs and never added after results are seen (STEP: extending a fixed-size test risks
  p-hacking), and models are compared row by row.
- **The interval of a score with a part without spread** joins the Wilson intervals of several rates as Zou, Huang and Zhang (2009) do.

## Sources

- DexBench: https://github.com/RLWRLD/DexBench
- BEHAVIOR Challenge 2025: https://behavior.stanford.edu/challenge/archive/2025/evaluation.html, https://behavior.stanford.edu/challenge/archive/2025/submission.html
- COLOSSEUM: https://arxiv.org/abs/2402.08191, https://robot-colosseum.github.io
- ManiSkill-ViTac 2025: https://arxiv.org/abs/2411.12503
- TacSL: https://arxiv.org/abs/2408.06506
- ManiPhysicsBench: https://arxiv.org/abs/2610.02802
- SoftVTBench: https://arxiv.org/abs/2607.04234 (early version), https://arxiv.org/abs/2608.18701
- Strain-bounded fruit grasping: https://arxiv.org/abs/2608.23983
- GRASPA: https://arxiv.org/abs/2002.05017, https://github.com/robotology/GRASPA-benchmark
- CALVIN: https://arxiv.org/abs/2112.03227
- RoboArena: https://arxiv.org/abs/2506.18123
- Kress-Gazit et al. 2024: https://arxiv.org/abs/2409.09491
- YCB protocols: https://arxiv.org/abs/1502.03143
- STEP: https://arxiv.org/abs/2503.10966
- Zou, Huang and Zhang 2009, A note on confidence interval estimation for a linear function of binomial proportions, Computational Statistics and Data Analysis 53(4), 1080-1085: https://ideas.repec.org/a/eee/csdana/v53y2009i4p1080-1085.html
