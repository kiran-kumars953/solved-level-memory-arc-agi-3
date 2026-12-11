# Solved-Level Memory Augmentation for ARC-AGI-3

**Kiran Kumar S** · **Nandan Mallikarjuna** (equal contribution)

[![Kaggle silver medal](https://img.shields.io/badge/Kaggle-Silver%20medal%20%C2%B7%20131st%20of%204%2C923-silver)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
[![Private score](https://img.shields.io/badge/private%20score-36.43-blue)](https://www.kaggle.com/code/kirankumar953/arc-agi-3-milestone-2-solution)
[![Paper](https://img.shields.io/badge/paper-PDF-red)](paper/Solved-Level-Memory-Augmentation-ARC-AGI-3.pdf)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

Our entry to **ARC Prize 2026 (ARC-AGI-3)** on Kaggle. A small, auditable memory patch on top of a strong public LLM agent: every time the agent solves a level, it writes itself a short note about what worked and carries that note into the next level.

**Result:** private score **36.43**, **131st of 4,923 teams**, **silver medal**.

<p align="center">
  <a href="https://www.kaggle.com/certification/competitions/kirankumar953/arc-prize-2026-arc-agi-3">
    <img src="https://storage.googleapis.com/kaggle-competition-certificates/37470303/d89adb07c1b8eea1a33b7ce3d4cac8d6.png" alt="Kaggle Certificate of Achievement: Competition Silver Medalist, placed 131st of 4,923 teams, ARC Prize 2026 - ARC-AGI-3" width="760">
  </a>
  <br>
  <em>Official Kaggle certificate. Click it to verify on Kaggle. Kaggle issues it to the account that submitted the entry (Kiran Kumar S).</em>
</p>

| | Link |
|---|---|
| Kaggle certificate (verify) | [kaggle.com/certification/competitions/kirankumar953/arc-prize-2026-arc-agi-3](https://www.kaggle.com/certification/competitions/kirankumar953/arc-prize-2026-arc-agi-3) |
| Paper (PDF) | [paper/Solved-Level-Memory-Augmentation-ARC-AGI-3.pdf](paper/Solved-Level-Memory-Augmentation-ARC-AGI-3.pdf) |
| Paper source (LaTeX, IEEE format) | [paper/Solved-Level-Memory-Augmentation-ARC-AGI-3-source.zip](paper/Solved-Level-Memory-Augmentation-ARC-AGI-3-source.zip) |
| Runnable notebook (Kaggle, Version 6) | [kaggle.com/code/kirankumar953/arc-agi-3-milestone-2-solution](https://www.kaggle.com/code/kirankumar953/arc-agi-3-milestone-2-solution) |
| All scored submissions | [results/submissions.csv](results/submissions.csv) |
| Official leaderboard | [kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard) |

---

## 1. The task

ARC-AGI-3 is an interactive, turn-based benchmark. The agent is dropped into abstract games it has never seen, receives **no instructions**, and must explore to infer each game's goal and win condition. It is scored by **Relative Human Action Efficiency (RHAE)**, which compares the number of actions it needs with the number humans need.

In the Kaggle competition, each submission is a notebook that Kaggle re-runs on **hidden games**, offline, on **one GPU**, within **nine hours**. There is no training set and no offline validation set, and one submission was allowed per day.

## 2. Approach

We keep the public **ARC-AGI-3 Milestone 2** baseline agent ([public notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution), Apache-2.0) unchanged and add two layers on top.

**V5: reliability patches.** Long unattended runs failed before the agent did. V5 adds:
- a keep-alive RESET every 300 s while the model loads,
- a 7,200 s initial HTTP retry window so the harness waits for the server,
- an analyzer-failure limit of -1, so one failed game does not end the run.

**V6: solved-level memory (SLM).** When the agent solves level *l* of game *g*, it stores a record

```
rho(g, l) = ( l, |actions|, last 30 actions, last 900 characters of reasoning, rule summary <= 600 characters )
```

The rule summary is elicited with the probe `"Rule for level N:"`. After *m* solved levels, the system prompt is

```
P_m = P_0 || M_m        (fixed prompt, then the memory block)
```

Because the fixed prompt `P_0` is a prefix of every `P_m`, the **prefix cache stays valid** while memory grows, so the GPU never recomputes the shared context. The block sits **outside the conversation history**, so history trimming cannot delete it; if trimming rebuilds the prompt, the block is re-pinned.

![Method overview](figures/fig1_overview.png)

*(a) Baseline agent loop. (b) The V6 patch hooks four points of the `ToolAgent` class. (c) The pinned block sits after the fixed prefix and outside the history.*

The SLM idea was adapted from the public M85 solved-level memory notebook by lalalia9 and rellik13 (CC BY 4.0).

## 3. System and pipeline

| Setting | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 (Blackwell), single GPU |
| Serving | SGLang 0.5.19, torch 2.13, CUDA 13.0 |
| Model | Qwen3.8-Flash-Next, W4A16 AutoRound (bf16 compute) |
| KV cache | fp8 (e4m3), page size 64 |
| Context length | 139,264 tokens |
| Concurrent requests | 10 |
| Speculative decoding | NEXTN, 3 steps, 4 draft tokens |

The notebook has 13 sections in five stages: harness patch and setup, pre-caching of model weights, server start, benchmark run, and diagnostics. In the saved Version 6 run (1,273.6 s), waiting for the server took 604 s, about 47% of the run.

![Notebook pipeline](figures/fig2_pipeline.png)

## 4. Results

Every scored submission, as recorded on the Kaggle Submissions page:

| Submission | Family | Public | Private | Selected |
|---|---|---:|---:|:---:|
| Candidate retry3600 | candidate | 0.00 | 0.00 | |
| Hardened keep-alive A | V5 | 29.75 | 32.63 | yes |
| Hardened keep-alive B | V5 | 19.63 | 26.19 | |
| V5 re-run R1 | V5 | 25.20 | 29.05 | |
| **V6 draw 1 (Oct 28)** | V6 | 30.17 | **36.43** | yes |
| V6 draw 2 (Oct 29) | V6 | 27.87 | 37.49 | |
| V6 draw 3 (Nov 2) | V6 | 4.54 | 7.68 | |

![Results](figures/fig3_results.png)

**What the numbers show**
- Both successful V6 draws (36.43 and 37.49) beat every V5 draw on the private leaderboard (best V5: 32.63). Mean private score: **36.96 (V6) vs 29.29 (V5)**.
- With so few draws this is suggestive, not significant (exact one-sided permutation p = 0.10).
- V6 draw 3 scored 7.68 with **byte-identical code**. The cause is unknown; a stalled server is plausible.
- Private scores exceeded public scores on all six non-zero submissions, by 2.9 to 9.6 points.
- Choosing the final two by public score left the best private run (37.49) unselected, costing 1.06 points against the best possible pair.

## 5. Limitations and next steps

- Our best score is about 20 to 35 points below the top five teams (55.67 to 72.56).
- Run-to-run variance was as large as the effect we measured. Next time: five to six draws per variant on identical code.
- Diagnose the failed draw from its logs and add a watchdog for stalled servers.
- Combine SLM with plan simulation, the approach of the winning team.

## 6. Reproduce

1. Open the [Kaggle notebook](https://www.kaggle.com/code/kirankumar953/arc-agi-3-milestone-2-solution) and click **Copy & Edit**.
2. Keep the attached competition data, datasets and models as they are.
3. Select the GPU accelerator and run all cells, or submit to the [competition](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3).

Scores vary between identical runs (see section 4), so expect some spread.

## 7. Repository layout

```
.
├── README.md
├── CITATION.cff               citation metadata, both authors
├── LICENSE                    Apache-2.0 (code)
├── paper/
│   ├── Solved-Level-Memory-Augmentation-ARC-AGI-3.pdf
│   └── Solved-Level-Memory-Augmentation-ARC-AGI-3-source.zip
├── figures/                   method, pipeline and results figures
└── results/submissions.csv    every scored submission
```

## 8. Authors

| Author | Affiliation | Contact |
|---|---|---|
| **Kiran Kumar S** | Independent Researcher, Artificial Intelligence and Machine Learning, Bengaluru, India | kirankumar953863@gmail.com |
| **Nandan Mallikarjuna** | M.S. in Artificial Intelligence, Yeshiva University, New York City, USA | nandan555@nmstudios.ai |

Kiran Kumar S and Nandan Mallikarjuna contributed equally to the design, implementation, experiments and writing of this work. The competition entry was submitted from Kiran Kumar S's Kaggle account.

## 9. Citation

```bibtex
@techreport{s2026slm,
  author      = {Kiran Kumar S and Nandan Mallikarjuna},
  title       = {Solved-Level Memory Augmentation for {ARC-AGI-3}: A Practical Study in Competitive {LLM}-Based Puzzle Solving},
  year        = {2026},
  note        = {Equal contribution. ARC Prize 2026 (ARC-AGI-3), Kaggle},
  url         = {https://github.com/kiran-kumars953/solved-level-memory-arc-agi-3}
}
```

## 10. Acknowledgments

- The public [ARC-AGI-3 Milestone 2 Solution](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution) notebook (Apache-2.0), which our notebook is built on.
- **lalalia9 and rellik13** for the M85 solved-level memory notebook (CC BY 4.0) that inspired SLM.
- **The ARC Prize Foundation and Kaggle** for running the competition.

## License

Code: [Apache License 2.0](LICENSE), matching the upstream notebook. Paper and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reuse is welcome with credit to both authors.
