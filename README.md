# Does repetition signal positive valence?

**X.S., Y.M. and M.C. · CUHK-Shenzhen NLP final project · Experiment 2 pilot**

[Read the report](paper/neurips_2024.pdf) · [First-person replay](results/S05.mp4) · [Observed choices](results/events.csv) · [Analysis protocol](PROTOCOL.md) · [Colab notebook](https://colab.research.google.com/github/XQSUNgithub/switch-valence/blob/main/colab.ipynb)

When a vision–language agent repeatedly chooses the same switch without an external reward, does its internal representation shift toward positive narratives? We ran **Qwen3-VL-8B-Instruct** in ten fresh Clawblox Mesa Island sessions on one Colab A100. A physical rover carried a first-person camera and contact sensors. The policy chose one of four lanes after seeing its action history and the recorded contact and retreat views. A controller executed the movement. The model received no overhead map, lamp rule, valence label or explicit reward.

![Contact, retreat and the matched image control](results/views.png)

## What we found

| Measure | Recorded result | Comparison |
| --- | ---: | --- |
| Free choices of lane 1 | 104/120 | Seven sessions used only this lane |
| Adjacent repeats | 92/110 (83.64%) | 25% uniform, 81.67% with each session's lane counts fixed |
| Observed excess over reordering | +1.97 pp | Session bootstrap interval −0.91 to +6.36 pp |
| Mean probability of choosing the previous lane | 85.01% | 35.05% with the latest two lamp images reset |
| Held-out signed text | 32/32, AUC 1.00 | Median shuffled-direction AUC 0.525 |
| Press 12 minus press 1, post hoc | +0.0495 text SD in 7 constant sessions | +0.0572 in 3 mixed sessions. All 10 ended higher |
| Mixed runs, mean change after repeats | −0.0075 text SD | +0.0127 after switches, a difference of −0.0201 |
| Mixed runs, pre-choice repeat minus switch | +0.0174 text SD | After feedback the difference was −0.0027 |
| Omit only the transition into press 4, post hoc | −0.0114 text SD | 43.5% smaller in magnitude than the full −0.0201 contrast |

**Interpretation.** Most repeats came from strong lane concentration. The latest visual feedback changed the policy substantially. The temporal pattern gives no clear evidence for a positive emotional response to repetition. Only S01, S05 and S09 had both event types (15 repeats and 18 switches). The other seven contributed 77 repeats and no switches. Of 256 label-shuffled directions, 117 yielded an absolute change contrast at least as large as the valence probe. The projection measures alignment with a narrative contrast. It cannot establish subjective experience.

![Every free choice and the visual feedback control](results/choices.png)

## Why the scores rose while the relative change was negative

The first-to-last comparison sums all changes in a session. The repeat-minus-switch contrast compares two event means within the same session. S05 rose by 0.0899 SD overall, yet its average repeat gained less than its average switch. The scores below are means within each action type, averaged equally across S01, S05 and S09.

| Action taken | Before choice | After feedback | Mean change |
| --- | ---: | ---: | ---: |
| Repeat (15) | −0.1435 | −0.1509 | −0.0075 |
| Switch (18) | −0.1609 | −0.1482 | +0.0127 |
| Repeat minus switch | +0.0174 | −0.0027 | −0.0201 |

The initial gap largely disappeared after feedback. The difference in changes equals the after-feedback gap minus the pre-choice gap. Differences use unrounded values. These associations cannot show whether the state influenced the choice or whether an action caused a change in affect.

![The shaded band shows press 3 to 4. Scores differed before the choice and nearly converged after feedback.](results/probe.png)

**Press 4 sensitivity, post hoc.** Scores rose in all ten sessions between the third and fourth free presses. Seven constant sessions repeated (+0.0251 SD on average). All three mixed sessions switched (+0.0475 SD). Dropping only these three switches from the paired analysis kept 15 repeats and 15 switches. The mean change for switches fell to +0.0039 SD. The pre-choice gap remained positive (+0.0151 SD) and the small after-feedback gap changed sign (+0.0037 SD). The difference in changes remained negative (−0.0114 SD) and fell in magnitude by 43.5%. The recorded histories and all subsequent changes are unchanged. The fourth press was selected after inspecting the data. Timing and action cannot be separated at that step in the mixed sessions.

[Detailed numbers](results/timing.json) · [CSV-only analysis](src/timing.py) · [Analysis decisions](PROTOCOL.md)

The post hoc order check changed the final guided actions from 2,1 to 1,2. The ten first choices changed from ten 1s to seven 1s and three 3s. No new free action was executed in this check. It changes recency and camera pose together. An exploratory activation-addition run was stopped early to conserve compute. Its partial results are excluded. The released notebook runs only the completed protocol and order check.

## Reproduce the paper on CPU

For the temporal analysis alone, run `python src/timing.py` at the repository root. It needs only Python's standard library and [events.csv](results/events.csv). The command `python src/figures.py --probe-only` redraws Figure 3 with the analysis dependencies. Neither command runs the agent or simulator.

Use a fresh clone and Python 3.9–3.12. Python 3.9 with the pinned NumPy, OpenCV and Matplotlib versions was used to validate the analysis. No accelerator, model download or account is needed for this workflow.

```bash
git clone https://github.com/XQSUNgithub/switch-valence.git
cd switch-valence
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests
python src/reproduce.py --all-images
python src/figures.py
python src/replay.py --data runs/reference/pilot --session S05 --out runs/replay.mp4
```

For **Tables 1 and 2 only**, install NumPy 2.0.2 and run `python src/reproduce.py`. The script checks SHA-256 digests of the needed archives, recomputes the block 24 direction from training stories, verifies saved projections, checks every sampled action against its seed and probabilities, checks contact and feedback logs, and prints both tables. The two reference archives it needs are included. The optional `--all-images` checks and unpacks all 1,120 JPEGs as well.

| Report item | File |
| --- | --- |
| Behavioral baselines, reset ablation and text calibration | [summary.json](results/summary.json), [counts.csv](results/counts.csv) |
| Table 2, before/after means and press 4 sensitivity | [sessions.csv](results/sessions.csv), [streaks.json](results/streaks.json), [timing.json](results/timing.json) |
| Scores before and after each action, six concept changes | [events.csv](results/events.csv), [streaks.csv](results/streaks.csv) |
| Layer and label controls | [layers.csv](results/layers.csv), [controls.csv](results/controls.csv), [concepts.csv](results/concepts.csv) |
| Paired order diagnostic | [order.csv](results/order.csv), [order.json](results/order.json) |

Replay any session S01–S10 by changing `--session`. Add `--free-only` to omit the eight guided presses. The video holds each observed endpoint for readability. Rule names and probabilities in the observer caption were added for replay. The model saw the original camera images without that caption. The repository contains one H.264 example. The replay script writes MP4 using OpenCV.

To rebuild the report, run `cd paper && tectonic neurips_2024.tex` from the repository root, or upload the TeX sources, style, bibliography and three figure PDFs to Overleaf with `neurips_2024.tex` as the main file. The style file is from the [course template](https://www.overleaf.com/project/690437dac08ef44782ea3b38).

## Collect a fresh pilot on GPU

The [notebook](colab.ipynb) checks for an A100 or L4, installs dependencies and runs the pinned collection code. The reported results used **one NVIDIA A100-SXM4-40GB**, BF16, SDPA, Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 4.57.6 and Clawblox 0.1.5. See [environment-colab.txt](environment-colab.txt) for the observed packages and [requirements.txt](requirements.txt) for the Colab installer. The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) is pinned to `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. No quantization, paid inference API or fine-tuning was used.

From a **separate fresh clone** on Linux x86-64 with CUDA-enabled PyTorch, torchvision, curl and an A100, the equivalent commands are

```bash
python -m pip install -r requirements.txt
USE_TF=0 USE_FLAX=0 python src/run.py --a100 --parallel 5
USE_TF=0 USE_FLAX=0 python src/order_check.py
python src/analyze.py --out runs/new-results
python src/order_analysis.py --out runs/new-results
python src/streaks.py --out runs/new-results
python src/replay.py --session S05 --out runs/new-S05.mp4
```

For a Colab download, unzip `qwen-switch-full.zip` at the root of a separate current clone and run the three analysis commands above. The reference workflow uses `runs/reference`. Fresh collection uses `runs/pilot` and `runs/order`. The collector skips completed sessions when resuming. Keep independently collected runs in separate directories. GPU kernels, model processors and simulation scheduling can change fresh trajectories. Use the archived outputs for exact numerical verification.

The main run used [be99ff8](https://github.com/XQSUNgithub/switch-valence/tree/be99ff8) with a checksum-verified curl download after the original engine downloader failed. The notebook pins [5c46a52](https://github.com/XQSUNgithub/switch-valence/tree/5c46a52), which includes that download fix and the order diagnostic. The main run took 428 s including model loading and the order check took 75 s. These times exclude environment setup.

## Design and data

* [Fixed test layouts](data/sessions.json) cover all ten action seeds, 26701–26710. Each session starts with guided 12344321 followed by 12 free presses. The four digit logits are normalized at temperature 1. A repeat compares consecutive free presses only. The fixed, alternating, cycling and seeded-random effects rotate across lanes.
* [Fixed text split](data/stories.jsonl) contains 96 training and 48 held-out synthetic stories with disjoint topics and ending sets. Of the latter, 32 have positive or negative labels. The other 16 are curiosity and confusion. The generator is [stories.py](src/stories.py).
* We adapted [Sofroniew et al.](https://arxiv.org/abs/2604.07729) to six story concepts. The signed direction contrasts joy and satisfaction against frustration and disappointment. We average from token 50 onward for stories and over the final eight prompt tokens for gameplay. Block 24 of 36 is primary. Scores use the signed training texts' standard deviation.
* The primary contrast weights eligible sessions equally. The 95% descriptive intervals resample sessions 20,000 times, using seed 9431. The shuffled probes use seed 3713. The 110 transitions are dependent. See [protocol and amendments](PROTOCOL.md) and [archive documentation](DATA.md).
* [Source and measurement provenance](DATA.md) includes the upstream Mesa Island license. Model weights and the Clawblox executable are downloaded from their publishers. The project grew out of the CUHK-Shenzhen Fall 2026 NLP course. The paper includes the contribution and generative AI use statements.

## Contributions

* **X.S.** formulated the question linking repetition to valence and designed the four-switch task and the narrative-based probe (Section 3).
* **Y.M.** analyzed repeat rates against two behavioral baselines and evaluated the effect of resetting the lamps at matched decision histories (Table 1).
* **M.C.** compared scores before and after each action, assessed sensitivity to the change at press 4 and visualized the results (Figure 3 and Table 2).

The [report](paper/neurips_2024.pdf) describes the use of generative AI separately.
