# ReachNet: Efficient and Scalable Influence Maximization through Structure-Preserving Message Passing

<p align="center"><img src="assets/architecture.png" width="100%" alt="Architecture of ReachNet: edge gates, message passing in probability space, one backward pass, seed selection"></p>

Code, raw results and the scripts that produce every table and figure of the paper
"ReachNet: Efficient and Scalable Influence Maximization through Structure-Preserving Message Passing" (submitted to ACM TIST).

ReachNet is a message-passing network whose hidden states are activation probabilities. Edges carry non-negative
gates, nodes combine their in-neighbors with a noisy-OR or a clipped-linear rule, and every such network is a
monotone DR-submodular function of the seed vector for all parameter values. Seeds are selected with the
gradient of the network (one backward pass bounds all marginal gains) by a push-refresh procedure; with hidden
diffusion parameters, a gate network with 369 parameters is fitted to observed cascades.

## Installation

```
git clone https://github.com/Farshidveis64/ReachNet.git
cd ReachNet
pip install -e .                  # the model: numpy, scipy, numba (Python 3.10 or later)
pip install -e ".[learn]"         # adds PyTorch, for gates learned from cascades
pip install -r requirements.txt   # everything the experiments of the paper need
```

The baselines need their own environments; see the README of each project (`third_party/src/<name>` after fetching).

## Quick start

```python
from rn import api

g = api.graph(edges)                    # edges: (m, 2) array of node ids; weighted cascade by default
seeds = api.select_seeds(g, k=50)       # push-refresh selection, one forward and one backward pass per refresh
mean, se = api.spread(g, seeds)         # expected spread (Monte Carlo) and its standard error
```

`probs` sets the edge probabilities (`'wc'`, a constant or one value per edge) and `model='lt'` switches to the
linear threshold model. When the probabilities are hidden, learn the gates from observed cascades:

```python
gates = api.learn_gates(g, X, Y)                  # X, Y: seed indicators and final activations, (cascades, n)
seeds = api.select_seeds(g, k=50, gates=gates)
```

`python examples/quickstart.py` runs both on NetScience:

```
NetScience: 1,589 nodes, 5,484 directed edges, budget k = 79
ReachNet       spread 25.22% of the nodes (+-0.04)  selection 0.01 s
top-k degree   spread 17.16% of the nodes (+-0.03)
learned gates  spread 25.14% of the nodes (+-0.04)  training 8 s, correlation with the true probabilities 0.998
```

and `python examples/select_seeds.py edges.txt --k 50 [--undirected] [--model lt] [--probs wc|0.1|file]` selects
seeds on your own edge list. `rn/api.py` wraps the code used in the paper with its deployed configuration
(edge-level closure, D = 3, R = 20, two-hop pushes with tolerance 0.02).

## Layout

| Path | Content |
|---|---|
| `reachnet/rn/` | the model: instances (`graph.py`, `fastbuild.py`), message passing and push-refresh selection (`core.py`), threshold variant (`ft.py`), gate network and likelihood training (`learn.py`), simulators and the evaluators of both benchmarks (`sim.py`, `protocols.py`, `him.py`), RR-set sampling (`ris.py`), a small interface for new graphs (`api.py`) |
| `examples/` | `quickstart.py` (NetScience, known and learned probabilities) and `select_seeds.py` (seed selection on an edge list) |
| `reachnet/exp_*.py` | experiments (see the table below) |
| `reachnet/eval_rerun.py`, `agg_rerun.py` | evaluation and aggregation of the re-run baselines (mean, standard deviation, Welch's t-test) |
| `reachnet/gen_tables.py`, `gen_v25.py`, `make_figs.py`, `make_fig_real.py`, `figstyle.py` | tables (LaTeX), text macros and figures of the paper (`figstyle.py`: the shared figure style) |
| `reachnet/results/` | all raw results (JSON) and the seed sets of the small graphs; the seed sets of YouTube, Pokec, LiveJournal and Twitter (304 files, 532 MB; 221 MB zipped) are in `large_seeds.zip`, attached to the release |
| `reachnet/data/` | the small graphs; larger files are downloaded by `data/fetch_data.py` |
| `workstation/` | job runner and drivers used on the workstation (baseline re-runs, LiveJournal and Twitter, timing) |
| `third_party/` | `fetch_baselines.py` clones the baselines at the commits we used and applies `patches/` |

## Reproducing the results

```
python third_party/fetch_baselines.py          # baselines at pinned commits (+ C++ builds)
python data/fetch_data.py [--large]            # graphs and cascades from their original sources
```

| Paper | Command (from `reachnet/`) |
|---|---|
| Table 1, graph statistics | `python exp_graphstats.py` (set `RN_DRIVERS` to `workstation/drivers` if run elsewhere); LiveJournal and Twitter: workstation `drivers/graph_stats.py livejournal 300`, `drivers/graph_stats.py twitter 120` |
| RQ1, small graphs, ReachNet | `python exp_main.py`, `python exp_p1.py` |
| RQ1/RQ2, HIM benchmark | `python exp_him_all.py`, `python exp_him_seeds.py` (five runs of ReachNet-L) |
| Re-run baselines (small graphs) | workstation jobs (below), then `python eval_rerun.py results/pc/seeds` and `python agg_rerun.py` |
| HIM on the IMGNN benchmark | `workstation/drivers/him_imgnn_job.py --data <graph> --model IC\|LT --ratio 0.01\|0.05\|0.10 --seed 0\|1\|2 --out results/rerun_seeds_local` (released HIM with the benchmark's processes plugged in; see its first lines), then `python eval_rerun.py results/rerun_seeds_local` |
| Degree ranking (small graphs) | seed files `results/rerun_seeds_local/Degree` (top-K degree of the symmetrised graph), evaluated by `eval_rerun.py` |
| RQ1 large graphs, RQ3 | workstation: `drivers/rn_large.py <graph> --select`, `--eval`, `drivers/rn_time.py` |
| RQ2, real cascades | `python exp_real.py` (CPU) or workstation `drivers/real_job.py` (GPU); figure: `python make_fig_real.py` |
| RQ2, seed selection on real cascades | workstation `drivers/real_im_job.py <dataset> <split> [ntrains] [steps] [runs] [tag]` (gates learned from 30 or 100 cascades, seeds simulated under per-edge gates fitted on all cascades except the validation split) |
| RQ2, WIC with the true probabilities and with depth 5 | `python exp_wic_oracle.py cora_ml,power_grid,facebook,github`, `python exp_wic_depth.py cora_ml,power_grid,facebook,github` |
| RQ1/RQ3, sampling algorithms on the evaluated process (matched) | small graphs: `python exp_matched_small.py` (set `IMM_EXE`, `OPIM_EXE`, `SUBSIM_EXE`); large graphs: workstation `drivers/subsim_p1_job.py <graph>` (one-hour limit, memory guard) |
| RQ4, transfer | `python exp_learn.py`, `python exp_seeds.py` |
| RQ5, RR-set references; Fig. 8 | `python exp_figdata.py`, then `python exp_gamma_steps.py` (per-step values of the ratio in Fig. 8(c)) |
| RQ6, ablation and sensitivity | `python exp_ablation.py`, `python exp_sens.py netscience,cora_ml,CA-GrQc,power_grid 1000 results/sens.json` |
| Appendix, evaluator validation | `python exp_validate.py`, `python exp_validate_him.py` |
| Figure 1, motivating example | `python toy_fig1.py` (values of the toy graph, `results/toy_fig1.json`) |
| Tables, macros, figures | `python gen_tables.py`, `python gen_v25.py`, `python make_figs.py`, `python make_fig_real.py` (set `PAPER_DIR`) |
| Number audit | `python audit_numbers.py` |
| Review drafts only | `python estimates_review.py` writes provisional values for runs still in progress (read by `gen_v25.py` and `make_figs.py` through `REACHNET_ESTIMATES`; the final tables and figures are built without it) |

ReachNet is deterministic; all simulations use fixed seeds. Run r of a randomized baseline is evaluated with
simulation stream 1 + r, and deterministic selections with streams 1 to 5.

## Workstation runner

The re-runs, the four large graphs and all timing were run with `workstation/runner.py`, a dependency-free job
queue (job files in `queue/`, one log per job, peak memory per job, resumable). Set up a root folder with
`code/drivers` (this repository's `workstation/drivers`), `code/reachnet` (`reachnet/`), `code/baselines`
(the patched projects from `third_party/src`), `code/bin` (the C++ builds) and `data/`, then start
`python runner.py` (or `RUN_REACHNET.bat`) in it. Each driver documents its command line in its first lines.
`drivers/gpu_wait.py` waits until CUDA works on both GPUs (queued after a driver fault), and `drivers/gpu_diag.py`
prints a read-only report of the GPUs and their processes.

## Changes to the baseline code

| Project (commit) | Change |
|---|---|
| IMGNN, pikalooo/imgnn (290c191) | indentation of one docstring in `utils.py`, which otherwise does not import |
| HIM, PlaymakerQ/HIM (24e9777) | progress bars disabled; on the IMGNN benchmark, `him_imgnn_job.py` supplies the benchmark's IC and LT processes, since the released code simulates only WIC and WLT |
| DeepSN, Aselahp/DeepSN (main) | graph size read from the data instead of the constant 198 of the Jazz graph |
| OPIM-C, tangj90/OPIM (344cc3d) | none; IMM (Tang et al., SIGMOD 2015, Algorithms 1-3) implemented on the same code base |
| SUBSIM, qtguo/subsim (acb095f) | two unused includes guarded so that it compiles on Windows |
| ToupleGDD, Dtrycode/ToupleGDD (8ee2620) | none (released checkpoint `tripling.ckpt`; the driver sets data-loader workers to 0) |
| DeepIM, triplej0079/DeepIM (1af57b3) | none; its `.SG` data files train DeepSN, and `workstation/gen_sg.py` generates the one for CA-GrQc; `workstation/drivers/deepsn_pairs_large.py` generates them for the large graphs with the benchmark's processes |

## Data sources

NetScience and Cora_ML of the IMGNN benchmark: DeepIM repository; CA-GrQc, Cora_ML and YouTube: IMGNN repository;
Pokec and Twitter-2010: SNAP; LiveJournal group memberships: KONECT; Cora_ML, Power Grid, Facebook and GitHub of
the HIM benchmark with its diffusion parameters: HIM repository; cascades (Christianity, Android, Douban, Twitter):
MS-HGAT repository. Please cite the original sources when using them.

## License

MIT (see `LICENSE`) for the code in this repository. Third-party code is not redistributed; it keeps its own
license.
