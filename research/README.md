# Research notebooks

These notebooks are research records, not product dependencies.

- `00-history.ipynb`: reconstructed history with documented failures and historical metrics; gaps stay explicit.
- `17-learned-mapping.ipynb`: exact Round 17 replay, input and output checks and held-out error plots.
- `18-texture-recheck.ipynb`: Round 18 replay, both hash checks, private blind audition, ratings template and post-listening diagnostics.

- [Feature swap study](../experiments/voice-replay/feature-swaps/study.ipynb): prior diagnostic and listening log.
- [Trajectory study](../experiments/voice-replay/feature-swaps/trajectory.ipynb): non-neural pilot, expanded kernel and balance experiments with disjoint held-out texts. See [replay notes](../experiments/voice-replay/feature-swaps/trajectory.md).

Use Linux/WSL and Python 3.12 in an isolated environment. Install the exact replay packages from [the protocol](../experiments/voice-replay/README.md), then install JupyterLab, pandas and matplotlib locally. Record their installed versions for research records. Run `jupyter lab` from the repository root. The history notebook needs only pandas and matplotlib. The replay notebooks require explicit opt-in and a local FFmpeg 7.1.6 with Rubber Band. Notebook execution does not launch Actions. The scripts are the source of truth for processing; no algorithms are duplicated.

Keep committed notebooks output-free. Never commit embedded audio, private paths, reference datasets, listening keys, personal recordings, or unreviewed plots/results. Store listening records outside Git until reviewed and authorized. Check reference rights before downloading or redistributing. Run 17 before 18, passing the disposable workspace path. Do not update expected hashes just to make a run pass.

For future rounds document hypothesis, controls, dataset permissions and splits, exact settings and software versions, objective metrics, blinded listening ratings, failures, limitations, and a predeclared next decision. Distinguish reported historical results from newly verified results. This initial notebook set has not been executed end to end.

