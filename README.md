# RecVis 2026

## Install LIBERO-Pro

Run these commands from the project root on Linux with Git and uv installed.
The project uses editable copies of both RLinf repositories. If the directories
are missing, fetch the tested revisions first.

```bash
if [ ! -d third_party/LIBERO-PRO ]; then
    git clone https://github.com/RLinf/LIBERO-PRO third_party/LIBERO-PRO
    git -C third_party/LIBERO-PRO checkout 0bcf73621c789ffd6ed8858467a89df9ca94fd6b
fi
if [ ! -d third_party/RPent ]; then
    git clone https://github.com/RLinf/RPent third_party/RPent
    git -C third_party/RPent checkout 0c60ab6d068e797420188115e8d7774d4d0b92ac
fi
bash install_libero_pro.sh
```

The installer runs `uv sync --locked` and downloads the public
[LIBERO-Pro dataset](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)
with this command, which is already included in the script.

```bash
.venv/bin/hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
    --revision c86fc3b8293185a6f373677018ff3e37f8391602 \
    --local-dir .data/LIBERO-Pro
```

The installer verifies the published checksums. The evaluator reads
`bddl_files/` and `init_files/` directly from `.data/LIBERO-Pro/`. No manual
moves or commits in the LIBERO-PRO checkout are needed. Git ignores the
local dataset and the three standalone dependency checkouts in `third_party/`.

## Evaluate PI05 on LIBERO-Pro

Accept the [PaliGemma tokenizer terms](https://huggingface.co/google/paligemma-3b-pt-224)
and run `uv run hf auth login` once with an account that has access.
A CUDA GPU is recommended. Rendering defaults to EGL.

```bash
uv run python rec_vis_steering_frozen_vlas/evaluate_libero_pro.py
```

Run the script directly. Edit the constants in
`evaluate_libero_pro.py` to choose which combinations to evaluate.

```python
BASE_SUITES = ("spatial", "object", "goal", "long")
PERTURBATIONS = ("task", "swap")  # or ("object", "swap", "lan", "task", "env")
EPISODES_PER_TASK = 10  # 1–50
NUM_ENVS = 2  # simultaneous simulator processes
```

Each selected base suite runs with each selected perturbation. For example,
`BASE_SUITES = ("long",)` and `PERTURBATIONS = ("swap",)` run
`libero_10_swap`. The step limits for spatial, object, goal and long are
220, 280, 300 and 520 respectively, after ten settling steps.

The default evaluates 800 episodes across task and position variations. Selecting all five perturbations
with 50 episodes per task runs 10,000 episodes. The evaluator reports one
result per task, a success rate per suite and the overall rate.

Edit `rec_vis_steering_frozen_vlas/pi05_settings.py` to change the shared
PI05 settings for the standalone evaluator, initialization and RPent.

```python
REPLAN_STEPS = 10         # Execute 10 of the 50 predicted actions, then observe again
NUM_INFERENCE_STEPS = 10  # Denoising iterations per prediction
```

Every launch creates a new folder under
`.data/evaluation_results/replan-10_denoise-10/<timestamp>/`. The two
numbers follow the settings and are recorded in `config.json`.
The evaluator prints the path at startup. After each finished episode, it
saves the initial-state index, seed, success and action count in `episodes.csv`
and refreshes `tasks.csv` and `suites.csv`. Rates are fractions of completed
episodes. Compare `episodes` with `expected_episodes` to identify partial results.
The folder also contains `config.json` and `evaluation.log` with the evaluator's
progress, timing and final score. Restarting starts a fresh evaluation and
preserves the earlier files.

Each simulator runs a separate episode. One shared PI05 model predicts a
chunk of 50 actions per active episode and executes up to `REPLAN_STEPS`. The simulator checks success
after every action and renders both cameras for the next prediction only.
Set `NUM_ENVS = 1` to reduce memory use. Keep the same batch size for paired
experiments because batching can change the order of sampled policy noise.
The first prediction for a new batch size can trigger PyTorch autotuning.

The task line shows elapsed wall time and combined policy steps per second.
Reset time includes setup and settling. PI05 time includes postprocessing and
transferring actions to the CPU. Simulation time includes worker communication.
Camera time sums the sensor calls across workers in milliseconds and overlaps
reset and simulation. The first task includes worker startup and any compilation.

For `env`, the evaluator uses the checkout's original tasks and environment
mapping. The [authors' replacement code](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/master/perturbation.py#L397-L411)
sets the destination to `living_room_table`. Five Long tasks already use it.
This setting does not add lighting or camera noise.

The first run generates 50 states for each selected environment task and
caches them under `.data/LIBERO-Pro/generated/` by task content and seed.
The [authors' generator](https://github.com/Zxy-MLlab/LIBERO-PRO/blob/master/notebooks/generate_init_states.py)
creates a fresh rendered simulator per state. For faster setup, this project
resets a headless simulator between samples. These are locally sampled states.
Reuse the cache for paired baseline and steering evaluations.

For the other four perturbations, the evaluator checks selected task files
and initial states against `rec_vis_steering_frozen_vlas/libero_pro.sha256`.
It downloads missing files and replaces mismatched copies from the pinned
Hugging Face revision. Keep custom task edits outside `.data/LIBERO-Pro/`.

## RPent Harness VLA

See the [harness setup and launch commands](rec_vis_steering_frozen_vlas/harness_vla/README.md) for Codex, OpenCode Go, PI05 and the two segmentation options.
