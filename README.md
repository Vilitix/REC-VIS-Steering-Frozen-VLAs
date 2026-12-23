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

Edit `rec_vis_steering_frozen_vlas/pi05_settings.py` to change the PI05
settings for the standalone evaluator and initialization. RPent uses its own
[settings](rec_vis_steering_frozen_vlas/harness_vla/settings.py) (5 actions and 5 denoising steps).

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

### Overnight π0.5 + VLS on Vertex AI (400 episodes)

From the repository root, with the VLS environment and models already cached, run

```bash
bash run_vls_vertex.sh
```

Requires Linux, tmux, a CUDA GPU and Google Cloud CLI on PATH or in
`.data/google-cloud-sdk`. On first launch, follow the browser link and paste the
authorization code back into the terminal. Use an account with Vertex AI access
to `zinc-conduit-463111-v3`. The launcher uses renewable Application Default
Credentials stored by gcloud outside the repository. It ignores the short-lived
`GOOGLE_CLOUD_KEY`. Vertex requests incur charges. Use
`bash run_vls_vertex.sh --check` to validate tasks and configuration offline.

Mode B only. Object and Goal each run the pre-generated task and swap variants
with task IDs 0–9 and initial states 0–9. Instructions come from the BDDL files.
The local π0.5 v044 policy replans every 10 actions with 10 denoising steps,
four samples and guide scale 80. DeepSeek V4.1 Flash on global Vertex AI handles
both reward generation and stage recognition. The visual encoder is DINOv2 ViT-S/14.

The detached tmux session `vls400` survives closing the terminal. Keep the
computer awake. Follow progress with `tail -f .data/vls_runs/vertex400/run.log`.
To stop, run `tmux attach -t vls400` and press Ctrl+C. Repeat the launch command
to resume. Each finished trial, including a failed manipulation, gets its own
atomic JSON checkpoint. The runner rebuilds `episodes.csv` and `summary.json`
from these files. Interrupted trials restart from their initial state.
Videos and intermediate prompts are temporary. Keep the output directory
intact for resume or move it aside for a fresh experiment.


#### Recovering from invalid VLS guidance

The first overnight run stopped at `libero_object_task`, task 0, seed 5.
DeepSeek generated a stage 2 reward that returned a Python float. VLS needs a
PyTorch tensor for trajectory gradients, so validation failed with
`Function 0 returned <class 'float'>, expected torch.Tensor`. The old runner
stopped after three failed attempts. The five earlier checkpoints were intact.

The loader now converts a direct numeric constant such as `return 0.0` to a
tensor on the trajectory device with zero gradient. A computed Python float
such as `reward.item()` still fails validation because its gradient was lost.
The Vertex runner sends the validation error back to the model for up to two
additional generations per pass. These requests can incur additional charges.

After three invalid generations, the runner defers that seed and continues
with the remaining episodes. It makes one more pass over missing checkpoints
at the end. Unresolved seeds appear in the final log and remain outside the
success rate. Check that `overall.completed` in `summary.json` is 400 before
reporting a full score. Repeated worker crashes, including authentication
failures, still stop the run after three attempts without progress.

Run `bash run_vls_vertex.sh` again to resume. If the remote host lacks Kitty
terminal support, use `TERM=xterm-256color bash run_vls_vertex.sh`.

#### Corrected FKD run with DINOv3 and 10 particles

After preparing the DINOv3 export below, launch or resume from the repository root.

```bash
TERM=xterm-256color bash run_vls_vertex.sh --fkd
```

The session is `vls400-fkd`. Results and checkpoints live in
`.data/vls_runs/vertex400-dinov3-fkd/`. Follow progress with
`tail -f .data/vls_runs/vertex400-dinov3-fkd/run.log`. Use
`bash run_vls_vertex.sh --fkd --check` for offline asset and configuration checks.

The original π0.5 integration converted continuous flow times to integers and
passed iteration indices to FKD. The indices never matched during guided
sampling, so FKD skipped both intermediate resampling and final ranking.
The earlier Vertex commands preserve this behavior by disabling FKD explicitly.

The corrected integration counts completed denoising updates from 1 to 10.
For each guided chunk it scores all 10 particles after updates 5 and 10.
At update 5 it resamples only when effective sample size (ESS) falls below
5. At update 10 it resamples and sorts survivors by their maximum reward
history before executing particle zero. This schedule implements our selected
frequency of five. The robot still replans every 10 environment actions.
Search the log for `FKD step=` to inspect ESS, resampling, and terminal selection.

Run the offline sampler regression tests from the project root with

```bash
rec_vis_steering_frozen_vlas/vls/.venv/bin/python rec_vis_steering_frozen_vlas/test_vertex_fkd.py
```

#### Separate DINOv3 and 10-particle experiment

The [paper](https://arxiv.org/pdf/2602.03973) describes DINOv2 on page 4.
The released VLS configuration selects DINOv3 ViT-B/16. Figure 4 reports
10 particles for the full VLS ablation. The LIBERO table does not specify
a particle count. This variant changes both factors together.

On a new machine with Hugging Face access to
`facebook/dinov3-vitb16-pretrain-lvd1689m`, prepare the model once from
the repository root. The isolated export keeps π0.5's Transformers unchanged.

```bash
uv pip install --target .data/vls_runs/dinov3-deps --no-deps transformers==4.57.3 tokenizers==0.22.1
PYTHONPATH="$PWD/.data/vls_runs/dinov3-deps" .venv/bin/python rec_vis_steering_frozen_vlas/export_dinov3.py
bash run_vls_vertex.sh --dinov3 --check
```

The exported encoder runs on CPU during scene preparation. It removes the
CLS token and four register tokens before mapping patches to pixels. The
offline check verifies feature extraction and the 10-particle configuration.
After the current GPU job finishes, launch this variant with

```bash
TERM=xterm-256color bash run_vls_vertex.sh --dinov3
```

The session is `vls400-v3` and results go to `.data/vls_runs/vertex400-dinov3/`.
Omit `--dinov3` to resume the original DINOv2 run with four particles.
