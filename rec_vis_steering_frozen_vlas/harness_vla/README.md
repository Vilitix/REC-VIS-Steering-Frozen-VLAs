# RPent Harness VLA with Codex and OpenCode Go

Run commands from the repository root. Use the [LIBERO-Pro setup](../../README.md#install-libero-pro), the Codex CLI, and a CUDA GPU. Put your own
OpenCode Go credential in `rec_vis_steering_frozen_vlas/.env` as
`OPENCODE_API_KEY=...`. Keep that file local. The launcher reads only this
entry. All `.rpent/` paths below are relative to this harness folder. Codex uses a separate home in `.rpent/codex/`.

```bash
bash rec_vis_steering_frozen_vlas/harness_vla/install_rpent.sh
uv run python rec_vis_steering_frozen_vlas/harness_vla/rpent_go.py
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py --smoke
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py
```

The installer fetches SAM3 and RPent's published GPT-5.5 memory. For a
MuJoCo-only installation, use `bash rec_vis_steering_frozen_vlas/harness_vla/install_rpent.sh --mujoco-only` to skip
the SAM3 package and weights.

### Compare Vertex Flash-1017 with the earlier pilot

With Google Application Default Credentials and access to DeepSeek V4.1
Flash-1017 in the Vertex project configured in `run_vls_vertex.py`, run

```bash
.venv/bin/python -m rec_vis_steering_frozen_vlas.harness_vla.vertex_pilot --matched
```

This launches up to three paid trials using local PI05 and SAM3 INT8.
It repeats object task 1 seed 0, goal swap 1 seed 0 and object swap 2 seed 1
from the original five trials. The Vertex adapter selects the 1017 model
and records its actual model ID in `usage.jsonl`. Both runs use GPT-5.5
memory, default Vertex reasoning, up to 100 tool calls, and at most
32 images per request. Above 32 images the adapter drops the oldest
16 at a time and keeps the text.

To separately test early planner exits, substitute `--require-tools` for
`--matched`. This runs only goal swap 1 seed 0, requesting a tool call on
each turn. RPent's `finish` tool remains available. Run these pilots
sequentially so the second one sees the first one's usage.

Results resume under `.rpent/runs/vertex-1017-matched/replan-5_denoise-5/`
or `.rpent/runs/vertex-1017-required/replan-5_denoise-5/`.
`episodes.csv` counts valid simulator outcomes. `cost.csv` includes attempts
with recorded usage even if they failed. The two 1017 pilots stop sending
new requests once their combined estimated spend reaches $0.45. A final request can
cross that threshold. Estimates use [Vertex list prices](https://cloud.google.com/model-garden/partner-models/pricing)
before taxes and credits. The original five-trial mode without `--matched`
has no spending guard.

### Run or resume a batch

From the repository root, preview the schedule without starting the GPU
service or contacting the planner.
```bash
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py --dry-run
```

Start the batch with the following command. This can consume significant
OpenCode Go allowance and disk space. Run one instance per batch folder.

```bash
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py --batch
```

The defaults in `run_rpent.py` select tasks 0 and 1 in each of spatial,
object, goal and LIBERO-10. Each task runs separately under `_task`
(changed objectives) and `_swap` (changed placements) with seeds 0–49.
That gives 800 episodes. Append `--segmentation sam3-int8` to either command for learned segmentation.

Each episode starts a fresh planner process with up to 100 turns and 10,000
simulator steps. These are harness limits. The evaluator uses
different limits.

Edit [settings.py](settings.py) to change the execution horizon
and denoising steps. Both default to 5 for RPent only. Changing either selects a separate
results folder. Switching back resumes the corresponding batch. A planner
budget of 16 PI05 chunks allows up to 80 actions with this execution horizon.

Batch results are in `.rpent/batches/libero-pro/<backend>/replan-5_denoise-5/`.
Single runs use `.rpent/runs/<backend>/replan-5_denoise-5/<timestamp>/` inside
this folder.

- `episodes.csv` records native success, stop reason, time and artifact path.
- `summary.csv` gives rates from 0 to 1 by task, suite, perturbation and
  overall, using only valid completed episodes.
- `services/<timestamp>/libero.log` records simulator and model output.
- `<suite>/task-<id>/seed-<id>/<timestamp>/planner/result.json` is the
  source of truth for resuming and rebuilding the CSVs.

After interruption, repeat the same command. Valid successes and failures
are skipped. A missing or invalid result stops the batch for inspection
and is retried on restart. Set a new `BATCH_NAME` for a fresh experiment
or after changing the configuration, model weights or code. Keep prior
artifacts until the run is complete.

### Choose a segmentation backend

Run either command or change `SEGMENTATION` in `run_rpent.py`. Append
`--local-check` to test the simulator, PI05 and segmentation without a
planner call or API key. The check uses the prompt `basket` for the default
task. Other tasks may have no basket.

```bash
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py --segmentation sam3-int8
uv run python rec_vis_steering_frozen_vlas/harness_vla/run_rpent.py --segmentation mujoco
```

- **sam3-int8** (default) accepts SAM3 text and point prompts. On the first launch the
  service loads the original SAM3 weights on CPU and stores linear matrices
  with at least 65,536 entries as signed INT8.
  The service saves the packed weights in `.rpent/sam3_int8.pt` (about
  1.25 GiB, ignored by Git). Later launches load this cache directly.
  Keep `.rpent/sam3.pt` for validation and rebuilding. A change to its
  size or modification time, or to the cache format version, triggers a rebuild.
  For text prompts it resizes only the top-scoring mask returned to RPent. 
  This saves GPU storage and can change masks or add latency. 
  RPent's SAM3 revision is installed in `.rpent/sam3-python`
  separately because it declares an older NumPy requirement.
  
- **mujoco** uses simulator instance IDs, with no SAM3 required. 
  Use a visible object name such as `basket`, an
  instance ID such as `basket_1`, or a pixel `[row, column]` on a task object
  or fixture. The mask covers visible geometry of that instance, including
  child bodies. Background and robot pixels have no task label. Use a point
  for ambiguous names. This backend does not interpret arbitrary descriptions
  or disambiguate by spatial relations. A score of 1 denotes an ID match.
  


Codex runs with `deepseek-v4.1-flash` via the Go Responses endpoint.
A loopback service exposes the local simulator and the frozen
`lerobot/pi05_libero_finetuned_v044` checkpoint from `init.py` through RPent's
environment and VLA interfaces.
