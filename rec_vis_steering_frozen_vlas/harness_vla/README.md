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

Edit [pi05_settings.py](../pi05_settings.py) to change the execution horizon
and denoising steps. Both default to 10. Changing either selects a separate
results folder. Switching back resumes the corresponding batch. A planner
budget of 16 PI05 chunks allows up to 160 actions with this execution horizon.

Batch results are in `.rpent/batches/libero-pro/<backend>/replan-10_denoise-10/`.
Single runs use `.rpent/runs/<backend>/replan-10_denoise-10/<timestamp>/` inside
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
