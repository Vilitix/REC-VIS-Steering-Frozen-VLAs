# Harness + VLS with required tool calls

Run from the repository root. The launch command starts a paid Vertex evaluation in the detached tmux session `vertex50-required-medium-guided`. Repeat it to resume.

```bash
bash rec_vis_steering_frozen_vlas/harness_vla/vertex_tools.sh --medium
```

Keep `--medium` and append `status` for a local checkpoint and retry report, `pause` to finish the current episode or `stop` to interrupt it. An optional `--max-usd` sets an estimated cumulative spend threshold. Include it again when resuming. Omitting `--medium` selects the independent xhigh batch.

The experiment uses the same 50 episodes as `vertex100.sh --report50 --medium`. Each seed from 1 through 5 covers tasks 0–4 of `libero_object_task` and `libero_object_swap`. The checkpoint, VLS settings, planner, memory and three-reminder fallback follow that launcher.

Four changes run together.

1. The planner must include a tool call on every turn, using `finish` to end the episode.
2. `back_project_pixel` requires both `row` and `col`. `back_project_region` requires two pairs of bounds. Both call the original LIBERO projection code.
3. Vertex receives `tool_choice="required"` when tools are available.
4. The tool descriptions include example calls for projection, segmentation, motion and the two PI05 skills.

Compare `.rpent/batches/vertex50-required-medium/guided/` with `.rpent/batches/vertex50-toolcall-medium/guided/` under the same replan and denoising folder. Match `episodes.csv` rows by suite, task and seed. Compare simulator success, elapsed time, cost and the retries received by Codex from the status command. The experiment evaluates the four changes together. The run saves the tool configuration in `interface.json`.

Run the offline checks without starting Vertex or the simulator.

```bash
.venv/bin/python -m unittest rec_vis_steering_frozen_vlas.harness_vla.test_vertex_tools
```
