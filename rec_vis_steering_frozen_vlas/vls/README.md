# VLS

Code of [VLS](https://github.com/Vision-Language-Steering/code) (commit `b6e87ed`, MIT, see `LICENSE`),
copied here so we can modify it. It runs in its own environment (`vls/.venv`) because it needs a modified
fork of lerobot.

## Setup (once)

```bash
bash rec_vis_steering_frozen_vlas/vls/setup_vls.sh
hf auth login        # after accepting https://huggingface.co/google/paligemma-3b-pt-224
```

## Run

Edit the constants of `../evaluate_vls.py`, then:

```bash
export OPENAI_API_KEY=...    # only for mode B (pi0.5 + VLS); never write it in a file
python3 rec_vis_steering_frozen_vlas/evaluate_vls.py
```

Results (table, videos, the rewards written by the VLM) go to `.data/vls_runs/<TAG>/`.



## To know

- 3 tasks at a time is the limit on a 12 GB GPU (one simulator per task, plus the model).
- Stage recognition is off (it calls Gemini): only the stage-1 reward is used.

