"""PI05 inference settings shared by the standalone evaluator and RPent."""

REPLAN_STEPS = 10         # Actions to execute before observing again (1–50).
NUM_INFERENCE_STEPS = 10  # Flow-matching denoising iterations per prediction.

if type(REPLAN_STEPS) is not int or not 1 <= REPLAN_STEPS <= 50:
    raise ValueError("REPLAN_STEPS must be an integer from 1 to 50")
if type(NUM_INFERENCE_STEPS) is not int or NUM_INFERENCE_STEPS < 1:
    raise ValueError("NUM_INFERENCE_STEPS must be a positive integer")

RUN_TAG = f"replan-{REPLAN_STEPS}_denoise-{NUM_INFERENCE_STEPS}"
SETTINGS = {"replan_steps": REPLAN_STEPS, "num_inference_steps": NUM_INFERENCE_STEPS}
