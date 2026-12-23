"""PI05 inference settings for the standalone evaluator and init.py."""

REPLAN_STEPS = 10         # Actions to execute before observing again (1–50).
NUM_INFERENCE_STEPS = 10  # Flow-matching denoising iterations per prediction.


def inference_settings(replan_steps, num_inference_steps):
    if type(replan_steps) is not int or not 1 <= replan_steps <= 50:
        raise ValueError("REPLAN_STEPS must be an integer from 1 to 50")
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError("NUM_INFERENCE_STEPS must be a positive integer")
    tag = f"replan-{replan_steps}_denoise-{num_inference_steps}"
    return tag, {"replan_steps": replan_steps, "num_inference_steps": num_inference_steps}


RUN_TAG, SETTINGS = inference_settings(REPLAN_STEPS, NUM_INFERENCE_STEPS)
