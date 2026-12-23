"""PI05 settings for RPent single episodes and batches only."""
from rec_vis_steering_frozen_vlas.pi05_settings import inference_settings

REPLAN_STEPS = 5
NUM_INFERENCE_STEPS = 5

RUN_TAG, SETTINGS = inference_settings(REPLAN_STEPS, NUM_INFERENCE_STEPS)
