from typing import Optional

from .pipeline_handle import (
    KIWI_EDIT_CONDITIONING_TYPE,
    KIWI_EDIT_CONTEXT_TYPE,
    KIWI_EDIT_LATENTS_TYPE,
    KIWI_EDIT_PIPELINE_TYPE,
    KiwiEditConditioningHandle,
    KiwiEditContextHandle,
    KiwiEditPipelineHandle,
)
from .shared import run_generate_latents


class KiwiEditGenerateLatents:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (KIWI_EDIT_PIPELINE_TYPE,),
                "conditioning": (KIWI_EDIT_CONDITIONING_TYPE,),
                "context": (KIWI_EDIT_CONTEXT_TYPE,),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 500, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "sigma_shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.1}),
                "denoising_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = (KIWI_EDIT_LATENTS_TYPE,)
    RETURN_NAMES = ("latents",)
    FUNCTION = "generate_latents"
    OUTPUT_NODE = False

    _NODE_NAME = "Kiwi Edit Generate Latents"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Run the Kiwi denoising loop using pre-encoded conditioning and MLLM context."

    def generate_latents(
        self,
        pipeline: KiwiEditPipelineHandle,
        conditioning: KiwiEditConditioningHandle,
        context: KiwiEditContextHandle,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        sigma_shift: float,
        denoising_strength: float,
        unique_id: Optional[str] = None,
    ):
        latents = run_generate_latents(
            pipeline=pipeline,
            conditioning=conditioning,
            context=context,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            sigma_shift=sigma_shift,
            denoising_strength=denoising_strength,
            unique_id=unique_id,
        )
        return (latents,)
