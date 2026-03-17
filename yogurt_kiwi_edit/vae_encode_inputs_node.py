from typing import Optional

import torch

from .pipeline_handle import (
    KIWI_EDIT_CONDITIONING_TYPE,
    KIWI_EDIT_PIPELINE_TYPE,
    KiwiEditPipelineHandle,
)
from .shared import run_vae_encode_inputs


class KiwiEditVAEEncodeInputs:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (KIWI_EDIT_PIPELINE_TYPE,),
                "source_video": ("VIDEO",),
                "max_frames": ("INT", {"default": 81, "min": 1, "max": 4096, "step": 1}),
                "max_pixels": (
                    "INT",
                    {"default": 720 * 1280, "min": 16 * 16, "max": 8192 * 8192, "step": 16},
                ),
                "tiled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable diffusers VAE tiled encode for source/reference/input-video encoding.",
                    },
                ),
            },
            "optional": {
                "source_input_video": ("VIDEO",),
                "ref_image": ("IMAGE",),
                "input_video": ("VIDEO",),
            },
        }

    RETURN_TYPES = (KIWI_EDIT_CONDITIONING_TYPE,)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode_inputs"
    OUTPUT_NODE = False

    _NODE_NAME = "Kiwi Edit VAE Encode Inputs"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Encode source, reference, and input-video conditioning with only the VAE on the accelerator."

    def encode_inputs(
        self,
        pipeline: KiwiEditPipelineHandle,
        source_video,
        max_frames: int,
        max_pixels: int,
        tiled: bool,
        source_input_video=None,
        ref_image: Optional[torch.Tensor] = None,
        input_video=None,
    ):
        conditioning = run_vae_encode_inputs(
            pipeline=pipeline,
            source_video=source_video,
            max_frames=max_frames,
            max_pixels=max_pixels,
            tiled=tiled,
            source_input_video=source_input_video,
            ref_image=ref_image,
            input_video=input_video,
        )
        return (conditioning,)
