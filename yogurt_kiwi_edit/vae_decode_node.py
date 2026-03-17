from .pipeline_handle import (
    KIWI_EDIT_LATENTS_TYPE,
    KIWI_EDIT_PIPELINE_TYPE,
    KiwiEditLatentsHandle,
    KiwiEditPipelineHandle,
)
from .shared import decode_latents_to_video


class KiwiEditVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (KIWI_EDIT_PIPELINE_TYPE,),
                "latents": (KIWI_EDIT_LATENTS_TYPE,),
                "tiled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable diffusers VAE tiled decode for the final latent decode step.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "decode"
    OUTPUT_NODE = False

    _NODE_NAME = "Kiwi Edit VAE Decode"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Decode Kiwi-Edit latents with only the VAE on the active device."

    def decode(
        self,
        pipeline: KiwiEditPipelineHandle,
        latents: KiwiEditLatentsHandle,
        tiled: bool,
    ):
        video = decode_latents_to_video(pipeline, latents, tiled=tiled)
        return (video,)
