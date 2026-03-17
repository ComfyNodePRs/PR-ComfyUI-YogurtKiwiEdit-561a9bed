from .pipeline_handle import (
    KIWI_EDIT_CONDITIONING_TYPE,
    KIWI_EDIT_CONTEXT_TYPE,
    KIWI_EDIT_PIPELINE_TYPE,
    KiwiEditConditioningHandle,
    KiwiEditPipelineHandle,
)
from .shared import run_mllm_encode_context


class KiwiEditMLLMEncodeContext:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (KIWI_EDIT_PIPELINE_TYPE,),
                "conditioning": (KIWI_EDIT_CONDITIONING_TYPE,),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Editing instruction for Kiwi-Edit MLLM context encoding.",
                    },
                ),
            },
        }

    RETURN_TYPES = (KIWI_EDIT_CONTEXT_TYPE,)
    RETURN_NAMES = ("context",)
    FUNCTION = "encode_context"
    OUTPUT_NODE = False

    _NODE_NAME = "Kiwi Edit MLLM Encode Context"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Encode prompt and source frames with the Kiwi MLLM encoder."

    def encode_context(
        self,
        pipeline: KiwiEditPipelineHandle,
        conditioning: KiwiEditConditioningHandle,
        prompt: str,
    ):
        context = run_mllm_encode_context(
            pipeline=pipeline,
            conditioning=conditioning,
            prompt=prompt,
        )
        return (context,)
