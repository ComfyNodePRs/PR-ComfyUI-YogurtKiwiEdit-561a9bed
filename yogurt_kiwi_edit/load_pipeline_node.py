import comfy.model_management

from .pipeline_handle import KIWI_EDIT_PIPELINE_TYPE, KiwiEditPipelineHandle
from .shared import (
    KIWI_EDIT_EMPTY_OPTION,
    device_to_string,
    list_kiwi_edit_models,
    resolve_dtype,
    resolve_kiwi_edit_model_path,
)


class KiwiEditPipelineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_names = list_kiwi_edit_models()
        return {
            "required": {
                "model_name": (
                    model_names if model_names else [KIWI_EDIT_EMPTY_OPTION],
                    {"tooltip": "Select a Kiwi-Edit diffusers model folder from models/KiwiEdit."},
                ),
                "dtype": (["auto", "bfloat16", "float16", "float32"], {"default": "auto"}),
                "cpu_offload": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable diffusers CPU offload at load time.",
                    },
                ),
            },
        }

    RETURN_TYPES = (KIWI_EDIT_PIPELINE_TYPE,)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    OUTPUT_NODE = False

    _NODE_NAME = "Load Kiwi Edit Pipeline"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Load a Kiwi-Edit diffusers pipeline for expert split workflows."

    def load(self, model_name: str, dtype: str, cpu_offload: bool):
        from diffusers import DiffusionPipeline

        comfy.model_management.throw_exception_if_processing_interrupted()
        if not model_name or model_name == KIWI_EDIT_EMPTY_OPTION:
            raise FileNotFoundError("No Kiwi-Edit model found in models/KiwiEdit.")

        device = comfy.model_management.get_torch_device()
        torch_dtype = resolve_dtype(dtype, device)
        model_path = resolve_kiwi_edit_model_path(model_name)

        pipe = DiffusionPipeline.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )

        if cpu_offload:
            pipe.enable_model_cpu_offload(device=device)
        else:
            pipe.to(device=device, dtype=torch_dtype)

        comfy.model_management.soft_empty_cache()
        handle = KiwiEditPipelineHandle(
            pipe=pipe,
            model_path=model_path,
            device=device_to_string(device),
            dtype=str(torch_dtype).replace("torch.", ""),
            cpu_offload=bool(cpu_offload),
        )
        return (handle,)
