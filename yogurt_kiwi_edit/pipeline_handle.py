from dataclasses import dataclass
from typing import Any


KIWI_EDIT_PIPELINE_TYPE = "KIWI_EDIT_PIPELINE"
KIWI_EDIT_CONDITIONING_TYPE = "KIWI_EDIT_CONDITIONING"
KIWI_EDIT_CONTEXT_TYPE = "KIWI_EDIT_CONTEXT"
KIWI_EDIT_LATENTS_TYPE = "KIWI_EDIT_LATENTS"


@dataclass
class KiwiEditPipelineHandle:
    pipe: Any
    model_path: str
    device: str
    dtype: str
    cpu_offload: bool


@dataclass
class KiwiEditConditioningHandle:
    pipeline_model_path: str
    source_frames: Any
    ref_images: Any
    vae_source_input: Any
    vae_ref_image: Any
    input_latents: Any
    height: int
    width: int
    num_frames: int
    tiled: bool
    audio: Any
    frame_rate: Any
    metadata: Any = None


@dataclass
class KiwiEditContextHandle:
    pipeline_model_path: str
    context: Any
    prompt: str


@dataclass
class KiwiEditLatentsHandle:
    pipeline_model_path: str
    latents: Any
    audio: Any
    frame_rate: Any
    metadata: Any = None
