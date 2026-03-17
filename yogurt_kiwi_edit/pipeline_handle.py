from dataclasses import dataclass
from typing import Any


KIWI_EDIT_PIPELINE_TYPE = "KIWI_EDIT_PIPELINE"


@dataclass
class KiwiEditPipelineHandle:
    pipe: Any
    model_path: str
    device: str
    dtype: str
    cpu_offload: bool
