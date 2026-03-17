import os
from typing import Iterable, List, Optional

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl, Types

from .pipeline_handle import KIWI_EDIT_PIPELINE_TYPE, KiwiEditPipelineHandle

KIWI_EDIT_FOLDER_NAME = "kiwi_edit"
KIWI_EDIT_EMPTY_OPTION = "[No models found in models/KiwiEdit]"


def _device_to_string(device: torch.device) -> str:
    if getattr(device, "index", None) is None:
        return str(device)
    return f"{device.type}:{device.index}"


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "auto":
        if comfy.model_management.should_use_bf16(device):
            return torch.bfloat16
        if getattr(device, "type", "cpu") != "cpu":
            return torch.float16
        return torch.float32

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    tensor = image.detach().cpu()
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.dim() != 3:
        raise ValueError(f"Expected image tensor with 3 dims, got shape: {tuple(tensor.shape)}")
    if tensor.shape[-1] == 1:
        tensor = tensor.repeat(1, 1, 3)
    elif tensor.shape[-1] > 3:
        tensor = tensor[..., :3]
    tensor = tensor.clamp(0.0, 1.0)
    array = (tensor.numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def _resize_frames(frames: List[Image.Image], max_pixels: int) -> List[Image.Image]:
    if not frames:
        return frames

    width, height = frames[0].size
    if max_pixels <= 0:
        return frames

    scale = min(1.0, float(max_pixels / float(width * height)) ** 0.5)
    if scale >= 1.0:
        return frames

    resized_width = max(16, int(width * scale) // 16 * 16)
    resized_height = max(16, int(height * scale) // 16 * 16)
    if resized_width == width and resized_height == height:
        return frames

    return [frame.resize((resized_width, resized_height), Image.LANCZOS) for frame in frames]


def _normalize_pipeline_output(video_output) -> torch.Tensor:
    if isinstance(video_output, torch.Tensor):
        output = video_output.detach().cpu()
        if output.dim() == 5:
            output = output.squeeze(0).permute(1, 2, 3, 0)
        elif output.dim() == 4 and output.shape[-1] not in (1, 3, 4) and output.shape[1] in (1, 3, 4):
            output = output.permute(0, 2, 3, 1)
        if output.dim() != 4:
            raise ValueError(f"Unexpected Kiwi-Edit tensor output shape: {tuple(output.shape)}")
        if output.dtype == torch.uint8:
            output = output.float() / 255.0
        output = output.float().clamp(0.0, 1.0)
        if output.shape[-1] == 1:
            output = output.repeat(1, 1, 1, 3)
        elif output.shape[-1] > 3:
            output = output[..., :3]
        return output

    if isinstance(video_output, np.ndarray):
        output = torch.from_numpy(video_output)
        if output.dim() == 4 and output.shape[-1] not in (1, 3, 4) and output.shape[1] in (1, 3, 4):
            output = output.permute(0, 2, 3, 1)
        if output.dim() != 4:
            raise ValueError(f"Unexpected Kiwi-Edit ndarray output shape: {tuple(output.shape)}")
        if output.dtype == torch.uint8:
            output = output.float() / 255.0
        output = output.float().clamp(0.0, 1.0)
        if output.shape[-1] == 1:
            output = output.repeat(1, 1, 1, 3)
        elif output.shape[-1] > 3:
            output = output[..., :3]
        return output

    if hasattr(video_output, "frames"):
        return _normalize_pipeline_output(video_output.frames)
    if hasattr(video_output, "images"):
        return _normalize_pipeline_output(video_output.images)
    if hasattr(video_output, "videos"):
        return _normalize_pipeline_output(video_output.videos)

    if isinstance(video_output, list):
        frames = []
        for frame in video_output:
            if isinstance(frame, Image.Image):
                frames.append(_pil_to_tensor(frame))
            elif isinstance(frame, torch.Tensor):
                tensor = frame.detach().cpu()
                if tensor.dim() == 4:
                    tensor = tensor[0]
                if tensor.dim() == 3 and tensor.shape[-1] not in (1, 3, 4) and tensor.shape[0] in (1, 3, 4):
                    tensor = tensor.permute(1, 2, 0)
                if tensor.dtype == torch.uint8:
                    tensor = tensor.float() / 255.0
                tensor = tensor.float().clamp(0.0, 1.0)
                if tensor.shape[-1] == 1:
                    tensor = tensor.repeat(1, 1, 3)
                elif tensor.shape[-1] > 3:
                    tensor = tensor[..., :3]
                frames.append(tensor)
            elif isinstance(frame, np.ndarray):
                tensor = torch.from_numpy(frame)
                if tensor.dim() == 3 and tensor.shape[-1] not in (1, 3, 4) and tensor.shape[0] in (1, 3, 4):
                    tensor = tensor.permute(1, 2, 0)
                if tensor.dtype == torch.uint8:
                    tensor = tensor.float() / 255.0
                tensor = tensor.float().clamp(0.0, 1.0)
                if tensor.shape[-1] == 1:
                    tensor = tensor.repeat(1, 1, 3)
                elif tensor.shape[-1] > 3:
                    tensor = tensor[..., :3]
                frames.append(tensor)
            else:
                raise TypeError(f"Unsupported Kiwi-Edit frame type: {type(frame)!r}")
        if not frames:
            raise ValueError("Kiwi-Edit returned no frames")
        return torch.stack(frames, dim=0)

    raise TypeError(f"Unsupported Kiwi-Edit output type: {type(video_output)!r}")


def _list_kiwi_edit_models() -> List[str]:
    paths = []
    for search_path in folder_paths.get_folder_paths(KIWI_EDIT_FOLDER_NAME):
        if os.path.exists(search_path):
            for root, _subdirs, files in os.walk(search_path, followlinks=True):
                if "model_index.json" in files:
                    paths.append(os.path.relpath(root, start=search_path))
    return sorted(set(paths))


def _resolve_kiwi_edit_model_path(model_name: str) -> str:
    model_name = os.path.relpath(os.path.join("/", model_name), "/")
    for search_path in folder_paths.get_folder_paths(KIWI_EDIT_FOLDER_NAME):
        candidate = os.path.join(search_path, model_name)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model_index.json")):
            return candidate
    raise FileNotFoundError(
        f"Kiwi-Edit model '{model_name}' not found under models/KiwiEdit."
    )


class _ProgressWrapper:
    def __init__(self, iterable: Iterable, total: int, node_id: Optional[str]):
        self._iterable = iterable
        self._progress_bar = comfy.utils.ProgressBar(total, node_id=node_id)

    def __iter__(self):
        for index, item in enumerate(self._iterable):
            comfy.model_management.throw_exception_if_processing_interrupted()
            yield item
            self._progress_bar.update_absolute(index + 1)


class KiwiEditPipelineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_names = _list_kiwi_edit_models()
        return {
            "required": {
                "model_name": (
                    model_names if len(model_names) > 0 else [KIWI_EDIT_EMPTY_OPTION],
                    {
                        "tooltip": "Select a Kiwi-Edit diffusers model folder from models/KiwiEdit.",
                    },
                ),
                "dtype": (
                    ["auto", "bfloat16", "float16", "float32"],
                    {"default": "auto"},
                ),
                "cpu_offload": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable diffusers CPU offload to reduce VRAM usage.",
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
    DESCRIPTION = "Load a Kiwi-Edit diffusers pipeline for reuse in downstream edit nodes."

    def load(self, model_name: str, dtype: str, cpu_offload: bool):
        from diffusers import DiffusionPipeline

        comfy.model_management.throw_exception_if_processing_interrupted()
        if not model_name or model_name == KIWI_EDIT_EMPTY_OPTION:
            raise FileNotFoundError("No Kiwi-Edit model found in models/KiwiEdit.")

        device = comfy.model_management.get_torch_device()
        torch_dtype = _resolve_dtype(dtype, device)
        model_path = _resolve_kiwi_edit_model_path(model_name)

        pipe = DiffusionPipeline.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )

        if cpu_offload:
            pipe.enable_model_cpu_offload(device=device)
        pipe.to(device=device, dtype=torch_dtype)

        comfy.model_management.soft_empty_cache()

        handle = KiwiEditPipelineHandle(
            pipe=pipe,
            model_path=model_path,
            device=_device_to_string(device),
            dtype=str(torch_dtype).replace("torch.", ""),
            cpu_offload=bool(cpu_offload),
        )
        return (handle,)


class KiwiEditVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": (KIWI_EDIT_PIPELINE_TYPE,),
                "source_video": ("VIDEO",),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Editing instruction for Kiwi-Edit.",
                    },
                ),
                "num_inference_steps": (
                    "INT",
                    {"default": 50, "min": 1, "max": 500, "step": 1},
                ),
                "guidance_scale": (
                    "FLOAT",
                    {"default": 5.0, "min": 0.0, "max": 50.0, "step": 0.1},
                ),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF},
                ),
                "max_frames": (
                    "INT",
                    {"default": 81, "min": 1, "max": 4096, "step": 1},
                ),
                "max_pixels": (
                    "INT",
                    {"default": 720 * 1280, "min": 16 * 16, "max": 8192 * 8192, "step": 16},
                ),
                "tiled": (
                    "BOOLEAN",
                    {"default": True},
                ),
            },
            "optional": {
                "ref_image": ("IMAGE",),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "edit_video"
    OUTPUT_NODE = False

    _NODE_NAME = "Kiwi Edit Video"
    CATEGORY = "YogurtKiwiEdit/Video"
    DESCRIPTION = "Edit a source video with Kiwi-Edit and return a ComfyUI VIDEO object."

    def edit_video(
        self,
        pipeline: KiwiEditPipelineHandle,
        source_video,
        prompt: str,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        max_frames: int,
        max_pixels: int,
        tiled: bool,
        ref_image: Optional[torch.Tensor] = None,
        unique_id: Optional[str] = None,
    ):
        comfy.model_management.throw_exception_if_processing_interrupted()

        fps = float(source_video.get_frame_rate())
        trimmed_video = source_video
        if fps > 0:
            duration = max_frames / fps
            candidate = source_video.as_trimmed(0.0, duration, strict_duration=False)
            if candidate is not None:
                trimmed_video = candidate

        components = trimmed_video.get_components()
        images = components.images[:max_frames]
        if images.shape[0] == 0:
            raise ValueError("Source video has no frames after trimming.")

        source_frames = [_tensor_to_pil(frame) for frame in images]
        source_frames = _resize_frames(source_frames, max_pixels)
        height, width = source_frames[0].size[1], source_frames[0].size[0]

        ref_frames = None
        if ref_image is not None:
            if ref_image.dim() == 3:
                ref_tensor = ref_image
            elif ref_image.dim() == 4:
                ref_tensor = ref_image[0]
            else:
                raise ValueError(f"Unexpected ref_image shape: {tuple(ref_image.shape)}")
            ref_frames = [_tensor_to_pil(ref_tensor)]

        total_steps = int(num_inference_steps)

        def progress_bar(iterable: Iterable):
            return _ProgressWrapper(iterable, total_steps, unique_id)

        with torch.inference_mode():
            pipeline.pipe.to(device=comfy.model_management.get_torch_device())
            output_frames = pipeline.pipe(
                prompt=prompt,
                source_video=source_frames,
                ref_image=ref_frames,
                height=height,
                width=width,
                num_frames=min(max_frames, len(source_frames)),
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                tiled=tiled,
                progress_bar=progress_bar,
            )

        output_tensor = _normalize_pipeline_output(output_frames)
        if output_tensor.shape[0] == 0:
            raise ValueError("Kiwi-Edit returned no output frames.")

        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=output_tensor,
                audio=components.audio,
                frame_rate=components.frame_rate,
                metadata=components.metadata,
            )
        )

        comfy.model_management.soft_empty_cache()
        return (video,)
