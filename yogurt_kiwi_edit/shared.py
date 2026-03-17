import os
from typing import Any, Iterable, List, Optional

import numpy as np
import torch
from PIL import Image, ImageOps

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl, Types

from .pipeline_handle import (
    KiwiEditConditioningHandle,
    KiwiEditContextHandle,
    KiwiEditLatentsHandle,
    KiwiEditPipelineHandle,
)

KIWI_EDIT_FOLDER_NAME = "kiwi_edit"
KIWI_EDIT_EMPTY_OPTION = "[No models found in models/KiwiEdit]"


def device_to_string(device: torch.device) -> str:
    if getattr(device, "index", None) is None:
        return str(device)
    return f"{device.type}:{device.index}"


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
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


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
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


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)


def resize_frames(frames: List[Image.Image], max_pixels: int) -> List[Image.Image]:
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


def normalize_pipeline_output(video_output) -> torch.Tensor:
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
        return normalize_pipeline_output(torch.from_numpy(video_output))

    for attr in ("frames", "images", "videos"):
        if hasattr(video_output, attr):
            return normalize_pipeline_output(getattr(video_output, attr))

    if isinstance(video_output, list):
        frames = []
        for frame in video_output:
            if isinstance(frame, Image.Image):
                frames.append(pil_to_tensor(frame))
                continue
            if isinstance(frame, np.ndarray):
                frame = torch.from_numpy(frame)
            if isinstance(frame, torch.Tensor):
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
                continue
            raise TypeError(f"Unsupported Kiwi-Edit frame type: {type(frame)!r}")
        if not frames:
            raise ValueError("Kiwi-Edit returned no frames")
        return torch.stack(frames, dim=0)

    raise TypeError(f"Unsupported Kiwi-Edit output type: {type(video_output)!r}")


def detach_to_cpu(value: Any):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, list):
        return [detach_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(item) for item in value)
    if isinstance(value, dict):
        return {key: detach_to_cpu(item) for key, item in value.items()}
    return value


def move_value_to_device(value: Any, device: torch.device, dtype: Optional[torch.dtype] = None):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        kwargs = {"device": device}
        if dtype is not None and torch.is_floating_point(value):
            kwargs["dtype"] = dtype
        return value.to(**kwargs)
    if isinstance(value, list):
        return [move_value_to_device(item, device, dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(move_value_to_device(item, device, dtype) for item in value)
    if isinstance(value, dict):
        return {key: move_value_to_device(item, device, dtype) for key, item in value.items()}
    return value


def prepare_video_frames(video, max_frames: int, max_pixels: int, label: str):
    fps = float(video.get_frame_rate())
    trimmed_video = video
    if fps > 0:
        duration = max_frames / fps
        candidate = video.as_trimmed(0.0, duration, strict_duration=False)
        if candidate is not None:
            trimmed_video = candidate

    components = trimmed_video.get_components()
    images = components.images[:max_frames]
    if images.shape[0] == 0:
        raise ValueError(f"{label} has no frames after trimming.")

    frames = [tensor_to_pil(frame) for frame in images]
    frames = resize_frames(frames, max_pixels)
    return components, frames


def prepare_optional_video_frames(video, max_frames: int, max_pixels: int, label: str):
    if video is None:
        return None, None
    return prepare_video_frames(video, max_frames=max_frames, max_pixels=max_pixels, label=label)


def prepare_ref_images(ref_image: Optional[torch.Tensor]) -> Optional[List[Image.Image]]:
    if ref_image is None:
        return None
    tensor = ref_image.detach().cpu()
    if tensor.dim() == 3:
        return [tensor_to_pil(tensor)]
    if tensor.dim() == 4:
        return [tensor_to_pil(frame) for frame in tensor]
    raise ValueError(f"Unexpected ref_image shape: {tuple(tensor.shape)}")


def list_kiwi_edit_models() -> List[str]:
    paths = []
    for search_path in folder_paths.get_folder_paths(KIWI_EDIT_FOLDER_NAME):
        if os.path.exists(search_path):
            for root, _subdirs, files in os.walk(search_path, followlinks=True):
                if "model_index.json" in files:
                    paths.append(os.path.relpath(root, start=search_path))
    return sorted(set(paths))


def resolve_kiwi_edit_model_path(model_name: str) -> str:
    model_name = os.path.relpath(os.path.join("/", model_name), "/")
    for search_path in folder_paths.get_folder_paths(KIWI_EDIT_FOLDER_NAME):
        candidate = os.path.join(search_path, model_name)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model_index.json")):
            return candidate
    raise FileNotFoundError(f"Kiwi-Edit model '{model_name}' not found under models/KiwiEdit.")


class ProgressWrapper:
    def __init__(self, iterable: Iterable, total: int, node_id: Optional[str]):
        self._iterable = iterable
        self._progress_bar = comfy.utils.ProgressBar(total, node_id=node_id)

    def __iter__(self):
        for index, item in enumerate(self._iterable):
            comfy.model_management.throw_exception_if_processing_interrupted()
            yield item
            self._progress_bar.update_absolute(index + 1)


def maybe_free_model_hooks(pipe) -> None:
    maybe_free = getattr(pipe, "maybe_free_model_hooks", None)
    if callable(maybe_free):
        maybe_free()


def move_module(module, device: str | torch.device, dtype: Optional[torch.dtype] = None) -> None:
    if module is None or not hasattr(module, "to"):
        return
    try:
        if dtype is not None:
            module.to(device=device, dtype=dtype)
        else:
            module.to(device=device)
    except TypeError:
        module.to(device=device)
    except Exception:
        pass


def resolve_component(pipe, name: str):
    components = getattr(pipe, "components", {})
    if isinstance(components, dict) and name in components:
        return components[name]
    return getattr(pipe, name, None)


def move_non_stage_modules_to_cpu(pipe, keep_names: set[str]) -> None:
    components = getattr(pipe, "components", {})
    if not isinstance(components, dict):
        return
    for name, module in components.items():
        if name in keep_names:
            continue
        move_module(module, "cpu")


def move_stage_modules_to_device(pipe, module_names: Iterable[str], device: torch.device, dtype: torch.dtype) -> None:
    for name in module_names:
        move_module(resolve_component(pipe, name), device=device, dtype=dtype)


def configure_vae_tiling(pipe, tiled: bool) -> None:
    vae = resolve_component(pipe, "vae")
    if vae is None:
        return

    if tiled:
        enable_tiling = getattr(vae, "enable_tiling", None)
        if callable(enable_tiling):
            enable_tiling()
        elif hasattr(vae, "use_tiling"):
            vae.use_tiling = True
        return

    disable_tiling = getattr(vae, "disable_tiling", None)
    if callable(disable_tiling):
        disable_tiling()
    elif hasattr(vae, "use_tiling"):
        vae.use_tiling = False


def ensure_handle_matches_pipeline(pipeline: KiwiEditPipelineHandle, handle, handle_name: str) -> None:
    handle_model_path = getattr(handle, "pipeline_model_path", None)
    if handle_model_path != pipeline.model_path:
        raise ValueError(
            f"{handle_name} was created from '{handle_model_path}', but the connected pipeline is "
            f"'{pipeline.model_path}'."
        )


def get_runtime_device_dtype(pipeline: KiwiEditPipelineHandle):
    device = comfy.model_management.get_torch_device()
    torch_dtype = resolve_dtype(pipeline.dtype, device)
    return device, torch_dtype


def compute_target_geometry(pipe, width: int, height: int, num_frames: int):
    check_resize = getattr(pipe, "_check_resize", None)
    if callable(check_resize):
        try:
            return check_resize(height, width, num_frames, h_div=32, w_div=32)
        except TypeError:
            return check_resize(height, width, num_frames)
    return height, width, num_frames


def encode_video_frames(pipe, frames: List[Image.Image], width: int, height: int, num_frames: int, device, dtype):
    selected_frames = [frames[index] for index in range(min(num_frames, len(frames)))]
    if not selected_frames:
        raise ValueError("Expected at least one frame for VAE encoding.")
    resized_frames = [frame.resize((width, height), Image.LANCZOS) for frame in selected_frames]
    source_tensor = pipe._preprocess_video(resized_frames, dtype=torch.float32, device=device)
    latent = pipe.vae.encode(source_tensor).latent_dist.sample()
    return latent.to(dtype=dtype)


def encode_ref_images(pipe, ref_images: Optional[List[Image.Image]], width: int, height: int, device, dtype):
    if not ref_images:
        return None

    encoded = []
    target_size = (width, height)
    for image in ref_images:
        padded = ImageOps.pad(image, target_size, color="white", centering=(0.5, 0.5))
        ref_tensor = pipe._preprocess_video([padded], dtype=torch.float32, device=device)
        ref_latent = pipe.vae.encode(ref_tensor).latent_dist.sample()
        encoded.append(ref_latent.to(dtype=dtype))
    return encoded


def prepare_mllm_context(pipe, prompt: str, source_frames: List[Image.Image], ref_images: Optional[List[Image.Image]]):
    if not source_frames:
        return None

    pipe.mllm_encoder._ensure_qwen_loaded()
    if ref_images:
        return pipe.mllm_encoder(prompt, src_video=source_frames, ref_image=ref_images)
    if len(source_frames) == 1:
        return pipe.mllm_encoder(prompt, src_image=source_frames)
    return pipe.mllm_encoder(prompt, src_video=source_frames)


def extract_vae_shape_params(pipe):
    z_dim = pipe.vae.config.z_dim
    dim_mult = pipe.vae.config.get("dim_mult", [1, 2, 4, 4])
    temporal_downsample = pipe.vae.config.get("temperal_downsample", [False, True, True])
    spatial_factor = 2 ** len(dim_mult)
    temporal_factor = 2 ** sum(temporal_downsample)
    return z_dim, spatial_factor, temporal_factor


def run_vae_encode_inputs(
    pipeline: KiwiEditPipelineHandle,
    source_video,
    max_frames: int,
    max_pixels: int,
    tiled: bool,
    source_input_video=None,
    ref_image: Optional[torch.Tensor] = None,
    input_video=None,
) -> KiwiEditConditioningHandle:
    comfy.model_management.throw_exception_if_processing_interrupted()

    source_components, source_frames = prepare_video_frames(
        source_video,
        max_frames=max_frames,
        max_pixels=max_pixels,
        label="Source video",
    )
    _source_input_components, source_input_frames = prepare_optional_video_frames(
        source_input_video,
        max_frames=max_frames,
        max_pixels=max_pixels,
        label="Source input video",
    )
    _input_video_components, input_video_frames = prepare_optional_video_frames(
        input_video,
        max_frames=max_frames,
        max_pixels=max_pixels,
        label="Input video",
    )
    ref_images = prepare_ref_images(ref_image)

    pipe = pipeline.pipe
    device, runtime_dtype = get_runtime_device_dtype(pipeline)
    source_height = source_frames[0].size[1]
    source_width = source_frames[0].size[0]
    target_height, target_width, target_num_frames = compute_target_geometry(
        pipe,
        width=source_width,
        height=source_height,
        num_frames=min(max_frames, len(source_frames)),
    )

    move_non_stage_modules_to_cpu(pipe, keep_names={"vae"})
    move_stage_modules_to_device(pipe, {"vae"}, device=device, dtype=runtime_dtype)
    configure_vae_tiling(pipe, tiled=tiled)
    comfy.model_management.soft_empty_cache()

    with torch.inference_mode():
        source_for_vae = source_input_frames if source_input_frames is not None else source_frames
        vae_source_input = encode_video_frames(
            pipe,
            frames=source_for_vae,
            width=target_width,
            height=target_height,
            num_frames=target_num_frames,
            device=device,
            dtype=runtime_dtype,
        )
        vae_ref_image = encode_ref_images(
            pipe,
            ref_images=ref_images,
            width=target_width,
            height=target_height,
            device=device,
            dtype=runtime_dtype,
        )
        input_latents = None
        if input_video_frames is not None:
            input_latents = encode_video_frames(
                pipe,
                frames=input_video_frames,
                width=target_width,
                height=target_height,
                num_frames=target_num_frames,
                device=device,
                dtype=runtime_dtype,
            )

    move_module(pipe.vae, "cpu")
    maybe_free_model_hooks(pipe)
    comfy.model_management.soft_empty_cache()

    return KiwiEditConditioningHandle(
        pipeline_model_path=pipeline.model_path,
        source_frames=source_frames,
        ref_images=ref_images,
        vae_source_input=detach_to_cpu(vae_source_input),
        vae_ref_image=detach_to_cpu(vae_ref_image),
        input_latents=detach_to_cpu(input_latents),
        height=int(target_height),
        width=int(target_width),
        num_frames=int(target_num_frames),
        tiled=bool(tiled),
        audio=source_components.audio,
        frame_rate=source_components.frame_rate,
        metadata=source_components.metadata,
    )


def run_mllm_encode_context(
    pipeline: KiwiEditPipelineHandle,
    conditioning: KiwiEditConditioningHandle,
    prompt: str,
) -> KiwiEditContextHandle:
    comfy.model_management.throw_exception_if_processing_interrupted()
    ensure_handle_matches_pipeline(pipeline, conditioning, "conditioning")

    pipe = pipeline.pipe
    device, runtime_dtype = get_runtime_device_dtype(pipeline)

    move_non_stage_modules_to_cpu(pipe, keep_names={"mllm_encoder"})
    if hasattr(pipe, "mllm_encoder") and hasattr(pipe.mllm_encoder, "_ensure_qwen_loaded"):
        pipe.mllm_encoder._ensure_qwen_loaded()
    move_stage_modules_to_device(pipe, {"mllm_encoder"}, device=device, dtype=runtime_dtype)
    comfy.model_management.soft_empty_cache()

    with torch.inference_mode():
        context = prepare_mllm_context(
            pipe,
            prompt=prompt,
            source_frames=conditioning.source_frames,
            ref_images=conditioning.ref_images,
        )

    move_module(resolve_component(pipe, "mllm_encoder"), "cpu")
    maybe_free_model_hooks(pipe)
    comfy.model_management.soft_empty_cache()

    return KiwiEditContextHandle(
        pipeline_model_path=pipeline.model_path,
        context=detach_to_cpu(context),
        prompt=prompt,
    )


def build_noise(pipe, num_frames: int, height: int, width: int, seed: int, device, dtype):
    z_dim, spatial_factor, temporal_factor = extract_vae_shape_params(pipe)
    latent_length = (num_frames - 1) // temporal_factor + 1
    latent_h = height // spatial_factor
    latent_w = width // spatial_factor
    shape = (1, z_dim, latent_length, latent_h, latent_w)
    generator = torch.Generator("cpu").manual_seed(seed)
    noise = torch.randn(shape, generator=generator, device="cpu", dtype=torch.float32)
    return noise.to(device=device, dtype=dtype)


def run_generate_latents(
    pipeline: KiwiEditPipelineHandle,
    conditioning: KiwiEditConditioningHandle,
    context: KiwiEditContextHandle,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    sigma_shift: float,
    denoising_strength: float,
    unique_id: Optional[str],
) -> KiwiEditLatentsHandle:
    del guidance_scale

    comfy.model_management.throw_exception_if_processing_interrupted()
    ensure_handle_matches_pipeline(pipeline, conditioning, "conditioning")
    ensure_handle_matches_pipeline(pipeline, context, "context")

    pipe = pipeline.pipe
    device, runtime_dtype = get_runtime_device_dtype(pipeline)
    total_steps = int(num_inference_steps)

    move_non_stage_modules_to_cpu(pipe, keep_names={"transformer", "source_embedder", "ref_embedder"})
    move_stage_modules_to_device(
        pipe,
        {"transformer", "source_embedder", "ref_embedder"},
        device=device,
        dtype=runtime_dtype,
    )
    comfy.model_management.soft_empty_cache()

    sigmas, timesteps = pipe._setup_scheduler(
        num_inference_steps,
        denoising_strength=denoising_strength,
        shift=sigma_shift,
    )
    sigmas = sigmas.to(device)
    timesteps = timesteps.to(device)

    noise = build_noise(
        pipe,
        num_frames=conditioning.num_frames,
        height=conditioning.height,
        width=conditioning.width,
        seed=seed,
        device=device,
        dtype=runtime_dtype,
    )
    input_latents = move_value_to_device(conditioning.input_latents, device=device, dtype=runtime_dtype)
    vae_source_input = move_value_to_device(conditioning.vae_source_input, device=device, dtype=runtime_dtype)
    vae_ref_image = move_value_to_device(conditioning.vae_ref_image, device=device, dtype=runtime_dtype)
    context_value = move_value_to_device(context.context, device=device)

    if input_latents is not None:
        latents = pipe._scheduler_add_noise(input_latents, noise, sigmas, 0)
    else:
        latents = noise

    def progress_bar(iterable: Iterable):
        return ProgressWrapper(iterable, total_steps, unique_id)

    with torch.inference_mode():
        for step_idx, timestep_val in enumerate(progress_bar(timesteps)):
            timestep = timestep_val.unsqueeze(0).to(dtype=runtime_dtype, device=device)
            noise_pred = pipe._model_forward(
                latents=latents,
                timestep=timestep,
                context=context_value,
                vae_source_input=vae_source_input,
                vae_ref_image=vae_ref_image,
                sigmas=sigmas,
                timesteps_schedule=timesteps,
            )
            latents = pipe._scheduler_step(noise_pred, sigmas, step_idx, latents)

    del noise
    del input_latents
    del vae_source_input
    del vae_ref_image
    del context_value

    move_module(resolve_component(pipe, "transformer"), "cpu")
    move_module(resolve_component(pipe, "source_embedder"), "cpu")
    move_module(resolve_component(pipe, "ref_embedder"), "cpu")
    maybe_free_model_hooks(pipe)
    comfy.model_management.soft_empty_cache()

    return KiwiEditLatentsHandle(
        pipeline_model_path=pipeline.model_path,
        latents=detach_to_cpu(latents),
        audio=conditioning.audio,
        frame_rate=conditioning.frame_rate,
        metadata=conditioning.metadata,
    )


def decode_latents_to_video(
    pipeline: KiwiEditPipelineHandle,
    latents_handle: KiwiEditLatentsHandle,
    tiled: bool,
):
    comfy.model_management.throw_exception_if_processing_interrupted()
    ensure_handle_matches_pipeline(pipeline, latents_handle, "latents")

    pipe = pipeline.pipe
    device, runtime_dtype = get_runtime_device_dtype(pipeline)

    move_non_stage_modules_to_cpu(pipe, keep_names={"vae"})
    move_stage_modules_to_device(pipe, {"vae"}, device=device, dtype=runtime_dtype)
    configure_vae_tiling(pipe, tiled=tiled)
    comfy.model_management.soft_empty_cache()

    with torch.inference_mode():
        latents = latents_handle.latents.to(device=device, dtype=runtime_dtype)
        decoded = pipe.vae.decode(latents).sample
        output_frames = pipe._vae_output_to_video(decoded)
        del decoded
        del latents

    output_tensor = normalize_pipeline_output(output_frames)
    del output_frames
    if output_tensor.shape[0] == 0:
        raise ValueError("Kiwi-Edit VAE decode returned no output frames.")

    move_module(pipe.vae, "cpu")
    maybe_free_model_hooks(pipe)
    comfy.model_management.soft_empty_cache()

    return InputImpl.VideoFromComponents(
        Types.VideoComponents(
            images=output_tensor,
            audio=latents_handle.audio,
            frame_rate=latents_handle.frame_rate,
            metadata=latents_handle.metadata,
        )
    )
