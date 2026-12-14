"""Hy4-flash (hy_v4_flash) image and video preprocessing."""

import hashlib
import io
import json
import math
import os
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING, Annotated, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageFile
from pillow_heif import register_heif_opener
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
    WrapValidator,
    field_validator,
)
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tvF

if TYPE_CHECKING:
    from rtp_llm.config.py_config_modules import MMPreprocessConfig

try:
    from decord import VideoReader, cpu
except ModuleNotFoundError:
    VideoReader = cpu = None

try:
    import av
except ModuleNotFoundError:
    av = None

ImageFile.LOAD_TRUNCATED_IMAGES = True
register_heif_opener()


@dataclass(frozen=True)
class Hy4ProcessorConfig:
    """Frozen preprocessing contract; ``identity`` keys the embedding cache."""

    patch_size: int = 16
    merge_size: int = 2
    temporal_patch_size: int = 1

    image_min_pixels: int = 4096
    image_max_pixels: int = 4194304

    video_min_pixels: int = 16384
    video_max_pixels: int = 61440000
    video_fps: float = 2.0
    video_min_frames: int = 2
    video_max_frames: int = 2048
    video_max_image_pixels: int = 1024 * 1024

    image_mean: Tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: Tuple[float, ...] = (0.5, 0.5, 0.5)

    image_token_id: int = 120120
    video_token_id: int = 120124
    image_start_token_id: int = 120118
    image_end_token_id: int = 120119
    image_newline_token_id: int = 120121
    video_start_token_id: int = 120122
    video_end_token_id: int = 120123

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    @classmethod
    def from_model_config(
        cls, vision_config: Optional[dict], text_config: Optional[dict]
    ) -> "Hy4ProcessorConfig":
        vision, text = vision_config or {}, text_config or {}

        def _i(d: dict, k: str, default: int) -> int:
            v = d[k] if k in d else None
            return int(v) if v is not None else default

        return cls(
            patch_size=_i(vision, "patch_size", 16),
            merge_size=_i(vision, "spatial_merge_size", 2),
            temporal_patch_size=_i(vision, "temporal_patch_size", 1),
            **{
                f.name: _i(text, f.name, f.default)
                for f in fields(cls)
                if f.name.endswith("_token_id")
            },
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Optional[str],
        vision_config: Optional[dict],
        text_config: Optional[dict],
    ) -> "Hy4ProcessorConfig":
        base = cls.from_model_config(vision_config, text_config)
        if not ckpt_path:
            return base
        path = os.path.join(ckpt_path, "processor_config.json")
        if not os.path.isfile(path):
            return base
        with open(path, encoding="utf-8") as reader:
            parsed = _ProcessorConfigJsonSchema.model_validate(json.load(reader))
        img, vid = parsed.image_processor, parsed.video_processor
        overrides = {
            k: v
            for k, v in (
                ("image_min_pixels", img.min_pixels),
                ("image_max_pixels", img.max_pixels),
                ("image_mean", img.image_mean),
                ("image_std", img.image_std),
                ("video_min_pixels", vid.min_pixels),
                ("video_max_pixels", vid.max_pixels),
                ("video_fps", float(vid.fps) if vid.fps is not None else None),
                ("video_min_frames", vid.min_frames),
                ("video_max_frames", vid.max_frames),
                ("image_mean", vid.image_mean),
                ("image_std", vid.image_std),
            )
            if v is not None
        }
        return replace(base, **overrides)

    @property
    def identity(self) -> str:
        payload = asdict(self)
        payload["image_mean"] = list(self.image_mean)
        payload["image_std"] = list(self.image_std)
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _fallback_invalid_json_field(value, handler):
    try:
        return handler(value)
    except ValidationError:
        return None


_OptStrictInt = Annotated[
    Optional[StrictInt], WrapValidator(_fallback_invalid_json_field)
]
_OptStrictNum = Annotated[
    Optional[Union[StrictInt, StrictFloat]], WrapValidator(_fallback_invalid_json_field)
]
_OptMeanStd = Annotated[
    Optional[Tuple[float, float, float]], WrapValidator(_fallback_invalid_json_field)
]


class _ImageProcessorJsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    min_pixels: _OptStrictInt = None
    max_pixels: _OptStrictInt = None
    image_mean: _OptMeanStd = None
    image_std: _OptMeanStd = None


class _VideoProcessorJsonSchema(_ImageProcessorJsonSchema):
    fps: _OptStrictNum = None
    min_frames: _OptStrictInt = None
    max_frames: _OptStrictInt = None


class _ProcessorConfigJsonSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    image_processor: _ImageProcessorJsonSchema = Field(
        default_factory=_ImageProcessorJsonSchema
    )
    video_processor: _VideoProcessorJsonSchema = Field(
        default_factory=_VideoProcessorJsonSchema
    )

    @field_validator("image_processor", "video_processor", mode="before")
    @classmethod
    def _coerce_null_section(cls, value):
        return {} if value is None else value


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 4096,
    max_pixels: int = 4194304,
) -> Tuple[int, int]:
    if min(height, width, factor) <= 0 or min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError(
            "smart_resize requires positive dimensions/factor and "
            f"0 < min_pixels <= max_pixels (got height={height}, width={width}, "
            f"factor={factor}, min={min_pixels}, max={max_pixels})"
        )
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return h_bar, w_bar


def smart_resize_video(
    frame_height: int,
    frame_width: int,
    num_frames: int,
    *,
    factor: int,
    max_pixels: int,
    max_image_size: int,
) -> Tuple[int, int]:
    if (
        min(num_frames, frame_height, frame_width, factor, max_pixels, max_image_size)
        <= 0
    ):
        raise ValueError(
            "Video dimensions, resize factor, and pixel budgets must be positive."
        )
    if max(frame_height, frame_width) / min(frame_height, frame_width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(frame_height, frame_width) / min(frame_height, frame_width)}"
        )
    max_rows, max_cols = max(1, frame_height // factor), max(1, frame_width // factor)
    visual_budget = max_pixels // (factor * factor)
    for rows in range(max_rows, 0, -1):
        low_cols = 1 if rows == 1 else max(1, frame_width * rows // frame_height)
        high_cols = min(
            max_cols, max(1, -(-frame_width * (rows + 1) // frame_height) - 1)
        )
        budget_cols = (
            visual_budget // (num_frames * rows) - 1 if visual_budget > 0 else 0
        )
        cap_cols = max_image_size // (factor * factor * rows)
        cols = min(high_cols, budget_cols, cap_cols)
        if cols >= low_cols:
            return rows * factor, cols * factor
    return factor, factor


def get_image_grid(
    height: int, width: int, config: Hy4ProcessorConfig
) -> Tuple[int, int]:
    rh, rw = smart_resize(
        height,
        width,
        factor=config.factor,
        min_pixels=config.image_min_pixels,
        max_pixels=config.image_max_pixels,
    )
    return rh // config.patch_size, rw // config.patch_size


def num_frame_tokens(grid_h: int, grid_w: int, merge_size: int = 2) -> int:
    return (grid_h // merge_size) * (grid_w // merge_size + 1)


def num_media_tokens(grid_t: int, grid_h: int, grid_w: int, merge_size: int = 2) -> int:
    return grid_t * num_frame_tokens(grid_h, grid_w, merge_size)


def _resize_and_normalize(
    values: torch.Tensor, config: Hy4ProcessorConfig
) -> torch.Tensor:
    values = values.float().div_(255.0)
    mean = torch.tensor(config.image_mean, dtype=values.dtype).view(-1, 1, 1)
    std = torch.tensor(config.image_std, dtype=values.dtype).view(-1, 1, 1)
    return (values - mean) / std


def _decode_to_tensor(image: Image.Image) -> torch.Tensor:
    return (
        torch.from_numpy(np.asarray(image, dtype=np.uint8))
        .permute(2, 0, 1)
        .contiguous()
    )


def _resize_image(
    values: torch.Tensor, resized_height: int, resized_width: int
) -> torch.Tensor:
    return tvF.resize(
        values,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )


def preprocess_image(
    image: Image.Image,
    config: Hy4ProcessorConfig,
    *,
    min_pixels: int = -1,
    max_pixels: int = -1,
    target_height: int = -1,
    target_width: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    image = image.convert("RGB")
    height, width = (
        (target_height, target_width)
        if (target_height > 0 and target_width > 0)
        else (image.height, image.width)
    )
    min_p = config.image_min_pixels if min_pixels <= 0 else int(min_pixels)
    max_p = (
        config.image_max_pixels
        if max_pixels <= 0
        else min(int(max_pixels), int(config.image_max_pixels))
    )
    rh, rw = smart_resize(
        height,
        width,
        factor=config.factor,
        min_pixels=min(min_p, max_p),
        max_pixels=max_p,
    )
    values = _resize_image(_decode_to_tensor(image), rh, rw)
    if values.shape[-2:] != (rh, rw):
        raise RuntimeError(
            f"resize produced {tuple(values.shape[-2:])}, expected {(rh, rw)}"
        )
    values = _resize_and_normalize(values, config)
    patch, merge, tps = config.patch_size, config.merge_size, config.temporal_patch_size
    ch, rh, rw = values.shape
    gh, gw = rh // patch, rw // patch
    if gh < merge or gw < merge:
        raise ValueError(
            f"image grid {gh}x{gw} smaller than one merged patch {merge}x{merge}"
        )
    patches = (
        values.reshape(ch, gh // merge, merge, patch, gw // merge, merge, patch)
        .permute(1, 2, 4, 5, 0, 3, 6)
        .unsqueeze(5)
        .expand(-1, -1, -1, -1, -1, tps, -1, -1)
    )
    return (
        patches.reshape(gh * gw, ch * tps * patch * patch),
        torch.tensor([[1, gh, gw]], dtype=torch.long),
    )


def sample_frame_indices(
    total_frames: int,
    video_fps: float,
    config: Hy4ProcessorConfig,
    *,
    fps: float = -1.0,
    min_frames: int = -1,
    max_frames: int = -1,
) -> np.ndarray:
    target_fps = fps if fps > 0 else config.video_fps
    minimum = min_frames if min_frames > 0 else config.video_min_frames
    maximum = max_frames if max_frames > 0 else config.video_max_frames
    eff_fps = 24.0 if (video_fps is None or video_fps <= 0) else video_fps
    num_frames = min(
        max(int(total_frames / eff_fps * target_fps), minimum), maximum, total_frames
    )
    if num_frames < 1:
        raise ValueError(
            f"cannot sample a positive frame count from {total_frames} frames"
        )
    return np.linspace(0, total_frames - 1, num_frames).round().astype(int)


def load_video_bytes(
    data: io.BytesIO,
    config: Hy4ProcessorConfig,
    mm_preprocess_config: "Optional[MMPreprocessConfig]" = None,
) -> torch.Tensor:
    data.seek(0)
    c = mm_preprocess_config
    target_fps = float(c.fps) if (c is not None and c.fps is not None) else -1.0
    min_frames = (
        int(c.min_frames) if (c is not None and c.min_frames is not None) else -1
    )
    max_frames = (
        int(c.max_frames) if (c is not None and c.max_frames is not None) else -1
    )

    def _sample(total: int, vfps: float) -> np.ndarray:
        return sample_frame_indices(
            total,
            vfps,
            config,
            fps=target_fps,
            min_frames=min_frames,
            max_frames=max_frames,
        )

    if VideoReader is not None:
        reader = VideoReader(data, ctx=cpu(0), num_threads=1)
        try:
            vfps = reader.get_avg_fps()
            indices = _sample(len(reader), float(vfps) if vfps else 0.0)
            frames = reader.get_batch(indices).asnumpy()
        finally:
            del reader
    elif av is not None:
        with av.open(data) as container:
            if not container.streams.video:
                raise ValueError("video container has no video stream")
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.base_rate
            vfps = float(rate) if rate else 0.0
            try:
                stream_frames = int(stream.frames or 0)
            except AttributeError:
                stream_frames = 0
            total = stream_frames
            if total <= 0:
                total = sum(1 for _ in container.decode(video=0))
                data.seek(0)
            if total <= 0:
                raise ValueError("video container has no decodable frames")
            idx_list = [int(i) for i in _sample(total, vfps).tolist()]
            target_set, max_idx = set(idx_list), max(idx_list)
            sampled: Dict[int, np.ndarray] = {}

            def _collect(src) -> None:
                for idx, frame in enumerate(src.decode(video=0)):
                    if idx in target_set:
                        sampled[idx] = frame.to_ndarray(format="rgb24")
                    if idx >= max_idx:
                        break

            if stream_frames <= 0:
                with av.open(data) as reopen:
                    _collect(reopen)
            else:
                _collect(container)
                if len(sampled) < len(target_set):
                    data.seek(0)
                    with av.open(data) as probe:
                        actual = sum(1 for _ in probe.decode(video=0))
                    if actual <= 0:
                        raise ValueError("video container has no decodable frames")
                    idx_list = [int(i) for i in _sample(actual, vfps).tolist()]
                    target_set, max_idx = set(idx_list), max(idx_list)
                    sampled.clear()
                    data.seek(0)
                    with av.open(data) as retry:
                        _collect(retry)
            frames = np.stack([sampled[i] for i in idx_list], axis=0)
    else:
        raise ImportError(
            "decord or av is required for Hy4-flash video processing. "
            "Install one of them with `pip install decord` or `pip install av`."
        )
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def preprocess_video(
    frames: torch.Tensor, config: Hy4ProcessorConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_frames, ch, height, width = frames.shape
    rh, rw = smart_resize_video(
        height,
        width,
        num_frames,
        factor=config.factor,
        max_pixels=config.video_max_pixels,
        max_image_size=config.video_max_image_pixels,
    )
    values = _resize_and_normalize(_resize_image(frames, rh, rw), config)
    patch, merge, tps = config.patch_size, config.merge_size, config.temporal_patch_size
    num_frames, ch, rh, rw = values.shape
    if tps != 1:
        pad = -num_frames % tps
        if pad:
            values = torch.cat((values, values[-1:].expand(pad, -1, -1, -1)), dim=0)
            num_frames += pad
    gt, gh, gw = num_frames // tps, rh // patch, rw // patch
    if gh < merge or gw < merge:
        raise ValueError(
            f"video grid {gh}x{gw} smaller than one merged patch {merge}x{merge}"
        )
    patches = values.reshape(
        gt, tps, ch, gh // merge, merge, patch, gw // merge, merge, patch
    ).permute(0, 3, 4, 6, 7, 2, 1, 5, 8)
    return (
        patches.reshape(gt * gh * gw, ch * tps * patch * patch),
        torch.tensor([[gt, gh, gw]], dtype=torch.long),
    )
