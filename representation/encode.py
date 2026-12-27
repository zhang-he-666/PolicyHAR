'''Frozen Mantis-8M encoder with fixed revision, input length, channel order, and pooling.'''
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ENCODER_ID = 'paris-noah/Mantis-8M'
ENCODER_REVISION = 'bc7d5ab40c02133386a28e2c127f35c17c86901d'
MODEL_LEN = 512
HIDDEN = 256
CHANNEL_ORDER = ('acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z')
POOLING = 'per_channel_concat'
INPUT_TRANSFORM = 'linear_interp_to_512+per_window_channel_zscore'

_TRAINER = None


def encoder_device():
    requested = os.environ.get("HAR_ENCODER_DEVICE","auto")
    if requested not in ("auto","cpu","cuda"):
        raise ValueError("HAR_ENCODER_DEVICE must be auto, cpu or cuda")
    if requested == "cpu":
        return "cpu"
    compatible = False
    if torch.cuda.is_available():
        try:
            torch.ones(1,device="cuda").sum().item()
            compatible = True
        except RuntimeError:
            compatible = False
    if compatible:
        return "cuda"
    if requested == "cuda":
        raise RuntimeError("requested CUDA device is unsupported by this PyTorch build")
    return "cpu"


def encoder_meta(order=CHANNEL_ORDER):
    return dict(encoder_id=ENCODER_ID, revision=ENCODER_REVISION,
                model_len=MODEL_LEN, hidden=HIDDEN, channels=list(order),
                pooling=POOLING, input_transform=INPUT_TRANSFORM,
                dim=len(order) * HIDDEN)


def _check_revision():
    ref = (Path.home() / '.cache/huggingface/hub/models--paris-noah--Mantis-8M/refs/main')
    got = ref.read_text().strip() if ref.exists() else None
    if got != ENCODER_REVISION:
        raise RuntimeError(f'Mantis revision mismatch: {got} != {ENCODER_REVISION}')


def _trainer():
    global _TRAINER
    if _TRAINER is None:
        _check_revision()
        from mantis.architecture import Mantis8M
        from mantis.trainer import MantisTrainer
        dev = encoder_device()
        net = Mantis8M.from_pretrained(ENCODER_ID,revision=ENCODER_REVISION,local_files_only=True,
                                      device=dev,map_location="cpu").to(dev)
        net.eval().requires_grad_(False)
        _TRAINER = MantisTrainer(device=dev, network=net)
    return _TRAINER


def prepare_windows(windows, channels, order=CHANNEL_ORDER):
    '''[N,T,C] -> [N,len(order),512]；缺通道直接报错，由调用方改查相容分区。'''
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError('expected [batch, time, channel] array')
    channels = list(channels)
    missing = [c for c in order if c not in channels]
    if missing:
        raise ValueError(f'missing channels: {missing}')
    x = x[:, :, [channels.index(c) for c in order]]
    if not np.isfinite(x).all():
        raise ValueError('non-finite values in window')
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 2, 1)
    t = F.interpolate(t, size=MODEL_LEN, mode='linear', align_corners=False)
    mu = t.mean(dim=-1, keepdim=True)
    sd = t.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return ((t - mu) / sd).numpy().astype(np.float32)


def encode_windows(windows, channels, order=CHANNEL_ORDER, batch_size=256):
    '''冻结编码：返回 float32 [N, len(order)*HIDDEN]（未做 L2 归一化，入库时由 unit_rows 处理）。'''
    x = prepare_windows(windows, channels, order)
    with torch.inference_mode():
        z = _trainer().transform(x, batch_size=batch_size)
    if z.shape != (len(x), len(order) * HIDDEN) or not np.isfinite(z).all():
        raise RuntimeError(f'bad embedding: {z.shape}')
    return z.astype(np.float32)
