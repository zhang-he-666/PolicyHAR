"""
特征注册表
定义所有可计算的特征及其元数据
"""
from typing import Dict, List, Callable, Any
from dataclasses import dataclass
from enum import Enum


class FeatureFamily(Enum):
    """特征族"""
    TIME_DOMAIN = "time_domain"
    FREQUENCY_DOMAIN = "frequency_domain"
    TEMPORAL_STRUCTURE = "temporal_structure"
    CROSS_CHANNEL = "cross_channel"


@dataclass
class FeatureSpec:
    """特征规范"""
    feature_id: str
    family: FeatureFamily
    description: str
    unit: str
    input_channels: List[str]
    min_samples: int
    compute_fn: Callable
    version: str = "v1.0"
    invalid_conditions: List[str] = None

    def __post_init__(self):
        if self.invalid_conditions is None:
            self.invalid_conditions = []


FEATURE_REGISTRY: Dict[str, FeatureSpec] = {}


def register_feature(spec: FeatureSpec):
    FEATURE_REGISTRY[spec.feature_id] = spec
    return spec


TIME_DOMAIN_FEATURES = [
    {
        "feature_id": "acc_mag.rms.raw",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "加速度模长的均方根",
        "unit": "m/s²",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 2,
        "invalid_conditions": ["任一通道全为 NaN"]
    },
    {
        "feature_id": "acc_mag.mean.raw",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "加速度模长的均值",
        "unit": "m/s²",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 1,
        "invalid_conditions": []
    },
    {
        "feature_id": "acc_mag.std.raw",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "加速度模长的标准差",
        "unit": "m/s²",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 2,
        "invalid_conditions": []
    },
    {
        "feature_id": "acc_x.mean",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "X轴加速度均值",
        "unit": "m/s²",
        "input_channels": ["acc_x"],
        "min_samples": 1,
        "invalid_conditions": []
    },
    {
        "feature_id": "acc_y.mean",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "Y轴加速度均值",
        "unit": "m/s²",
        "input_channels": ["acc_y"],
        "min_samples": 1,
        "invalid_conditions": []
    },
    {
        "feature_id": "acc_z.mean",
        "family": FeatureFamily.TIME_DOMAIN,
        "description": "Z轴加速度均值",
        "unit": "m/s²",
        "input_channels": ["acc_z"],
        "min_samples": 1,
        "invalid_conditions": []
    },
]


FREQUENCY_FEATURES = [
    {
        "feature_id": "acc_mag.peak_hz",
        "family": FeatureFamily.FREQUENCY_DOMAIN,
        "description": "去直流后功率最大的非零频率",
        "unit": "Hz",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 4,
        "invalid_conditions": ["能量过低时峰不稳定", "常数信号无主频"]
    },
    {
        "feature_id": "acc_mag.spectral_entropy",
        "family": FeatureFamily.FREQUENCY_DOMAIN,
        "description": "功率谱的归一化熵",
        "unit": "dimensionless",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 4,
        "invalid_conditions": ["全零信号"]
    },
]


TEMPORAL_FEATURES = [
    {
        "feature_id": "acc_mag.autocorr_peak_lag",
        "family": FeatureFamily.TEMPORAL_STRUCTURE,
        "description": "自相关第一个峰的时延",
        "unit": "s",
        "input_channels": ["acc_x", "acc_y", "acc_z"],
        "min_samples": 10,
        "invalid_conditions": ["无明显周期", "信号过短"]
    },
]


GYRO_FEATURES = [
    {"feature_id": "gyro_mag.rms.raw", "family": FeatureFamily.TIME_DOMAIN, "description": "角速度模长的均方根", "unit": "rad/s", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 2, "invalid_conditions": ["任一通道全为 NaN"]},
    {"feature_id": "gyro_mag.mean.raw", "family": FeatureFamily.TIME_DOMAIN, "description": "角速度模长的均值", "unit": "rad/s", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 1, "invalid_conditions": []},
    {"feature_id": "gyro_mag.std.raw", "family": FeatureFamily.TIME_DOMAIN, "description": "角速度模长的标准差", "unit": "rad/s", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 2, "invalid_conditions": []},
    {"feature_id": "gyro_mag.peak_hz", "family": FeatureFamily.FREQUENCY_DOMAIN, "description": "角速度模长去直流后功率最大的非零频率", "unit": "Hz", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 4, "invalid_conditions": ["能量过低时峰不稳定", "常数信号无主频"]},
    {"feature_id": "gyro_mag.spectral_entropy", "family": FeatureFamily.FREQUENCY_DOMAIN, "description": "角速度模长功率谱的归一化熵", "unit": "dimensionless", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 4, "invalid_conditions": ["全零信号"]},
    {"feature_id": "gyro_mag.autocorr_peak_lag", "family": FeatureFamily.TEMPORAL_STRUCTURE, "description": "角速度模长自相关第一个峰的时延", "unit": "s", "input_channels": ["gyro_x", "gyro_y", "gyro_z"], "min_samples": 10, "invalid_conditions": ["无明显周期", "信号过短"]},
]


def build_registry():
    """构建完整注册表"""
    all_specs = TIME_DOMAIN_FEATURES + FREQUENCY_FEATURES + TEMPORAL_FEATURES + GYRO_FEATURES

    for spec_dict in all_specs:
        spec = FeatureSpec(
            feature_id=spec_dict["feature_id"],
            family=spec_dict["family"],
            description=spec_dict["description"],
            unit=spec_dict["unit"],
            input_channels=spec_dict["input_channels"],
            min_samples=spec_dict["min_samples"],
            compute_fn=None,
            invalid_conditions=spec_dict.get("invalid_conditions", [])
        )
        register_feature(spec)

    from .extended import register_extended
    register_extended(FEATURE_REGISTRY, register_feature, FeatureSpec, FeatureFamily)
