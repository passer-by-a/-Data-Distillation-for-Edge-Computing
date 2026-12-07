"""代表特征量化: 非对称 uint8 / fp16 / fp32"""
import numpy as np
import torch


class Quantizer:
    def __init__(self, mode="fp32"):
        self.mode = mode
        self.scale = None
        self.zero_point = None
        self.vmin = None
        self.vmax = None
        self.calib_n = 0

    def fit(self, x):
        x = x.detach().float()
        self.calib_n = x.numel()
        if self.mode == "int8":
            self.vmin, self.vmax = float(x.min()), float(x.max())
            self.scale = max((self.vmax - self.vmin) / 255.0, 1e-8)
            self.zero_point = int(round(-self.vmin / self.scale))
        return self

    def quantize(self, x):
        x = x.detach().float()
        if self.mode == "fp32":
            return x
        if self.mode == "fp16":
            return x.half()
        q = torch.round(x / self.scale) + self.zero_point
        return q.clamp(0, 255).to(torch.uint8)

    def dequantize(self, q):
        if self.mode in ("fp32", "fp16"):
            return q.float()
        return (q.float() - self.zero_point) * self.scale

    def bits(self):
        return {"fp32": 32, "fp16": 16, "int8": 8}[self.mode]

    def meta(self):
        return {"mode": self.mode,
                "scheme": "asymmetric_uint8" if self.mode == "int8" else self.mode,
                "scale": self.scale, "zero_point": self.zero_point,
                "vmin": self.vmin, "vmax": self.vmax,
                "calib_numel": self.calib_n,
                "calibration": "distilled train representatives only"}


def encode_features(features, mode="int8"):
    """返回可序列化数组与量化元数据"""
    f = torch.as_tensor(features).float().cpu()
    q = Quantizer(mode).fit(f)
    data = q.quantize(f)
    if mode == "int8":
        arr = data.numpy().astype(np.uint8)
    elif mode == "fp16":
        arr = data.numpy().astype(np.float16)
    else:
        arr = data.numpy().astype(np.float32)
    return arr, q.meta()


def decode_features(data, meta):
    """量化数组 → float32 特征"""
    mode = meta["mode"]
    q = Quantizer(mode)
    if mode == "int8":
        q.scale = float(meta["scale"])
        q.zero_point = int(meta["zero_point"])
        x = torch.from_numpy(np.asarray(data).astype(np.uint8))
        return q.dequantize(x).float()
    if mode == "fp16":
        return torch.from_numpy(np.asarray(data).astype(np.float16)).float()
    return torch.from_numpy(np.asarray(data).astype(np.float32)).float()


def roundtrip_error(features, mode="int8"):
    arr, meta = encode_features(features, mode)
    rec = decode_features(arr, meta)
    f = torch.as_tensor(features).float().cpu()
    return {"mse": float((rec - f).pow(2).mean()),
            "max_abs": float((rec - f).abs().max()),
            "bits": {"int8": 8, "fp16": 16, "fp32": 32}[mode]}
