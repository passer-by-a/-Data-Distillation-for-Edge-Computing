"""模型包。

包含边缘端/在线 VAE、特征协议、跨版本特征对齐与图像直传协议。
"""
from .edge_vae import EdgeDecoder, EdgeEncoder, EdgeVAE, ResBlock
from .feature_alignment import (FeatureAlignment, estimate_feature_alignment,
                                identity_alignment)
from .online_vae import (FeatureProtocol, FrozenEncoder, build_vae, encode_features,
                         encode_mu, evaluate_vae, online_vae_update,
                         snapshot_encoder, to_float, train_initial_vae, vae_losses)
from .raw_protocol import RawFeatureProtocol

__all__ = [
    "EdgeVAE",
    "EdgeEncoder",
    "EdgeDecoder",
    "ResBlock",
    "build_vae",
    "FeatureProtocol",
    "FrozenEncoder",
    "snapshot_encoder",
    "encode_mu",
    "encode_features",
    "to_float",
    "vae_losses",
    "train_initial_vae",
    "online_vae_update",
    "evaluate_vae",
    "FeatureAlignment",
    "identity_alignment",
    "estimate_feature_alignment",
    "RawFeatureProtocol",
]
