from __future__ import annotations

import base64
import io
import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Tuple

import cv2
import faiss
import numpy as np
from PIL import Image
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

from .common.backbones import Backbone
from .common.embedding import generate_embedding_features
from .common.image_processing import (
    ForwardHook,
    LastLayerToExtractReachedException,
    PatchMaker,
)
from .data.transforms import INV_Normalize, Transform
from .learning.model import Distribution_Model

from ..base import AnomalyDetector, DetectionResult


def _ensure_namespace(obj: Any) -> SimpleNamespace:
    """
    Lightning checkpoints may serialize argparse Namespace either as a dict or Namespace.
    """

    if isinstance(obj, (SimpleNamespace, argparse.Namespace)):
        return obj
    if isinstance(obj, dict):
        return SimpleNamespace(**obj)
    raise TypeError(f"Unsupported args type in checkpoint: {type(obj)}")


def _calc_prob_embedding(distances: np.ndarray, gamma: float) -> np.ndarray:
    return gamma * np.exp(-gamma * distances)


def _encode_png(image: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Failed to encode image as PNG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


class PNIDetector(AnomalyDetector):
    """
    Inference-only implementation of the PNI anomaly detector.
    """

    def __init__(
        self,
        *,
        model_id: str,
        display_name: str,
        checkpoint_path,
        embedding_dir,
        device: str | None = None,
        extra: Dict[str, Any] | None = None,
    ):
        self.model_id = model_id
        self.display_name = display_name
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.embedding_dir = Path(embedding_dir) if embedding_dir else None
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.extra = extra or {}
        
        # Score normalization settings
        self.score_normalize = self.extra.get("score_normalize", False)
        self.score_min = self.extra.get("score_min", 0.0)
        self.score_max = self.extra.get("score_max", 1.0)

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        args = _ensure_namespace(ckpt["args"])

        # Override paths with runtime configuration
        args.embedding_dir_path = str(self.embedding_dir)

        self.args = args
        self._setup_backbone()
        self.patch_maker = PatchMaker(args.patchsize, stride=1)
        self.transform = Transform(args.resize, args.imagesize)
        self.inv_normalize = INV_Normalize()

        self.dist_model = self._load_distribution_model(ckpt["model"])
        self._load_faiss_indices()
        self._load_coordinate_models()

        # Pre-compute FAISS distances for distribution mapping
        emb_recon = self.embedding_coreset_index.reconstruct_n(0, self.embedding_coreset_index.ntotal)
        _, emb_to_dist = self.dist_coreset_index.search(emb_recon, k=1)
        self.emb_to_dist = emb_to_dist.astype(np.int32)

    def _setup_backbone(self):
        self.backbone = Backbone(self.args.backbone)
        self.backbone.to(self.device)
        self.backbone.eval()

        if not hasattr(self.backbone, "hook_handles"):
            self.backbone.hook_handles = []
        for handle in self.backbone.hook_handles:
            handle.remove()

        self.outputs: Dict[str, torch.Tensor] = {}
        for extract_layer in self.args.layer_index:
            hook = ForwardHook(self.outputs, extract_layer, self.args.layer_index[-1])
            module = self._get_module(extract_layer)
            if isinstance(module, torch.nn.Sequential):
                handle = module[-1].register_forward_hook(hook)
            else:
                handle = module.register_forward_hook(hook)
            self.backbone.hook_handles.append(handle)

    def _get_module(self, layer_name: str):
        module = self.backbone
        for part in layer_name.split("."):
            mod = module.__dict__["_modules"]
            if part in mod:
                module = mod[part]
            elif part.isdigit() and hasattr(module, "__getitem__"):
                module = module[int(part)]
            else:
                module = getattr(module, part)
        return module

    def _load_distribution_model(self, state_dict: Dict[str, torch.Tensor]) -> torch.nn.Module:
        input_dim = state_dict["first_layer.0.weight"].shape[1]
        output_dim = state_dict["last_layer.0.weight"].shape[0]
        model = Distribution_Model(self.args, input_dim, output_dim)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        return model

    def _load_faiss_indices(self):
        emb_percent = int(self.args.subsampling_percentage * 100)
        embedding_path = self.embedding_dir

        self.dist_coreset_index = faiss.read_index(str(embedding_path / f"dist_coreset_index_{self.args.dist_coreset_size}.faiss"))
        self.embedding_coreset_index = faiss.read_index(str(embedding_path / f"embedding_coreset_index_{emb_percent}.faiss"))
        self.embedding_coreset_with_edge_index = faiss.read_index(str(embedding_path / f"embedding_coreset_index_{emb_percent}_with_edge.faiss"))

        self.dist_coreset_index_cpu = self.dist_coreset_index
        self.embedding_coreset_index_cpu = self.embedding_coreset_index
        self.embedding_coreset_with_edge_index_cpu = self.embedding_coreset_with_edge_index

    def _load_coordinate_models(self):
        emb_percent = int(self.args.subsampling_percentage * 100)
        self.coor_dist_model = np.load(self.embedding_dir / f"coor_model_sp{emb_percent}.npy")
        self.coor_dist_model_with_edge = np.load(self.embedding_dir / f"coor_model_sp{emb_percent}_with_edge.npy")

    def _forward_backbone(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.outputs.clear()
        with torch.no_grad():
            try:
                _ = self.backbone(x)
            except LastLayerToExtractReachedException:
                pass
        return self.outputs

    def _make_neighbors(self, embedding_test: np.ndarray, ref_shape: Tuple[int, int]) -> np.ndarray:
        W, H = ref_shape
        pad = self.args.dist_padding
        embedding_pad = np.pad(embedding_test.reshape(W, H, -1), ((pad,), (pad,), (0,)), "constant")
        neighbors = np.zeros((W, H, embedding_pad.shape[2] * ((2 * pad + 1) ** 2 - 1)), dtype=np.float32)
        for i in range(W):
            for j in range(H):
                window = embedding_pad[i : i + 2 * pad + 1, j : j + 2 * pad + 1].reshape(-1)
                mid_idx = ((2 * pad + 1) ** 2 + 1) // 2
                neighbors[i, j] = np.concatenate(
                    (window[: embedding_pad.shape[2] * mid_idx], window[embedding_pad.shape[2] * (mid_idx + 1) :])
                )
        return neighbors.reshape(-1, neighbors.shape[-1])

    def _postprocess_map(self, amap: np.ndarray, pad_edges: bool = True, target_size: Tuple[int, int] = None) -> np.ndarray:
        if pad_edges:
            pad = self.args.dist_padding
            amap = np.pad(amap, pad, mode="edge")
        if target_size is None:
            target_size = (self.args.imagesize, self.args.imagesize)
        amap = cv2.resize(amap, target_size)
        return gaussian_filter(amap, sigma=self.args.blursigma)

    def _generate_overlay(self, original_image: np.ndarray, amap: np.ndarray) -> str:
        # Resize heatmap to match original image size
        target_size = (original_image.shape[1], original_image.shape[0])  # width, height
        amap_resized = cv2.resize(amap, target_size)
        
        norm_map = amap_resized.clip(min=0)
        if norm_map.max() > 0:
            norm_map = norm_map / norm_map.max()
        heatmap = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_image, 0.5, heatmap, 0.5, 0)
        return _encode_png(overlay)

    def _calc_anomaly_pxl(self, dist_matrix: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
        sorted_matrix = -np.sort(-dist_matrix, axis=1)
        return -np.log(sorted_matrix[:, 0] + epsilon)

    def _invert_nb_threshold(self, softmax_nb_mask: np.ndarray, dist_indices: np.ndarray) -> np.ndarray:
        num_pixels = softmax_nb_mask.shape[0]
        emb_total = self.embedding_coreset_index_cpu.ntotal
        inverse = np.zeros((num_pixels, emb_total), dtype=bool)
        emb_to_dist = self.emb_to_dist[:, 0]

        for j in range(softmax_nb_mask.shape[1]):
            emb_idx = np.where(emb_to_dist == j)[0]
            if emb_idx.size == 0:
                continue
            true_pixels = np.where(softmax_nb_mask[np.arange(num_pixels), dist_indices[:, j]])[0]
            if true_pixels.size == 0:
                continue
            inverse[true_pixels[:, None], emb_idx] = True

        if emb_total > 0:
            inverse[:, -1] = True
        return inverse

    def _invert_coor_threshold(self, softmax_coor_mask: np.ndarray, embed_indices: np.ndarray) -> np.ndarray:
        num_pixels, emb_total = embed_indices.shape
        inverse = np.zeros((num_pixels, emb_total), dtype=bool)
        rows = np.arange(num_pixels)
        for k in range(emb_total):
            inverse[:, k] = softmax_coor_mask[rows, embed_indices[:, k]]
        if emb_total > 0:
            inverse[:, -1] = True
        return inverse

    def _heatmap_png(self, amap: np.ndarray) -> str:
        normalized = self._to_uint8(amap)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        return _encode_png(colored)

    def _to_uint8(self, amap: np.ndarray) -> np.ndarray:
        amap = amap.clip(min=0)
        max_val = float(amap.max())
        if max_val <= 0:
            return np.zeros_like(amap, dtype=np.uint8)
        return np.clip(amap / max_val * 255.0, 0, 255).astype(np.uint8)

    @torch.inference_mode()
    def predict(self, image_bytes: bytes) -> DetectionResult:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        # Save original image size
        original_size = pil_image.size  # (width, height)
        original_image = np.array(pil_image)
        original_image_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
        
        x = self.transform(pil_image).unsqueeze(0).to(self.device)
        features = self._forward_backbone(x)
        features, ref_shape = generate_embedding_features(self.args, features, self.patch_maker)
        embedding_test = features.detach().cpu().numpy()

        neighbors = self._make_neighbors(embedding_test, ref_shape)
        neighbors_tensor = torch.from_numpy(neighbors).to(self.device, dtype=torch.float32)

        # PatchCore baseline
        emb_dist, _ = self.embedding_coreset_with_edge_index_cpu.search(embedding_test, k=self.args.anomaly_nn)
        emb_dist = np.sqrt(emb_dist)
        max_idx = int(np.argmax(emb_dist[:, 0]))
        max_score = float(emb_dist[max_idx, 0])
        if self.args.anomaly_nn == 1:
            weights = 1.0
        else:
            weights = 1.0 - np.exp(max_score) / np.sum(np.exp(emb_dist[max_idx]))
        image_score_patchcore = weights * max_score
        anomaly_map_patchcore = emb_dist[:, 0].reshape(ref_shape)

        # Distribution model inference
        logits = self.dist_model(neighbors_tensor).cpu()
        softmax_nb = F.softmax(logits / self.args.softmax_temperature_alpha, dim=-1).numpy()
        nb_threshold = self.args.softmax_nb_gamma / self.dist_coreset_index_cpu.ntotal
        softmax_nb_thres = softmax_nb > nb_threshold

        dist_distances, dist_indices = self.dist_coreset_index_cpu.search(
            embedding_test, k=self.dist_coreset_index_cpu.ntotal
        )
        dist_indices = dist_indices.astype(np.int32)

        embedding_distances, embedding_indices = self.embedding_coreset_index_cpu.search(
            embedding_test, k=self.embedding_coreset_index_cpu.ntotal
        )
        embedding_indices = embedding_indices.astype(np.int32)
        embedding_distances = np.sqrt(embedding_distances)
        embed_prob = _calc_prob_embedding(embedding_distances, self.args.prob_gamma)

        embedding_distances_edge, embedding_indices_edge = self.embedding_coreset_with_edge_index_cpu.search(
            embedding_test, k=self.embedding_coreset_with_edge_index_cpu.ntotal
        )
        embedding_indices_edge = embedding_indices_edge.astype(np.int32)
        embedding_distances_edge = np.sqrt(embedding_distances_edge)
        embed_prob_edge = _calc_prob_embedding(embedding_distances_edge, self.args.prob_gamma)

        softmax_coor = self.coor_dist_model
        softmax_coor_thres = softmax_coor > (
            self.args.softmax_coor_gamma / self.embedding_coreset_index_cpu.ntotal
        )
        softmax_coor_with_edge = self.coor_dist_model_with_edge
        softmax_coor_thres_with_edge = softmax_coor_with_edge > (
            self.args.softmax_coor_gamma / self.embedding_coreset_with_edge_index_cpu.ntotal
        )

        softmax_nb_inverse = self._invert_nb_threshold(softmax_nb_thres, dist_indices)
        softmax_coor_inverse = self._invert_coor_threshold(softmax_coor_thres, embedding_indices)
        softmax_coor_edge_inverse = self._invert_coor_threshold(
            softmax_coor_thres_with_edge, embedding_indices_edge
        )

        anomaly_pxl_nb = self._calc_anomaly_pxl(embed_prob * softmax_nb_inverse)
        anomaly_pxl_coor = self._calc_anomaly_pxl(embed_prob * softmax_coor_inverse)
        anomaly_pxl_coor_edge = self._calc_anomaly_pxl(embed_prob_edge * softmax_coor_edge_inverse)
        anomaly_pxl_nb_coor = (anomaly_pxl_nb + anomaly_pxl_coor) / 2.0

        patch_padding = (self.args.patchsize - 1) // 2
        pad_width = ((patch_padding,), (patch_padding,))

        anomaly_map_nb = anomaly_pxl_nb.reshape(ref_shape)
        anomaly_map_nb = anomaly_map_nb[patch_padding : anomaly_map_nb.shape[0] - patch_padding,
                                        patch_padding : anomaly_map_nb.shape[1] - patch_padding]
        image_score_nb = float(anomaly_map_nb.max())
        anomaly_map_nb = np.pad(anomaly_map_nb, pad_width, mode="edge")

        anomaly_map_coor = anomaly_pxl_coor_edge.reshape(ref_shape)
        image_score_coor = float(anomaly_map_coor.max())

        anomaly_map_nb_coor = anomaly_pxl_nb_coor.reshape(ref_shape)
        anomaly_map_nb_coor = anomaly_map_nb_coor[
            patch_padding : anomaly_map_nb_coor.shape[0] - patch_padding,
            patch_padding : anomaly_map_nb_coor.shape[1] - patch_padding,
        ]
        image_score_nb_coor = float(anomaly_map_nb_coor.max())
        anomaly_map_nb_coor = np.pad(anomaly_map_nb_coor, pad_width, mode="edge")

        amap_nb = self._postprocess_map(anomaly_map_nb, pad_edges=True, target_size=original_size)
        amap_coor = self._postprocess_map(anomaly_map_coor, pad_edges=False, target_size=original_size)
        amap_patchcore = self._postprocess_map(anomaly_map_patchcore, pad_edges=False, target_size=original_size)
        amap_nb_coor = self._postprocess_map(anomaly_map_nb_coor, pad_edges=True, target_size=original_size)

        overlay = self._generate_overlay(original_image_bgr, amap_nb_coor)
        
        # Apply score normalization if configured
        scores_raw = {
            "image_patchcore": float(image_score_patchcore),
            "image_nb": image_score_nb,
            "image_coor": image_score_coor,
            "image_combined": image_score_nb_coor,
        }
        
        if self.score_normalize:
            scores = self._normalize_scores(scores_raw)
        else:
            scores = scores_raw

        return DetectionResult(
            model_id=self.model_id,
            display_name=self.display_name,
            scores=scores,
            heatmaps={
                "patchcore": self._heatmap_png(amap_patchcore),
                "nb": self._heatmap_png(amap_nb),
                "coor": self._heatmap_png(amap_coor),
                "combined": self._heatmap_png(amap_nb_coor),
            },
            overlay=overlay,
        )
    
    def _normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Normalize scores to [0, 1] range using min-max normalization."""
        normalized = {}
        for key, value in scores.items():
            # Clamp to configured range then normalize to [0, 1]
            clamped = max(self.score_min, min(self.score_max, value))
            normalized[key] = (clamped - self.score_min) / (self.score_max - self.score_min)
        return normalized
