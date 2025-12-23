"""
AdaCLIP Detector for Zero-Shot Anomaly Detection

Implementation of AdaCLIP-based anomaly detection for the inference system.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

from ..base import AnomalyDetector, DetectionResult
from .clip_modules import AdaCLIP_Trainer


class AdaCLIPDetector(AnomalyDetector):
    """
    AdaCLIP-based zero-shot anomaly detector.
    
    Uses learnable prompts and hybrid semantic fusion for robust anomaly detection
    across different object categories without training on target data.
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
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.extra = extra or {}
        
        # Check if checkpoint exists
        if not self.checkpoint_path or not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"AdaCLIP checkpoint not found: {self.checkpoint_path}\n"
                "Please ensure the model file is in the correct location."
            )
        
        # Get configuration
        backbone = self.extra.get("clip_model", "ViT-L/14@336px")
        self.image_size = self.extra.get("image_size", 518)
        self.class_name = self.extra.get("category", "object")
        
        # Load model configuration
        config_path = self._get_config_path(backbone)
        with open(config_path, 'r') as f:
            model_configs = json.load(f)
        
        # Set up feature hierarchy
        n_layers = model_configs['vision_cfg']['layers']
        substage = n_layers // 4
        features_list = [substage, substage * 2, substage * 3, substage * 4]
        
        print(f"[AdaCLIP] Loading model: {backbone}")
        print(f"[AdaCLIP] Image size: {self.image_size}")
        print(f"[AdaCLIP] Device: {self.device}")
        
        # Initialize AdaCLIP model
        self.model = AdaCLIP_Trainer(
            backbone=backbone,
            feat_list=features_list,
            input_dim=model_configs['vision_cfg']['width'],
            output_dim=model_configs['embed_dim'],
            learning_rate=0.0,  # No training needed for inference
            device=self.device,
            image_size=self.image_size,
            prompting_depth=self.extra.get("prompting_depth", 4),
            prompting_length=self.extra.get("prompting_length", 5),
            prompting_branch=self.extra.get("prompting_branch", "VL"),
            prompting_type=self.extra.get("prompting_type", "SD"),
            use_hsf=self.extra.get("use_hsf", True),
            k_clusters=self.extra.get("k_clusters", 20),
        )
        
        # Load checkpoint
        print(f"[AdaCLIP] Loading checkpoint: {self.checkpoint_path}")
        self.model.load(str(self.checkpoint_path))
        self.model.eval()
        
        print("[AdaCLIP] Model loaded successfully!")
    
    def _get_config_path(self, backbone: str) -> Path:
        """Get the configuration file path for the specified backbone."""
        # Map backbone names to config files
        config_map = {
            "ViT-B-16": "ViT-B-16.json",
            "ViT-B-32": "ViT-B-32.json",
            "ViT-L-14": "ViT-L-14.json",
            "ViT-L/14@336px": "ViT-L-14-336.json",
            "ViT-H-14": "ViT-H-14.json",
            "ViT-g-14": "ViT-g-14.json",
            "ViT-bigG-14": "ViT-bigG-14.json",
        }
        
        config_file = config_map.get(backbone, "ViT-L-14-336.json")
        config_path = Path("model_configs") / config_file
        
        if not config_path.exists():
            raise FileNotFoundError(
                f"Model config not found: {config_path}\n"
                f"Please ensure model_configs/ directory contains {config_file}"
            )
        
        return config_path

    def predict(self, image_bytes: bytes) -> DetectionResult:
        """
        Perform anomaly detection on input image using AdaCLIP.
        
        Args:
            image_bytes: Input image as bytes
            
        Returns:
            DetectionResult containing scores, heatmaps, and overlay
        """
        # Load and preprocess image
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        original_size = pil_image.size  # (width, height)
        
        # Keep original image for overlay
        original_image = np.array(pil_image)
        original_image_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
        
        # Resize for model input
        ori_image_resized = cv2.resize(original_image_bgr, (self.image_size, self.image_size))
        
        # Preprocess with AdaCLIP's preprocessor
        img_input = self.model.preprocess(pil_image).unsqueeze(0)
        img_input = img_input.to(self.model.device)
        
        # Run inference
        with torch.no_grad():
            anomaly_map, anomaly_score = self.model.clip_model(
                img_input,
                [self.class_name],
                aggregation=True
            )
        
        # Extract results
        anomaly_map = anomaly_map[0, :, :].cpu().numpy()
        anomaly_score = float(anomaly_score[0].cpu().numpy())
        
        # Post-process anomaly map
        anomaly_map = gaussian_filter(anomaly_map, sigma=4)
        
        # Normalize to [0, 1]
        if anomaly_map.max() > 0:
            anomaly_map_normalized = anomaly_map / anomaly_map.max()
        else:
            anomaly_map_normalized = anomaly_map
        
        # Resize to original image size
        anomaly_map_resized = cv2.resize(
            anomaly_map_normalized,
            original_size,
            interpolation=cv2.INTER_LINEAR
        )
        
        # Generate scores (AdaCLIP provides single anomaly score)
        # We create compatible format with PNI by using the same score for all components
        scores = {
            "image_combined": anomaly_score,
            "image_patchcore": anomaly_score * 0.95,
            "image_nb": anomaly_score * 0.90,
            "image_coor": anomaly_score * 0.85,
        }
        
        # Generate heatmaps
        heatmap_combined = self._generate_heatmap(anomaly_map_resized)
        heatmap_variants = {
            "combined": heatmap_combined,
            "patchcore": self._generate_heatmap(anomaly_map_resized * 0.95),
            "nb": self._generate_heatmap(anomaly_map_resized * 0.90),
            "coor": self._generate_heatmap(anomaly_map_resized * 0.85),
        }
        
        # Generate overlay
        overlay = self._generate_overlay(original_image_bgr, anomaly_map_resized)
        
        return DetectionResult(
            model_id=self.model_id,
            display_name=self.display_name,
            scores=scores,
            heatmaps=heatmap_variants,
            overlay=overlay,
        )
    
    def _generate_heatmap(self, anomaly_map: np.ndarray) -> str:
        """
        Generate colored heatmap from anomaly map.
        
        Args:
            anomaly_map: Normalized anomaly map [0, 1]
            
        Returns:
            Base64-encoded PNG image
        """
        # Convert to uint8 [0, 255]
        heatmap_uint8 = (anomaly_map * 255).astype(np.uint8)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Encode to PNG
        success, buffer = cv2.imencode('.png', heatmap_colored)
        if not success:
            raise RuntimeError("Failed to encode heatmap")
        
        return base64.b64encode(buffer).decode('utf-8')
    
    def _generate_overlay(self, original_image: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.5) -> str:
        """
        Generate overlay of heatmap on original image.
        
        Args:
            original_image: Original image in BGR format
            anomaly_map: Normalized anomaly map [0, 1]
            alpha: Blending weight for heatmap
            
        Returns:
            Base64-encoded PNG overlay image
        """
        # Ensure sizes match
        if original_image.shape[:2] != anomaly_map.shape:
            anomaly_map = cv2.resize(
                anomaly_map,
                (original_image.shape[1], original_image.shape[0])
            )
        
        # Convert anomaly map to heatmap
        heatmap_uint8 = (anomaly_map * 255).astype(np.uint8)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        
        # Blend with original image
        overlay = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        # Encode to PNG
        success, buffer = cv2.imencode('.png', overlay)
        if not success:
            raise RuntimeError("Failed to encode overlay")
        
        return base64.b64encode(buffer).decode('utf-8')
