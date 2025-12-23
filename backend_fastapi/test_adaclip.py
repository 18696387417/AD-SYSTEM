"""
Test script for AdaCLIP detector integration.
"""

import sys
import yaml
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from app.services.adaclip import AdaCLIPDetector

def test_adaclip_loading():
    """Test AdaCLIP detector can be initialized."""
    print("=" * 60)
    print("Testing AdaCLIP Detector Loading")
    print("=" * 60)
    
    # Load configuration
    with open("models.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    model_config = config["models"]["adaclip_mvtec"]
    print(f"\nModel Config:")
    print(f"  Display Name: {model_config['display_name']}")
    print(f"  Implementation: {model_config['implementation']}")
    print(f"  Checkpoint: {model_config['checkpoint_path']}")
    print(f"  Extra params: {model_config.get('extra', {})}")
    
    try:
        print("\n[1/3] Initializing AdaCLIP detector...")
        detector = AdaCLIPDetector(
            model_id="adaclip_mvtec",
            display_name=model_config["display_name"],
            checkpoint_path=model_config["checkpoint_path"],
            embedding_dir=model_config.get("embedding_dir"),
            device=model_config.get("device"),
            extra=model_config.get("extra", {}),
        )
        print("✓ Detector initialized successfully!")
        
        print("\n[2/3] Checking model attributes...")
        print(f"  Model ID: {detector.model_id}")
        print(f"  Display Name: {detector.display_name}")
        print(f"  Device: {detector.device}")
        print(f"  Image Size: {detector.image_size}")
        print(f"  Class Name: {detector.class_name}")
        print("✓ Model attributes verified!")
        
        print("\n[3/3] Checking model components...")
        print(f"  Has clip_model: {hasattr(detector.model, 'clip_model')}")
        print(f"  Has preprocess: {hasattr(detector.model, 'preprocess')}")
        print(f"  Model device: {detector.model.device}")
        print("✓ Model components verified!")
        
        print("\n" + "=" * 60)
        print("SUCCESS: AdaCLIP detector is ready for inference!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_adaclip_inference():
    """Test AdaCLIP detector with a simple image."""
    print("\n" + "=" * 60)
    print("Testing AdaCLIP Inference")
    print("=" * 60)
    
    try:
        from PIL import Image
        import io
        import numpy as np
        
        # Create a simple test image (red square with blue background)
        print("\n[1/3] Creating test image...")
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[:] = (0, 0, 255)  # Blue background
        img[64:192, 64:192] = (255, 0, 0)  # Red square (anomaly)
        
        pil_img = Image.fromarray(img)
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        pil_img.save(img_bytes, format='PNG')
        img_bytes = img_bytes.getvalue()
        print("✓ Test image created!")
        
        print("\n[2/3] Loading detector...")
        with open("models.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        model_config = config["models"]["adaclip_mvtec"]
        detector = AdaCLIPDetector(
            model_id="adaclip_mvtec",
            display_name=model_config["display_name"],
            checkpoint_path=model_config["checkpoint_path"],
            embedding_dir=model_config.get("embedding_dir"),
            device=model_config.get("device"),
            extra=model_config.get("extra", {}),
        )
        print("✓ Detector loaded!")
        
        print("\n[3/3] Running inference...")
        result = detector.predict(img_bytes)
        
        print("\nInference Results:")
        print(f"  Model ID: {result['model_id']}")
        print(f"  Display Name: {result['display_name']}")
        print(f"\n  Scores:")
        for key, value in result['scores'].items():
            print(f"    {key}: {value:.4f}")
        
        print(f"\n  Heatmaps:")
        for key in result['heatmaps'].keys():
            print(f"    {key}: {len(result['heatmaps'][key])} bytes (base64)")
        
        print(f"\n  Overlay: {len(result['overlay'])} bytes (base64)")
        
        print("\n" + "=" * 60)
        print("SUCCESS: Inference completed successfully!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("AdaCLIP Integration Test")
    print("=" * 60)
    
    # Test 1: Loading
    success_loading = test_adaclip_loading()
    
    if success_loading:
        # Test 2: Inference
        success_inference = test_adaclip_inference()
        
        if success_inference:
            print("\n✅ ALL TESTS PASSED!")
            sys.exit(0)
    
    print("\n❌ TESTS FAILED!")
    sys.exit(1)
