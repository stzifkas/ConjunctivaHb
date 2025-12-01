#!/usr/bin/env python3
"""
Unified inference script for anemia detection.
Supports both preprocessed and raw camera images.
"""
import argparse
import sys
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from anemia.config import setup_logging, DEFAULT_MODEL_PATH, DEFAULT_SEGMENTED_MODEL_PATH
from anemia.inference import AnemiaPredictor

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(
        description='Predict Hb from eye image with optional preprocessing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict with preprocessing (recommended for camera images)
  python scripts/predict.py --image photo.jpg
  
  # Predict without preprocessing (for already preprocessed images)
  python scripts/predict.py --image preprocessed.png --no-preprocess
  
  # Use segmented model
  python scripts/predict.py --image segmented.png --model-type segmented
        """
    )
    
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to eye image'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help=f'Path to trained model (default: {DEFAULT_MODEL_PATH} or segmented model)'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['full', 'segmented'],
        default='full',
        help='Type of model: full (eye image) or segmented (conjunctiva)'
    )
    parser.add_argument(
        '--no-preprocess',
        action='store_true',
        help='Skip preprocessing (assume image is already preprocessed)'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level'
    )
    
    args = parser.parse_args()
    
    # Update logging level
    logger.setLevel(getattr(logging, args.log_level))
    
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image file not found: {image_path}")
        sys.exit(1)
    
    # Determine model path
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = DEFAULT_SEGMENTED_MODEL_PATH if args.model_type == 'segmented' else DEFAULT_MODEL_PATH
    
    if not model_path.exists():
        logger.error(f"Model file not found: {model_path}")
        logger.error("Train a model first using scripts/train.py or scripts/train_segmented.py")
        sys.exit(1)
    
    try:
        predictor = AnemiaPredictor(model_path, model_type=args.model_type)
        result = predictor.predict(
            image_path,
            preprocess=not args.no_preprocess,
            return_interpretation=True
        )
        
        print(f"\n{'='*60}")
        print(f"Predicted Hb: {result['predicted_hb']:.2f} g/dL")
        print(f"{'='*60}")
        
        if 'interpretation' in result:
            interp = result['interpretation']
            print(f"\nNormal range: {interp['normal_range_women']} g/dL (women), "
                  f"{interp['normal_range_men']} g/dL (men)")
            print(f"Status: {interp['message']}")
        
        print()
        
    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

