#!/usr/bin/env python3
"""
Training script for anemia detection model (segmented conjunctiva images).
"""
import argparse
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from anemia.config import setup_logging, DEFAULT_SEGMENTED_MODEL_PATH, DEFAULT_IMAGE_SIZE, DEFAULT_BATCH_SIZE
from anemia.data import AnemiaDataset
from anemia.models import AnemiaTrainer

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(description='Train anemia detection model (segmented)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs per stage')
    parser.add_argument('--bs', type=int, default=DEFAULT_BATCH_SIZE, help='Batch size')
    parser.add_argument('--size', type=int, default=DEFAULT_IMAGE_SIZE, help='Image size')
    parser.add_argument('--model-path', type=str, default=str(DEFAULT_SEGMENTED_MODEL_PATH), help='Output model path')
    parser.add_argument('--data-path', type=str, default=None, help='Dataset path (downloads if not provided)')
    parser.add_argument('--log-level', type=str, choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='INFO')
    
    args = parser.parse_args()
    logger.setLevel(getattr(logging, args.log_level))
    
    try:
        logger.info("Initializing dataset (segmented images)...")
        dataset = AnemiaDataset(data_path=Path(args.data_path) if args.data_path else None, use_segmented=True)
        
        logger.info("Setting up trainer...")
        trainer = AnemiaTrainer(dataset, image_size=args.size, batch_size=args.bs)
        trainer.setup_dataloaders()
        trainer.create_learner()
        
        logger.info("Starting training...")
        trainer.train(frozen_epochs=args.epochs, unfrozen_epochs=args.epochs)
        
        logger.info("Evaluating model...")
        results = trainer.evaluate()
        
        logger.info("Saving model...")
        trainer.save(Path(args.model_path))
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

