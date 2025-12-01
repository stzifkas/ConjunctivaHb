#!/usr/bin/env python3
"""
Evaluation script for trained anemia models.
"""
import argparse
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from anemia.config import setup_logging, DEFAULT_MODEL_PATH, DEFAULT_SEGMENTED_MODEL_PATH
from anemia.data import AnemiaDataset
from fastai.vision.all import *

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(description='Evaluate anemia model on test data')
    parser.add_argument('--model', type=str, default=None, help='Path to trained model')
    parser.add_argument('--model-type', type=str, choices=['full', 'segmented'], default='full',
                       help='Type of model')
    parser.add_argument('--test-split', type=float, default=0.2, help='Test split ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--log-level', type=str, choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='INFO')
    
    args = parser.parse_args()
    logger.setLevel(getattr(logging, args.log_level))
    
    # Determine model path
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = DEFAULT_SEGMENTED_MODEL_PATH if args.model_type == 'segmented' else DEFAULT_MODEL_PATH
    
    if not model_path.exists():
        logger.error(f"Model file not found: {model_path}")
        sys.exit(1)
    
    try:
        logger.info("Loading dataset...")
        dataset = AnemiaDataset(use_segmented=(args.model_type == 'segmented'))
        
        logger.info("Creating test split...")
        df = dataset.create_dataframe()
        train_idx, test_idx = dataset.get_train_val_split(1 - args.test_split, args.seed)
        df_test = df.iloc[test_idx].reset_index(drop=True)
        
        logger.info(f"Test set size: {len(df_test)}")
        logger.info(f"Test Hgb range: {df_test['hb'].min():.1f} - {df_test['hb'].max():.1f} g/dL")
        
        logger.info(f"Loading model from {model_path}...")
        learn = load_learner(model_path)
        
        logger.info("Generating predictions...")
        test_dl = learn.dls.test_dl(df_test)
        preds = learn.get_preds(dl=test_dl)[0]
        targets_np = df_test['hb'].values
        preds_np = preds.squeeze().numpy()
        
        # Calculate metrics
        mae_val = mean_absolute_error(targets_np, preds_np)
        rmse_val = np.sqrt(mean_squared_error(targets_np, preds_np))
        r2_val = r2_score(targets_np, preds_np)
        
        logger.info("="*60)
        logger.info("TEST SET RESULTS")
        logger.info("="*60)
        logger.info(f"MAE:  {mae_val:.2f} g/dL")
        logger.info(f"RMSE: {rmse_val:.2f} g/dL")
        logger.info(f"R²:   {r2_val:.3f}")
        logger.info("="*60)
        
        # Detailed statistics
        errors = np.abs(preds_np - targets_np)
        logger.info(f"\nError Statistics:")
        logger.info(f"  Mean error: {errors.mean():.2f} g/dL")
        logger.info(f"  Median error: {np.median(errors):.2f} g/dL")
        logger.info(f"  Std error: {errors.std():.2f} g/dL")
        logger.info(f"  Min error: {errors.min():.2f} g/dL")
        logger.info(f"  Max error: {errors.max():.2f} g/dL")
        
        # Accuracy within thresholds
        thresholds = [1.0, 2.0, 3.0]
        logger.info(f"\nAccuracy within thresholds:")
        for threshold in thresholds:
            within_threshold = (errors <= threshold).sum()
            accuracy = within_threshold / len(errors) * 100
            logger.info(f"  ±{threshold} g/dL: {accuracy:.1f}% ({within_threshold}/{len(errors)})")
        
        # Create plots
        try:
            plt.figure(figsize=(10, 8))
            plt.scatter(targets_np, preds_np, alpha=0.6)
            plt.plot([targets_np.min(), targets_np.max()], 
                    [targets_np.min(), targets_np.max()], 
                    'r--', lw=2, label='Perfect prediction')
            plt.xlabel('Actual Hgb (g/dL)', fontsize=12)
            plt.ylabel('Predicted Hgb (g/dL)', fontsize=12)
            plt.title(f'Predicted vs Actual Hgb\nR² = {r2_val:.3f}, MAE = {mae_val:.2f} g/dL', fontsize=14)
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('test_results_scatter.png', dpi=150)
            logger.info(f"\nScatter plot saved to test_results_scatter.png")
        except Exception as e:
            logger.warning(f"Could not create scatter plot: {e}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

