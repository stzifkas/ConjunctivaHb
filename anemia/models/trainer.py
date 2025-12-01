"""
Model training for anemia detection.
"""
import logging
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from fastai.vision.all import *

from anemia.data import AnemiaDataset
from anemia.preprocessing import ColorNormalize
from anemia.config import DEFAULT_IMAGE_SIZE, DEFAULT_BATCH_SIZE

logger = logging.getLogger('anemia.models')


class AnemiaTrainer:
    """Trainer for anemia detection models."""
    
    def __init__(
        self,
        dataset: AnemiaDataset,
        image_size: int = DEFAULT_IMAGE_SIZE,
        batch_size: int = DEFAULT_BATCH_SIZE
    ):
        """
        Initialize trainer.
        
        Args:
            dataset: AnemiaDataset instance
            image_size: Image size for training
            batch_size: Batch size
        """
        self.dataset = dataset
        self.image_size = image_size
        self.batch_size = batch_size
        self.learn: Optional[Learner] = None
        self.dls: Optional[DataLoaders] = None
        
        logger.info(f"Initialized trainer: image_size={image_size}, batch_size={batch_size}")
    
    def setup_dataloaders(self, val_pct: float = 0.2, seed: int = 42):
        """Setup data loaders with train/val split."""
        logger.info("Setting up data loaders...")
        
        df = self.dataset.create_dataframe()
        train_idx, val_idx = self.dataset.get_train_val_split(val_pct, seed)
        
        def splitter(df):
            train_mask = df.index.isin(train_idx)
            return (df[train_mask].index.tolist(), df[~train_mask].index.tolist())
        
        def get_y(row):
            return row['hb']
        
        def get_x(row):
            return row['image_path']
        
        dblock = DataBlock(
            blocks=(ImageBlock, RegressionBlock),
            get_x=get_x,
            get_y=get_y,
            splitter=splitter,
            item_tfms=[
                ColorNormalize(),
                Resize(self.image_size)
            ],
            batch_tfms=aug_transforms(size=self.image_size, min_scale=0.75)
        )
        
        self.dls = dblock.dataloaders(df, bs=self.batch_size)
        logger.info("Data loaders created successfully")
    
    def create_learner(self, arch=resnet50):
        """Create vision learner."""
        if self.dls is None:
            raise ValueError("Must call setup_dataloaders() first")
        
        logger.info(f"Creating learner with architecture: {arch.__name__}")
        
        self.learn = vision_learner(
            self.dls,
            arch,
            metrics=[mae, rmse, R2Score()],
            loss_func=MSELossFlat()
        )
        
        logger.info("Learner created successfully")
    
    def train(
        self,
        frozen_epochs: int = 50,
        unfrozen_epochs: int = 50,
        lr_max: Optional[float] = None
    ):
        """
        Train the model.
        
        Args:
            frozen_epochs: Number of epochs with frozen backbone
            unfrozen_epochs: Number of epochs with unfrozen layers
            lr_max: Maximum learning rate (will find optimal if None)
        """
        if self.learn is None:
            raise ValueError("Must call create_learner() first")
        
        logger.info("Finding optimal learning rate...")
        lr_find_result = self.learn.lr_find()
        suggested_lr = lr_find_result.valley if lr_find_result.valley > 0 else None
        
        if lr_max is None:
            lr_max = suggested_lr if suggested_lr else 1e-3
        
        logger.info(f"Using learning rate: {lr_max:.2e}")
        
        logger.info(f"Training frozen backbone for {frozen_epochs} epochs...")
        self.learn.fit_one_cycle(frozen_epochs, lr_max=lr_max)
        
        logger.info(f"Fine-tuning unfrozen layers for {unfrozen_epochs} epochs...")
        self.learn.unfreeze()
        self.learn.fit_one_cycle(unfrozen_epochs, lr_max=slice(1e-6, 1e-4))
        
        logger.info("Training completed")
    
    def evaluate(self) -> dict:
        """
        Evaluate model on validation set.
        
        Returns:
            Dictionary with evaluation metrics
        """
        if self.learn is None:
            raise ValueError("Model not trained yet")
        
        logger.info("Evaluating model on validation set...")
        preds, targets = self.learn.get_preds(dl=self.dls.valid)
        
        preds_flat = preds.squeeze() if preds.dim() > 1 else preds
        targets_flat = targets.squeeze() if targets.dim() > 1 else targets
        
        mae_val = mae(preds, targets).item()
        rmse_val = rmse(preds, targets).item()
        r2_val = R2Score()(preds, targets)
        
        results = {
            'mae': round(mae_val, 2),
            'rmse': round(rmse_val, 2),
            'r2': round(r2_val, 3)
        }
        
        logger.info(f"Validation MAE: {mae_val:.2f} g/dL")
        logger.info(f"Validation RMSE: {rmse_val:.2f} g/dL")
        logger.info(f"Validation R²: {r2_val:.3f}")
        
        # Sample predictions
        logger.info("Sample predictions (first 10):")
        for i in range(min(10, len(preds_flat))):
            pred_val = preds_flat[i].item() if hasattr(preds_flat[i], 'item') else float(preds_flat[i])
            target_val = targets_flat[i].item() if hasattr(targets_flat[i], 'item') else float(targets_flat[i])
            error = abs(pred_val - target_val)
            logger.info(f"  Actual: {target_val:.2f} g/dL, Predicted: {pred_val:.2f} g/dL, Error: {error:.2f} g/dL")
        
        return results
    
    def save(self, model_path: Path):
        """Save trained model."""
        if self.learn is None:
            raise ValueError("Model not trained yet")
        
        logger.info(f"Saving model to {model_path}")
        self.learn.export(model_path)
        logger.info("Model saved successfully")

