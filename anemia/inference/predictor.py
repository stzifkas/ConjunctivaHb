"""
Anemia prediction from eye images.
"""
import logging
import tempfile
import os
from pathlib import Path
from typing import Optional, Literal
from fastai.vision.all import *
import numpy as np

from anemia.preprocessing import preprocess_image, preprocess_for_segmented_model
from anemia.config import HB_NORMAL_RANGE_WOMEN, HB_NORMAL_RANGE_MEN

logger = logging.getLogger('anemia.inference')


class AnemiaPredictor:
    """Predictor for anemia detection from eye images."""
    
    def __init__(self, model_path: Path, model_type: Literal['full', 'segmented'] = 'full'):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model file
            model_type: Type of model ('full' or 'segmented')
        """
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading model from {model_path}")
        self.learn = load_learner(model_path)
        self.model_type = model_type
        logger.info("Model loaded successfully")
    
    def predict(
        self,
        image_path: Path,
        preprocess: bool = True,
        return_interpretation: bool = True
    ) -> dict:
        """
        Predict Hb level from an eye image.
        
        Args:
            image_path: Path to eye image
            preprocess: Whether to preprocess the image
            return_interpretation: Whether to include interpretation in result
            
        Returns:
            Dictionary with prediction results
        """
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        logger.debug(f"Predicting Hb from image: {image_path}")
        
        if preprocess:
            logger.debug("Preprocessing image...")
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp_path = Path(tmp.name)
            
            try:
                if self.model_type == 'segmented':
                    preprocess_for_segmented_model(image_path, tmp_path)
                else:
                    preprocess_image(image_path, tmp_path)
                
                img = PILImage.create(tmp_path)
            finally:
                if tmp_path.exists():
                    os.unlink(tmp_path)
        else:
            img = PILImage.create(image_path)
        
        pred = self.learn.predict(img)
        
        # Extract prediction value
        if len(pred) > 1:
            pred_tensor = pred[1]
            pred_hb = pred_tensor.item() if hasattr(pred_tensor, 'item') else float(pred_tensor)
        else:
            pred_hb = float(pred[0][0]) if isinstance(pred[0], tuple) else float(pred[0])
        
        result = {
            'predicted_hb': round(pred_hb, 2),
            'model_type': self.model_type
        }
        
        if return_interpretation:
            result['interpretation'] = self._interpret_hb(pred_hb)
        
        logger.info(f"Predicted Hb: {pred_hb:.2f} g/dL")
        return result
    
    def _interpret_hb(self, hb: float) -> dict:
        """
        Interpret Hb value.
        
        Args:
            hb: Hemoglobin value in g/dL
            
        Returns:
            Dictionary with interpretation
        """
        interpretation = {
            'value': hb,
            'normal_range_women': HB_NORMAL_RANGE_WOMEN,
            'normal_range_men': HB_NORMAL_RANGE_MEN,
        }
        
        if hb < HB_NORMAL_RANGE_WOMEN[0]:
            interpretation['status'] = 'low'
            interpretation['message'] = 'Low Hb - Possible anemia'
            interpretation['severity'] = 'warning'
        elif hb > HB_NORMAL_RANGE_MEN[1]:
            interpretation['status'] = 'high'
            interpretation['message'] = 'High Hb - Consult physician'
            interpretation['severity'] = 'warning'
        else:
            interpretation['status'] = 'normal'
            interpretation['message'] = 'Hb within normal range'
            interpretation['severity'] = 'info'
        
        return interpretation

