"""
Dataset loading and management for anemia detection.
"""
import logging
import kagglehub
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

from anemia.config import DATASET_NAME, DATASET_SUBDIR

logger = logging.getLogger('anemia.data')


def download_dataset() -> Path:
    """Download the anemia dataset from Kaggle."""
    logger.info("Downloading dataset from Kaggle...")
    try:
        path = kagglehub.dataset_download(DATASET_NAME)
        logger.info(f"Dataset downloaded to: {path}")
        return Path(path)
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def load_metadata(data_path: Path) -> pd.DataFrame:
    """
    Load metadata (Hb values, age, sex) from Excel files.
    
    Args:
        data_path: Path to dataset root directory
        
    Returns:
        DataFrame with patient metadata
    """
    logger.info("Loading metadata from Excel files...")
    dataset_dir = data_path / DATASET_SUBDIR
    italy_path = dataset_dir / "Italy" / "Italy.xlsx"
    india_path = dataset_dir / "India" / "India.xlsx"
    
    if not italy_path.exists():
        raise FileNotFoundError(f"Italy metadata not found: {italy_path}")
    if not india_path.exists():
        raise FileNotFoundError(f"India metadata not found: {india_path}")
    
    try:
        italy_df = pd.read_excel(italy_path)
        india_df = pd.read_excel(india_path)
        
        # Add source column
        italy_df['source'] = 'Italy'
        india_df['source'] = 'India'
        
        # Combine datasets
        df = pd.concat([italy_df, india_df], ignore_index=True)
        
        # Convert Hgb to numeric, coercing errors to NaN
        df['Hgb'] = pd.to_numeric(df['Hgb'], errors='coerce')
        
        # Filter out missing Hgb values (patient 93)
        initial_count = len(df)
        df = df[df['Hgb'].notna()]
        filtered_count = len(df)
        
        if initial_count != filtered_count:
            logger.warning(f"Filtered out {initial_count - filtered_count} patients with missing Hgb values")
        
        logger.info(f"Loaded metadata for {len(df)} patients")
        logger.info(f"Hgb range: {df['Hgb'].min():.1f} - {df['Hgb'].max():.1f} g/dL")
        
        return df
    except Exception as e:
        logger.error(f"Failed to load metadata: {e}")
        raise


def get_image_paths(
    data_path: Path,
    df: pd.DataFrame,
    use_segmented: bool = False
) -> Tuple[List[Path], List[float]]:
    """
    Get paths to images and their corresponding Hb values.
    
    Args:
        data_path: Path to dataset root directory
        df: DataFrame with patient metadata
        use_segmented: If True, use segmented conjunctiva images
        
    Returns:
        Tuple of (image_paths, hb_values)
    """
    image_paths = []
    hb_values = []
    
    dataset_dir = data_path / DATASET_SUBDIR
    
    for _, row in df.iterrows():
        patient_num = int(row['Number'])
        source = row['source']
        hb = float(row['Hgb'])
        
        if source == 'Italy':
            folder = dataset_dir / "Italy" / str(patient_num)
        else:
            folder = dataset_dir / "India" / str(patient_num)
        
        if use_segmented:
            # Look for segmented images - filenames have prefixes
            segmented_files = list(folder.glob("*forniceal_palpebral.png"))
            if not segmented_files:
                segmented_files = list(folder.glob("*palpebral.png"))
            
            if segmented_files:
                # Verify image is readable
                try:
                    from PIL import Image
                    img = Image.open(segmented_files[0])
                    img.load()
                    img.close()
                    image_paths.append(segmented_files[0])
                    hb_values.append(hb)
                except Exception as e:
                    logger.warning(f"Skipping corrupted image {segmented_files[0].name}: {e}")
                    continue
        else:
            # Use original eye image
            jpg_files = list(folder.glob("*.jpg"))
            if jpg_files:
                image_paths.append(jpg_files[0])
                hb_values.append(hb)
    
    logger.info(f"Found {len(image_paths)} {'segmented' if use_segmented else 'original'} images")
    return image_paths, hb_values


class AnemiaDataset:
    """Dataset manager for anemia detection."""
    
    def __init__(self, data_path: Optional[Path] = None, use_segmented: bool = False):
        """
        Initialize dataset.
        
        Args:
            data_path: Path to dataset (will download if None)
            use_segmented: Whether to use segmented images
        """
        self.use_segmented = use_segmented
        
        if data_path is None:
            self.data_path = download_dataset()
        else:
            self.data_path = Path(data_path)
        
        self.metadata_df = load_metadata(self.data_path)
        self.image_paths, self.hb_values = get_image_paths(
            self.data_path,
            self.metadata_df,
            use_segmented=use_segmented
        )
    
    def create_dataframe(self) -> pd.DataFrame:
        """Create DataFrame for fast.ai DataBlock."""
        return pd.DataFrame({
            'image_path': [str(p) for p in self.image_paths],
            'hb': self.hb_values
        })
    
    def get_train_val_split(self, val_pct: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get train/validation split indices.
        
        Args:
            val_pct: Percentage of data for validation
            seed: Random seed
            
        Returns:
            Tuple of (train_indices, val_indices)
        """
        np.random.seed(seed)
        n = len(self.image_paths)
        split_idx = int(n * (1 - val_pct))
        indices = np.random.permutation(n)
        train_idx = indices[:split_idx]
        val_idx = indices[split_idx:]
        
        logger.info(f"Train: {len(train_idx)}, Validation: {len(val_idx)}")
        return train_idx, val_idx

