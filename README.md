# ConjunctivaHb

Deep learning-based hemoglobin (Hb) prediction from conjunctiva images for non-invasive anemia screening.

## Overview

ConjunctivaHb uses convolutional neural networks to predict hemoglobin levels from conjunctiva images by analyzing pallor (paleness), a clinical indicator of anemia. The model leverages transfer learning with ResNet50 and color-preserving preprocessing to achieve robust performance across different imaging conditions.

## Scientific Background

Anemia affects over 2 billion people worldwide. Traditional diagnosis requires blood tests, which are invasive and resource-intensive. Conjunctival pallor is a well-established clinical sign of anemia, with the palpebral and forniceal conjunctiva showing color changes correlated with hemoglobin levels. This work implements a deep learning approach to quantify this relationship for non-invasive screening.

## Dataset

This project uses the **Eyes-defy-anemia** dataset (Kaggle: `harshwardhanfartale/eyes-defy-anemia`), containing:
- **218 conjunctiva images** from Italian (n=123) and Indian (n=95) patients
- **Ground truth Hb values** (range: 7.0-17.4 g/dL) measured via laboratory analysis
- **Segmented masks** for palpebral, forniceal, and combined conjunctiva regions
- **Metadata**: age, sex, and acquisition notes

Images were captured with standardized lighting (Samsung S6 with LED illumination device) at fixed distance, ensuring consistent imaging conditions. The dataset includes both full-eye images and manually segmented conjunctiva regions.

**Reference**: The dataset was collected following the Declaration of Helsinki and is available under CC BY-SA 4.0 license.

## Methodology

### Architecture
- **Backbone**: ResNet50 (ImageNet pretrained)
- **Task**: Regression (Hb prediction in g/dL)
- **Loss**: Mean Squared Error (MSE)
- **Training**: Two-stage fine-tuning (frozen backbone → full fine-tuning)

### Preprocessing Pipeline
Critical for preserving color information (pallor):
1. **White balance correction** - Normalizes color temperature
2. **LAB color space normalization** - Preserves a* and b* channels (color) while normalizing L (lightness)
3. **CLAHE** - Contrast-limited adaptive histogram equalization (lightness only)
4. **HSV enhancement** - Minimal saturation/brightness adjustment preserving hue

This pipeline ensures consistent color representation across different cameras while maintaining the color differences that indicate anemia.

### Model Variants
- **Full-eye model**: Uses complete eye images
- **Segmented model**: Uses segmented conjunctiva regions (recommended, better performance)

## Installation

```bash
uv sync
source .venv/bin/activate
```

## Usage

### Training
```bash
# Segmented model (recommended)
uv run scripts/train_segmented.py --epochs 50 --bs 16 --size 512

# Full-eye model
uv run scripts/train.py --epochs 50 --bs 16 --size 512
```

### Inference
```bash
# With preprocessing (for camera images)
uv run scripts/predict.py --image photo.jpg --model-type segmented

# Without preprocessing (preprocessed images)
uv run scripts/predict.py --image preprocessed.png --no-preprocess
```

### Evaluation
```bash
uv run scripts/evaluate.py --model-type segmented
```

## Performance

Achieved validation metrics (segmented model):
- **MAE**: 0.83 g/dL
- **RMSE**: 1.15 g/dL  
- **R²**: >0.5 (model-dependent)

The segmented model outperforms the full-eye variant by focusing on the anatomically relevant region where pallor is most evident.

## Clinical Considerations

**Important**: This tool is for research and screening purposes only. Clinical decisions should always be confirmed with laboratory blood tests. Normal Hb ranges:
- Women: 12-16 g/dL
- Men: 14-18 g/dL

## Citation

If using this code, please cite the Eyes-defy-anemia dataset:

```
Eyes-defy-anemia Dataset
Kaggle: harshwardhanfartale/eyes-defy-anemia
License: CC BY-SA 4.0
```

## License

This project is provided for research purposes. Please refer to the dataset license for image usage restrictions.
