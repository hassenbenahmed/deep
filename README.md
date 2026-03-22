# Brain Metastasis Classification: SCLC vs NSCLC

**Deep Learning Binary Classification using Pretrained ResNet18 on T1CE Brain MRI**

Dataset: Brain-Mets-Lung-MRI-Path-Segs (BraTS 2023 Challenge)

---

## Project Structure

```
deep/
│
├── data/                          ← Place patient folders + clinical Excel here
│   ├── Patient_001/
│   │   ├── t1ce_img.nii
│   │   └── core_seg.nii
│   ├── Patient_002/
│   │   ├── t1ce_img.nii
│   │   └── core_seg.nii
│   └── Brain-Mets-Lung-..._Clinical_Data_....xlsx
│
├── models/                        ← Saved model checkpoints
│   ├── best_model.pth
│   └── last_model.pth
│
├── outputs/                       ← Results, plots, Grad-CAM images
│   ├── learning_curves.png
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   └── gradcam/
│       ├── gradcam_000.png
│       └── ...
│
├── src/
│   ├── __init__.py
│   ├── dataset.py                 ← Clinical data + MRI preprocessing + Dataset
│   ├── model.py                   ← ResNet18 model definition
│   ├── train.py                   ← Training loop
│   ├── evaluate.py                ← Metrics + plotting
│   ├── gradcam.py                 ← Grad-CAM explainability
│   └── utils.py                   ← Seeds, device, helpers
│
├── main.py                        ← Main entry point (run this!)
├── requirements.txt
└── README.md
```

---

## Environment Setup (Local Machine)

### Option A: Using `venv` (recommended for simplicity)

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate it
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
.\venv\Scripts\activate.bat
# Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Using `conda`

```bash
# 1. Create environment
conda create -n brain_mets python=3.10 -y

# 2. Activate it
conda activate brain_mets

# 3. Install PyTorch with CUDA (adjust CUDA version to match yours)
# Check your CUDA version: nvidia-smi
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 4. Install remaining packages
pip install -r requirements.txt
```

### Verify CUDA GPU

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
```

---

## Data Preparation

1. Download the **Brain-Mets-Lung-MRI-Path-Segs** dataset.
2. Place all patient folders inside `data/`:
   - Each folder should contain `t1ce_img.nii` and `core_seg.nii`
3. Place the clinical Excel file (`Brain-Mets-Lung-MRI-Path-Segs_Clinical_Data_2025_11_13.xlsx`) inside `data/`.

The pipeline will automatically:
- Match patient folder names to IDs in the Excel file
- Handle NIfTI files (including `.nii.gz` variants)
- Skip patients with missing data

---

## Running the Pipeline

```bash
# Full pipeline with default settings
python main.py

# Custom settings
python main.py --data_dir data --epochs 30 --batch_size 32 --lr 5e-5

# All available options
python main.py --help
```

### Command-Line Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data` | Path to patient data folders |
| `--clinical_file` | auto-detect | Path to clinical Excel file |
| `--output_dir` | `outputs` | Directory for results |
| `--model_dir` | `models` | Directory for checkpoints |
| `--img_size` | `224` | Input image size |
| `--batch_size` | `16` | Training batch size |
| `--epochs` | `20` | Number of training epochs |
| `--lr` | `1e-4` | Learning rate |
| `--seed` | `42` | Random seed |
| `--num_workers` | `0` | DataLoader workers (0 for Windows) |
| `--gradcam_samples` | `8` | Number of Grad-CAM visualizations |

---

## Pipeline Steps

1. **Clinical Data Processing**: Load Excel → clean → encode labels (SCLC=0, NSCLC=1)
2. **MRI Preprocessing**: Load NIfTI → extract tumor slices → mask → normalise → resize → 3-channel
3. **Patient-Level Split**: 70% train / 15% val / 15% test (stratified, split by patient NOT slices)
4. **Model**: Pretrained ResNet18 with `nn.Linear(512, 1)` head
5. **Training**: BCEWithLogitsLoss + Adam optimizer + best-model checkpointing
6. **Evaluation**: Accuracy, Precision, Recall, F1, ROC-AUC + plots
7. **Explainability**: Grad-CAM heatmaps overlaid on MRI slices

---

## Output Files

After running, you will find:

| File | Description |
|---|---|
| `models/best_model.pth` | Best model (lowest val loss) |
| `models/last_model.pth` | Final epoch model |
| `outputs/learning_curves.png` | Train/Val loss & accuracy curves |
| `outputs/roc_curve.png` | ROC curve with AUC score |
| `outputs/confusion_matrix.png` | Confusion matrix |
| `outputs/gradcam/*.png` | Grad-CAM overlay visualizations |

---

## Technical Notes

- **Random seeds** are set for full reproducibility (Python, NumPy, PyTorch, CUDA).
- **Patient-level splitting** ensures no data leakage between train/val/test.
- **Z-score normalisation** is applied per-slice on non-zero (tumor) voxels only.
- **ImageNet normalisation** is applied before feeding into pretrained ResNet.
- **Grad-CAM** targets `layer4[-1].conv2` (last conv layer of ResNet18).

---

## License

Academic use only. Dataset subject to BraTS 2023 Challenge terms.
