"""
Dataset module for Brain Metastasis MRI classification.
Handles clinical data loading, MRI preprocessing, and PyTorch Dataset creation.
"""

import os
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# Clinical Data Processing
# ─────────────────────────────────────────────────────────────

def load_clinical_data(excel_path: str) -> pd.DataFrame:
    """
    Load and clean clinical Excel data.
    Maps GPA Histology Class → binary label (SCLC=0, NSCLC=1).

    Reads the 'Clinical_Data' sheet from the Excel workbook.
    Expected columns: 'Patient ID', 'GPA Histology Class'.
    """
    # Try to read from the Clinical_Data sheet specifically
    try:
        df = pd.read_excel(excel_path, engine="openpyxl", sheet_name="Clinical_Data")
    except Exception:
        df = pd.read_excel(excel_path, engine="openpyxl")
    print(f"[INFO] Loaded clinical data: {len(df)} rows, columns: {list(df.columns)}")

    # --- Identify the histology column (flexible matching) ---
    hist_col = None
    for col in df.columns:
        if "gpa" in col.lower() and "histol" in col.lower():
            hist_col = col
            break
    if hist_col is None:
        for col in df.columns:
            if "histol" in col.lower() or "gpa" in col.lower():
                hist_col = col
                break
    if hist_col is None:
        raise ValueError(
            "Could not find a histology / GPA column in the Excel file. "
            f"Available columns: {list(df.columns)}"
        )
    print(f"[INFO] Using histology column: '{hist_col}'")

    # --- Identify patient ID column ---
    id_col = None
    for col in df.columns:
        if col.strip().lower() == "patient id":
            id_col = col
            break
    if id_col is None:
        for col in df.columns:
            if "patient" in col.lower() or "subject" in col.lower() or "id" in col.lower():
                id_col = col
                break
    if id_col is None:
        id_col = df.columns[0]  # fallback: first column
    print(f"[INFO] Using patient ID column: '{id_col}'")

    # Drop rows with missing histology
    df = df.dropna(subset=[hist_col]).copy()

    # --- Map labels ---
    df["histology_raw"] = df[hist_col].astype(str).str.strip().str.upper()
    df["label"] = df["histology_raw"].apply(_map_label)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    # Clean patient ID
    df["patient_id"] = df[id_col].astype(str).str.strip()

    print(f"[INFO] After cleaning: {len(df)} patients")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")
    return df[["patient_id", "label", "histology_raw"]]


def _map_label(value: str):
    """Map histology string to binary label: SCLC→0, any NSCLC→1."""
    if "SCLC" in value and "NSCLC" not in value and "NON" not in value:
        return 0
    elif any(tag in value for tag in ["NSCLC", "NON-SMALL", "ADENOCARCINOMA",
                                       "SQUAMOUS", "LARGE CELL", "NON SMALL"]):
        return 1
    elif "SMALL CELL" in value and "NON" not in value:
        return 0
    else:
        # Treat any other histology as NSCLC (non-SCLC)
        return 1


# ─────────────────────────────────────────────────────────────
# MRI Preprocessing
# ─────────────────────────────────────────────────────────────

def load_and_preprocess_patient(
    patient_dir: str,
    img_size: int = 224,
    t1ce_name: str = "t1ce_img",
    seg_name: str = "core_seg",
):
    """
    Load MRI + segmentation for one patient.
    Returns a list of preprocessed 3-channel numpy arrays (one per tumor slice).

    Handles both .nii and .nii.gz files, and files with accession-ID prefixes
    (e.g. YG_XXXX_t1ce_img.nii.gz).

    Steps:
        1. Load t1ce and segmentation NIfTI volumes.
        2. Extract slices where the tumor mask has non-zero voxels.
        3. Apply the mask to the MRI slice.
        4. Z-score normalise the masked region.
        5. Resize to (img_size, img_size).
        6. Replicate into 3 channels (for pretrained ResNet).
    """
    t1ce_path = _find_file(patient_dir, t1ce_name)
    seg_path = _find_file(patient_dir, seg_name)

    if t1ce_path is None or seg_path is None:
        return []

    t1ce_vol = nib.load(t1ce_path).get_fdata().astype(np.float32)
    seg_vol = nib.load(seg_path).get_fdata().astype(np.float32)

    # Ensure same shape
    if t1ce_vol.shape != seg_vol.shape:
        min_shape = tuple(min(a, b) for a, b in zip(t1ce_vol.shape, seg_vol.shape))
        t1ce_vol = t1ce_vol[:min_shape[0], :min_shape[1], :min_shape[2]]
        seg_vol = seg_vol[:min_shape[0], :min_shape[1], :min_shape[2]]

    slices = []
    n_slices = t1ce_vol.shape[2]  # axial slices along Z

    for i in range(n_slices):
        mask_slice = seg_vol[:, :, i]
        if mask_slice.max() == 0:
            continue  # skip slices without tumor

        mri_slice = t1ce_vol[:, :, i].copy()

        # Apply mask: keep only tumor region context
        binary_mask = (mask_slice > 0).astype(np.float32)
        masked = mri_slice * binary_mask

        # Z-score normalisation on non-zero voxels
        nonzero = masked[binary_mask > 0]
        if len(nonzero) == 0 or nonzero.std() == 0:
            continue
        masked[binary_mask > 0] = (nonzero - nonzero.mean()) / nonzero.std()

        # Resize to target size
        resized = cv2.resize(masked, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

        # Convert to 3-channel (H, W, 3)
        img_3ch = np.stack([resized] * 3, axis=-1)
        slices.append(img_3ch)

    return slices


def _find_file(directory: str, target_keyword: str):
    """
    Recursively search for a NIfTI file containing the target keyword.
    Handles .nii and .nii.gz extensions, and accession-prefixed filenames
    (e.g. YG_XXXX_t1ce_img.nii.gz).
    """
    target_lower = target_keyword.lower()
    for root, _, files in os.walk(directory):
        for f in files:
            f_lower = f.lower()
            if target_lower in f_lower and (f_lower.endswith(".nii") or f_lower.endswith(".nii.gz")):
                return os.path.join(root, f)
    return None


# ─────────────────────────────────────────────────────────────
# Build full dataset arrays
# ─────────────────────────────────────────────────────────────

def build_dataset(data_dir: str, clinical_df: pd.DataFrame, img_size: int = 224):
    """
    Iterate over all patient folders, preprocess MRI slices, and pair with labels.

    Automatically detects nested directory structures (e.g.,
    data/PKG-.../Brain-Mets-.../YG_XXXX/).

    Returns:
        patient_ids : list[str]       – one entry per patient (with data)
        patient_slices : list[ndarray] – list of (N_slices, H, W, 3) per patient
        patient_labels : list[int]
    """
    patient_ids = []
    patient_slices = []
    patient_labels = []

    # Build a map: patient_id → directory path
    # Walk data_dir to find all leaf directories that contain .nii/.nii.gz files
    pid_to_dir = _discover_patient_dirs(data_dir)
    print(f"[INFO] Discovered {len(pid_to_dir)} patient folders with NIfTI files")

    matched = 0
    for _, row in tqdm(clinical_df.iterrows(), total=len(clinical_df), desc="Loading MRI data"):
        pid = row["patient_id"]
        label = row["label"]

        # Try to find patient directory
        patient_dir = pid_to_dir.get(pid)
        if patient_dir is None:
            # Fuzzy match: check if pid is a substring of any discovered dir name
            for discovered_pid, discovered_dir in pid_to_dir.items():
                if pid in discovered_pid or discovered_pid in pid:
                    patient_dir = discovered_dir
                    break
        if patient_dir is None:
            continue

        slices = load_and_preprocess_patient(patient_dir, img_size=img_size)
        if len(slices) == 0:
            continue

        patient_ids.append(pid)
        patient_slices.append(np.array(slices))  # (N, H, W, 3)
        patient_labels.append(label)
        matched += 1

    print(f"[INFO] Matched {matched} patients with MRI data")
    return patient_ids, patient_slices, patient_labels


def _discover_patient_dirs(data_dir: str) -> dict:
    """
    Walk through data_dir recursively and find directories containing NIfTI files.
    Returns a dict mapping the directory basename (patient ID) to the full path.
    """
    pid_to_dir = {}
    for root, dirs, files in os.walk(data_dir):
        has_nifti = any(
            f.lower().endswith(".nii") or f.lower().endswith(".nii.gz")
            for f in files
        )
        if has_nifti:
            folder_name = os.path.basename(root)
            pid_to_dir[folder_name] = root
    return pid_to_dir


# ─────────────────────────────────────────────────────────────
# Patient-level split & PyTorch Dataset
# ─────────────────────────────────────────────────────────────

def split_patients(patient_ids, patient_slices, patient_labels, seed=42):
    """
    Split by PATIENT (not by slice) into 70/15/15 train/val/test.
    Returns three tuples of (slices_array, labels_array).
    """
    ids = np.array(patient_ids)
    labels = np.array(patient_labels)

    # First split: 70% train, 30% temp
    train_ids, temp_ids, train_labels, temp_labels = train_test_split(
        ids, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    # Second split: 50/50 of the 30% → 15% val, 15% test
    val_ids, test_ids, val_labels, test_labels = train_test_split(
        temp_ids, temp_labels, test_size=0.50, random_state=seed, stratify=temp_labels
    )

    id2slices = dict(zip(patient_ids, patient_slices))

    def gather(pids, plabels):
        all_slices, all_labels = [], []
        for pid, lab in zip(pids, plabels):
            s = id2slices[pid]
            all_slices.append(s)
            all_labels.extend([lab] * len(s))
        all_slices = np.concatenate(all_slices, axis=0)
        all_labels = np.array(all_labels, dtype=np.float32)
        return all_slices, all_labels

    train_data = gather(train_ids, train_labels)
    val_data = gather(val_ids, val_labels)
    test_data = gather(test_ids, test_labels)

    print(f"[INFO] Split (patient-level): "
          f"train={len(train_ids)} pts ({len(train_data[0])} slices), "
          f"val={len(val_ids)} pts ({len(val_data[0])} slices), "
          f"test={len(test_ids)} pts ({len(test_data[0])} slices)")

    return train_data, val_data, test_data


class BrainMetDataset(Dataset):
    """PyTorch Dataset for brain metastasis MRI slices."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        """
        Args:
            images: (N, H, W, 3) float32
            labels: (N,) float32, binary
            transform: optional torchvision transform
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]  # (H, W, 3) float32

        # Convert HWC → CHW tensor
        img = torch.from_numpy(img).permute(2, 0, 1).float()

        # Normalise to ImageNet stats (pretrained ResNet expects this)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        # First scale z-scored values to ~[0,1] range via sigmoid-like clipping
        img = torch.clamp(img, -3, 3)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = (img - mean) / std

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label
