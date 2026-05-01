"""
Dataset module for Brain Metastasis MRI classification.
Handles clinical data loading, MRI pre-scanning (Lazy Loading metadata), 
and Dataloader creation with 2.5D extraction.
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
    try:
        df = pd.read_excel(excel_path, engine="openpyxl", sheet_name="Clinical_Data")
    except Exception:
        df = pd.read_excel(excel_path, engine="openpyxl")
    print(f"[INFO] Loaded clinical data: {len(df)} rows, columns: {list(df.columns)}")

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
        raise ValueError(f"Could not find a histology column. Available columns: {list(df.columns)}")
    print(f"[INFO] Using histology column: '{hist_col}'")

    id_col = None
    for col in df.columns:
        if col.strip().lower() == "patient id":
            id_col = col
            break
    if id_col is None:
        id_col = df.columns[0]
    print(f"[INFO] Using patient ID column: '{id_col}'")

    df = df.dropna(subset=[hist_col]).copy()
    df["histology_raw"] = df[hist_col].astype(str).str.strip().str.upper()
    df["label"] = df["histology_raw"].apply(_map_label)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["patient_id"] = df[id_col].astype(str).str.strip()

    print(f"[INFO] After cleaning: {len(df)} patients")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")
    return df[["patient_id", "label", "histology_raw"]]


def _map_label(value: str):
    if "SCLC" in value and "NSCLC" not in value and "NON" not in value:
        return 0
    elif any(tag in value for tag in ["NSCLC", "NON-SMALL", "ADENOCARCINOMA", "SQUAMOUS", "LARGE CELL", "NON SMALL"]):
        return 1
    elif "SMALL CELL" in value and "NON" not in value:
        return 0
    else:
        return 1


# ─────────────────────────────────────────────────────────────
# Lazy Loading & Pre-scanning
# ─────────────────────────────────────────────────────────────

def _find_file(directory: str, target_keyword: str):
    target_lower = target_keyword.lower()
    for root, _, files in os.walk(directory):
        for f in files:
            f_lower = f.lower()
            if target_lower in f_lower and (f_lower.endswith(".nii") or f_lower.endswith(".nii.gz")):
                return os.path.join(root, f)
    return None

def scan_patient_data(patient_dir: str, pid: str, label: int, t1ce_name: str="t1ce_img", seg_name: str="core_seg"):
    """
    Scanne l'IRM sans charger tout en mémoire. Trouve la Bounding Box de la tumeur
    et calcule Mean/Std du patient pour le Z-score.
    """
    t1ce_path = _find_file(patient_dir, t1ce_name)
    seg_path = _find_file(patient_dir, seg_name)

    if t1ce_path is None or seg_path is None:
        return []

    seg_obj = nib.load(seg_path)
    t1ce_obj = nib.load(t1ce_path)
    
    seg_data = seg_obj.get_fdata().astype(np.float32)

    # Trouver les limites (Bounding Box) de la tumeur en 3D
    tumor_coords = np.argwhere(seg_data > 0)
    if len(tumor_coords) == 0:
        return []

    x_min, y_min, z_min = tumor_coords.min(axis=0)
    x_max, y_max, z_max = tumor_coords.max(axis=0)
    
    # Padding de 15 voxels pour donner du contexte
    pad = 15
    min_shape = tuple(min(a, b) for a, b in zip(t1ce_obj.shape, seg_obj.shape))
    x_min, x_max = max(0, x_min - pad), min(min_shape[0], x_max + pad)
    y_min, y_max = max(0, y_min - pad), min(min_shape[1], y_max + pad)

    # Calculer mean/std de la zone tumorale pour normalisation globale patient
    t1ce_crop = t1ce_obj.dataobj[x_min:x_max, y_min:y_max, z_min:z_max+1]
    seg_crop = seg_data[x_min:x_max, y_min:y_max, z_min:z_max+1]
    
    t1ce_crop = np.array(t1ce_crop)
    binary_mask = (seg_crop > 0)
    nonzero_voxels = t1ce_crop[binary_mask]

    if len(nonzero_voxels) == 0 or nonzero_voxels.std() == 0:
        return []

    mean_val = float(nonzero_voxels.mean())
    std_val = float(nonzero_voxels.std())

    patient_slices_meta = []
    # On crée une métadonnée par tranche tumorale (Axe Z)
    for z in range(z_min, z_max + 1):
        if seg_data[:, :, z].max() > 0:
            patient_slices_meta.append({
                "patient_id": pid,
                "label": label,
                "t1ce_path": t1ce_path,
                "seg_path": seg_path,
                "z": z,
                "z_min": z_min,
                "z_max": z_max,
                "x_min": x_min, "x_max": x_max,
                "y_min": y_min, "y_max": y_max,
                "mean": mean_val, "std": std_val
            })

    return patient_slices_meta


def _discover_patient_dirs(data_dir: str) -> dict:
    pid_to_dir = {}
    for root, dirs, files in os.walk(data_dir):
        if any(f.lower().endswith(".nii") or f.lower().endswith(".nii.gz") for f in files):
            folder_name = os.path.basename(root)
            pid_to_dir[folder_name] = root
    return pid_to_dir


def build_dataset(data_dir: str, clinical_df: pd.DataFrame, img_size: int = 224):
    """Génère la liste de métadonnées de toutes les tranches du dataset."""
    pid_to_dir = _discover_patient_dirs(data_dir)
    print(f"[INFO] Discovered {len(pid_to_dir)} patient folders with NIfTI files")

    all_metadata = []
    matched = 0

    for _, row in tqdm(clinical_df.iterrows(), total=len(clinical_df), desc="Scanning MRI data"):
        pid = row["patient_id"]
        label = row["label"]

        patient_dir = pid_to_dir.get(pid)
        if patient_dir is None:
            for discovered_pid, discovered_dir in pid_to_dir.items():
                if pid in discovered_pid or discovered_pid in pid:
                    patient_dir = discovered_dir
                    break
        if patient_dir is None:
            continue

        slices_meta = scan_patient_data(patient_dir, pid, label)
        if len(slices_meta) > 0:
            all_metadata.extend(slices_meta)
            matched += 1

    print(f"[INFO] Matched {matched} patients with MRI data")
    return all_metadata


def split_patients(all_metadata, seed=42):
    """Sépare les métadonnées de tranches par patient (70/15/15) pour éviter la fuite de données."""
    patient_ids = list(set([m["patient_id"] for m in all_metadata]))
    pid_labels = {m["patient_id"]: m["label"] for m in all_metadata}
    pids = np.array(patient_ids)
    labels = np.array([pid_labels[pid] for pid in pids])

    train_ids, temp_ids, train_labels, temp_labels = train_test_split(
        pids, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    val_ids, test_ids, _, _ = train_test_split(
        temp_ids, temp_labels, test_size=0.50, random_state=seed, stratify=temp_labels
    )

    train_data = [m for m in all_metadata if m["patient_id"] in train_ids]
    val_data = [m for m in all_metadata if m["patient_id"] in val_ids]
    test_data = [m for m in all_metadata if m["patient_id"] in test_ids]

    print(f"[INFO] Split (patient-level): "
          f"train={len(train_ids)} pts ({len(train_data)} slices), "
          f"val={len(val_ids)} pts ({len(val_data)} slices), "
          f"test={len(test_ids)} pts ({len(test_data)} slices)")

    return train_data, val_data, test_data


# ─────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────

class BrainMetDataset(Dataset):
    """
    Lazy Dataset qui charge l'IRM à la volée.
    Implémente la stratégie 2.5D (z-1, z, z+1) pour les 3 canaux du ResNet.
    """
    def __init__(self, metadata_list: list, img_size: int = 224, transform=None):
        self.metadata = metadata_list
        self.img_size = img_size
        self.transform = transform
        self.cache = {} # Cache minimal patient courant

    def __len__(self):
        return len(self.metadata)

    def _get_volume(self, path):
        if path not in self.cache:
            self.cache.clear()
            self.cache[path] = nib.load(path)
        return self.cache[path]

    def __getitem__(self, idx):
        sample = self.metadata[idx]
        
        t1ce_obj = self._get_volume(sample["t1ce_path"])
        seg_obj = nib.load(sample["seg_path"]) # Seg is light enough or cached similarly

        z = sample["z"]
        # Récupération 2.5D (z-1, z, z+1) avec clipping sur les bords
        z1 = max(sample["z_min"], z - 1)
        z2 = z
        z3 = min(sample["z_max"], z + 1)

        x1, x2 = sample["x_min"], sample["x_max"]
        y1, y2 = sample["y_min"], sample["y_max"]

        # Lecture d'un bloc de 3 tranches
        chunk = t1ce_obj.dataobj[x1:x2, y1:y2, z1:z3+1]
        chunk = np.array(chunk, dtype=np.float32)
        
        mask_chunk = seg_obj.dataobj[x1:x2, y1:y2, z1:z3+1]
        mask_chunk = np.array(mask_chunk)
        
        # Mapping des tranches au tableau chunk (gère les bords)
        idx_z1 = 0 if z == sample["z_min"] else 0
        idx_z2 = 0 if z == sample["z_min"] else 1
        idx_z3 = -1

        slice_1 = chunk[:, :, idx_z1].copy()
        slice_2 = chunk[:, :, idx_z2].copy()
        slice_3 = chunk[:, :, idx_z3].copy()

        m1 = mask_chunk[:, :, idx_z1]
        m2 = mask_chunk[:, :, idx_z2]
        m3 = mask_chunk[:, :, idx_z3]

        # Normalisation & Masquage
        for slc, msk in zip([slice_1, slice_2, slice_3], [m1, m2, m3]):
            binary = (msk > 0).astype(np.float32)
            slc *= binary
            slc[binary > 0] = (slc[binary > 0] - sample["mean"]) / sample["std"]

        # Conversion RGB 2.5D
        img_3ch = np.stack([slice_1, slice_2, slice_3], axis=-1)

        # Redimensionnement
        img_3ch = cv2.resize(img_3ch, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # HWC -> CHW, Tensor
        img_tensor = torch.from_numpy(img_3ch).permute(2, 0, 1).float()

        if self.transform is not None:
             img_tensor = self.transform(img_tensor)

        label_tensor = torch.tensor(sample["label"], dtype=torch.float32)
        
        return img_tensor, label_tensor, sample["patient_id"]
