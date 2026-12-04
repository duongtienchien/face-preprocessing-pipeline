"""
Doc file chia du lieu co dinh (splits.csv) dung chung cho ca 3 script train.

Dinh dang splits.csv (co dong tieu de):
    emotion,filename,split
    angry,82_8.jpg,train
    angry,125_33.jpg,test
    ...
split la mot trong: train / val / test

Dung file nay khi da chia du lieu THEO NGUOI (subject), de moi model va moi
lan chay deu dung chung mot cach chia -> so lieu so sanh duoc voi nhau.
Khong truyen --split-file thi cac script van chia ngau nhien nhu cu.
"""
import csv
import os

SPLITS = ("train", "val", "test")


def load_split_file(split_file, emotions, dataset_roots):
    """
    Tra ve (train, val, test), moi phan tu la (emotion, filename, label).
    Kiem tra moi anh trong splits.csv deu ton tai trong tat ca dataset_roots.
    """
    label_of = {e: i for i, e in enumerate(emotions)}
    parts = {s: [] for s in SPLITS}

    with open(split_file, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            emotion, filename, split = row["emotion"], row["filename"], row["split"].strip().lower()
            if emotion not in label_of:
                raise ValueError(f"Nhan la trong {split_file}: {emotion}")
            if split not in parts:
                raise ValueError(f"Gia tri split khong hop le: {split} ({emotion}/{filename})")
            for root in dataset_roots:
                path = os.path.join(root, emotion, filename)
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Anh trong {split_file} khong ton tai: {path}")
            parts[split].append((emotion, filename, label_of[emotion]))

    for s in SPLITS:
        if not parts[s]:
            raise ValueError(f"Tap {s} trong {split_file} dang rong")
    return parts["train"], parts["val"], parts["test"]


def run_suffix(seed, split_file, default_seed=42):
    """
    Hau to cho ten file weights/results. Giu nguyen ten cu khi chay mac dinh
    (seed 42, chia ngau nhien) de khong lam lech cac file da co.
    """
    suffix = ""
    if split_file:
        suffix += "_subj"
    if seed != default_seed:
        suffix += f"_s{seed}"
    return suffix
