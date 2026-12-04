"""
Tao splits.csv chia train/val/test THEO NGUOI (subject): moi nguoi chi nam o dung 1 tap.

Can biet cach doc ma nguoi tu ten file. Truyen bang regex co 1 nhom ( ):
    python make_splits.py --subject-regex "^(\\d+)_"        # vd 82_8.jpg -> nguoi "82"
    python make_splits.py --subject-regex "^A[FM](\\d+)"    # vd ten KDEF goc AF01ANS.JPG -> "01"

Hoac dung file anh xa ten anh -> nguoi (cot: filename,subject):
    python make_splits.py --subject-map subjects.csv

Chay xong se in thong ke de kiem tra. Neu so nguoi qua it/qua nhieu so voi thuc te
(KDEF goc co 70 nguoi) thi regex dang sai, dung dung file nay.
"""
import argparse
import csv
import os
import random
import re

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="XuLyAnh_dataset/dataset_no_dip")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--subject-regex")
    g.add_argument("--subject-map")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="splits.csv")
    args = ap.parse_args()

    mapping = None
    if args.subject_map:
        with open(args.subject_map, newline="", encoding="utf-8") as f:
            mapping = {r["filename"]: r["subject"] for r in csv.DictReader(f)}
    pattern = re.compile(args.subject_regex) if args.subject_regex else None

    items, unmatched = [], []
    for emotion in EMOTIONS:
        folder = os.path.join(args.dataset, emotion)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(EXTS):
                continue
            if mapping is not None:
                subj = mapping.get(fn)
            else:
                m = pattern.search(fn)
                subj = m.group(1) if m else None
            if subj is None:
                unmatched.append(f"{emotion}/{fn}")
            else:
                items.append((emotion, fn, subj))

    if unmatched:
        print(f"LOI: {len(unmatched)} anh khong xac dinh duoc nguoi, vd: {unmatched[:5]}")
        raise SystemExit(1)

    subjects = sorted({s for _, _, s in items})
    random.Random(args.seed).shuffle(subjects)
    n_test = max(1, round(len(subjects) * args.test))
    n_val = max(1, round(len(subjects) * args.val))
    split_of = {s: "test" for s in subjects[:n_test]}
    split_of.update({s: "val" for s in subjects[n_test:n_test + n_val]})
    split_of.update({s: "train" for s in subjects[n_test + n_val:]})

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["emotion", "filename", "split", "subject"])
        for e, fn, s in items:
            w.writerow([e, fn, split_of[s], s])

    print(f"So nguoi: {len(subjects)} | train {len(subjects) - n_test - n_val} / val {n_val} / test {n_test}")
    imgs_per_subj = len(items) / len(subjects)
    print(f"Trung binh {imgs_per_subj:.1f} anh / nguoi")
    print(f"{'nhan':10s} {'train':>6s} {'val':>5s} {'test':>5s}")
    for e in EMOTIONS:
        c = {sp: sum(1 for x in items if x[0] == e and split_of[x[2]] == sp) for sp in ("train", "val", "test")}
        print(f"{e:10s} {c['train']:6d} {c['val']:5d} {c['test']:5d}")
    print(f"Da luu: {args.out}")
    if imgs_per_subj < 3:
        print("CANH BAO: moi nguoi chi co rat it anh -> regex co the KHONG phai ma nguoi. Kiem tra lai!")


if __name__ == "__main__":
    main()
