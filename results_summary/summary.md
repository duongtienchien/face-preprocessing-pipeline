# Ket qua thuc nghiem DIP vs khong DIP

- Epochs: 15 | Cach chia: random | Don vi: %, dang trung binh ± do lech chuan qua cac seed


## Accuracy

| Model | So seed | Khong DIP | Co DIP | Chenh lech (Co - Khong) |
|---|---|---|---|---|
| Custom CNN | 3 | 77.75 ± 3.45 | 77.67 ± 3.40 | -0.08 ± 6.70 |
| MobileNetV2 | 3 | 87.86 ± 1.35 | 88.27 ± 0.98 | +0.40 ± 2.29 |
| Mini-Xception | 3 | 75.73 ± 1.06 | 76.13 ± 3.35 | +0.41 ± 3.73 |

## Macro-F1

| Model | So seed | Khong DIP | Co DIP | Chenh lech (Co - Khong) |
|---|---|---|---|---|
| Custom CNN | 3 | 76.95 ± 3.76 | 77.41 ± 3.16 | +0.45 ± 6.78 |
| MobileNetV2 | 3 | 87.64 ± 1.44 | 88.04 ± 0.97 | +0.40 ± 2.35 |
| Mini-Xception | 3 | 74.92 ± 1.42 | 75.64 ± 2.88 | +0.72 ± 3.64 |

Ghi chu: neu |chenh lech| nho hon do lech chuan thi chua du bang chung ket luan DIP tot hon.
