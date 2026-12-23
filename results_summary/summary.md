# Ket qua thuc nghiem DIP vs khong DIP

- Epochs: 15 | Cach chia: splits.csv | Don vi: %, dang trung binh ± do lech chuan qua cac seed


## Accuracy

| Model | So seed | Khong DIP | Co DIP | Chenh lech (Co - Khong) |
|---|---|---|---|---|
| Custom CNN | 3 | 81.63 ± 1.66 | 78.64 ± 2.32 | -2.99 ± 2.38 |
| MobileNetV2 | 3 | 88.36 ± 2.02 | 87.45 ± 2.75 | -0.91 ± 0.76 |
| Mini-Xception | 3 | 78.39 ± 2.96 | 75.89 ± 2.26 | -2.50 ± 1.32 |

## Macro-F1

| Model | So seed | Khong DIP | Co DIP | Chenh lech (Co - Khong) |
|---|---|---|---|---|
| Custom CNN | 3 | 80.66 ± 2.59 | 77.85 ± 1.88 | -2.81 ± 2.89 |
| MobileNetV2 | 3 | 88.19 ± 2.15 | 87.19 ± 2.90 | -1.00 ± 0.78 |
| Mini-Xception | 3 | 77.58 ± 3.26 | 75.02 ± 2.57 | -2.56 ± 0.78 |

Ghi chu: neu |chenh lech| nho hon do lech chuan thi chua du bang chung ket luan DIP tot hon.
