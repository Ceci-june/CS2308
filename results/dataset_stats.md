# Thống kê dữ liệu DiCo-NLI (train/dev)

Đếm từ `*_participant_labeled.csv`, sinh bằng `scripts/dataset_stats.py`.

## Kích thước và số cặp nguồn

| Track | Split | Dòng | Cặp nguồn (`pair_id`) | Dòng/cặp nguồn | Dòng `__original` | Dòng `__flipped` |
|---|---|---:|---:|---:|---:|---:|
| 1 (EN) | train | 3042 | 1760 | 1.73 | 1760 | 1282 |
| 1 (EN) | dev | 660 | 383 | 1.72 | 383 | 277 |
| 2 (ES) | train | 3042 | 1760 | 1.73 | 1760 | 1282 |
| 2 (ES) | dev | 660 | 383 | 1.72 | 383 | 277 |
| 3 (EU) | train | 3042 | 1760 | 1.73 | 1760 | 1282 |
| 3 (EU) | dev | 660 | 383 | 1.72 | 383 | 277 |
| 4 (MIX) | train | 18252 | 1760 | 10.37 | 10560 | 7692 |
| 4 (MIX) | dev | 3960 | 383 | 10.34 | 2298 | 1662 |

## Phân bố nhãn

| Track | Split | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
|---|---|---:|---:|---:|---:|
| 1 | train | 802 (26.4%) | 881 (29.0%) | 881 (29.0%) | 478 (15.7%) |
| 1 | dev | 174 (26.4%) | 190 (28.8%) | 190 (28.8%) | 106 (16.1%) |
| 2 | train | 802 (26.4%) | 881 (29.0%) | 881 (29.0%) | 478 (15.7%) |
| 2 | dev | 174 (26.4%) | 190 (28.8%) | 190 (28.8%) | 106 (16.1%) |
| 3 | train | 802 (26.4%) | 881 (29.0%) | 881 (29.0%) | 478 (15.7%) |
| 3 | dev | 174 (26.4%) | 190 (28.8%) | 190 (28.8%) | 106 (16.1%) |
| 4 | train | 4812 (26.4%) | 5286 (29.0%) | 5286 (29.0%) | 2868 (15.7%) |
| 4 | dev | 1044 (26.4%) | 1140 (28.8%) | 1140 (28.8%) | 636 (16.1%) |

## Track 4 (MIX): các hướng ngôn ngữ

| Hướng (text1-text2) | train | dev |
|---|---:|---:|
| en-es | 3042 | 660 |
| en-eu | 3042 | 660 |
| es-en | 3042 | 660 |
| es-eu | 3042 | 660 |
| eu-en | 3042 | 660 |
| eu-es | 3042 | 660 |

## Chia theo cặp nguồn: train và dev có chung `pair_id` không

| Track | Số `pair_id` chung train ∩ dev |
|---|---:|
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| 4 | 0 |

## Độ dài cụm (số từ tách theo khoảng trắng)

| Track | Split | Trung bình text1 | Trung bình text2 | Lớn nhất |
|---|---|---:|---:|---:|
| 1 | train | 3.00 | 3.00 | 15 |
| 1 | dev | 2.95 | 2.97 | 10 |
| 2 | train | 3.62 | 3.63 | 13 |
| 2 | dev | 3.59 | 3.60 | 11 |
| 3 | train | 2.65 | 2.65 | 10 |
| 3 | dev | 2.57 | 2.58 | 9 |
| 4 | train | 3.09 | 3.10 | 15 |
| 4 | dev | 3.03 | 3.05 | 11 |
