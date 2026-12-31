# Phân tích lỗi Track 1 trên CV 5 fold (train+dev)

Sinh bằng `scripts/error_analysis_cv.py`. 3702 dòng, mỗi dòng do mô hình không train trên cặp đó dự đoán (out-of-fold). ĐXH (đối xứng hóa) = trung bình p(A,B) với đảo nhãn của p(B,A). Ensemble = trung bình xác suất XLM-R và DeBERTa rồi ĐXH.

## 1. Điểm tổng (scorer của ban tổ chức)

| Hệ thống | W-F1 | SoftCons | HardCons | Accuracy |
|---|---:|---:|---:|---:|
| XLM-R | 0.7777 | 0.8499 | 0.7832 | 0.7782 |
| XLM-R+ĐXH | 0.7844 | 0.9275 | 0.8319 | 0.7855 |
| DeBERTa | 0.8359 | 0.8916 | 0.8473 | 0.8363 |
| DeBERTa+ĐXH | 0.8391 | 0.9359 | 0.8781 | 0.8395 |
| Ensemble+ĐXH | 0.8514 | 0.9480 | 0.8910 | 0.8525 |

## 2. Precision / recall theo nhãn

| Nhãn (số dòng) | XLM-R P / R | XLM-R+ĐXH P / R | DeBERTa P / R | DeBERTa+ĐXH P / R | Ensemble+ĐXH P / R |
|---|---:|---:|---:|---:|---:|
| EQ (976) | 0.75 / 0.79 | 0.75 / 0.80 | 0.85 / 0.84 | 0.86 / 0.85 | 0.84 / 0.88 |
| FWD (1071) | 0.85 / 0.85 | 0.85 / 0.85 | 0.88 / 0.88 | 0.88 / 0.89 | 0.90 / 0.90 |
| BWD (1071) | 0.85 / 0.82 | 0.85 / 0.85 | 0.87 / 0.90 | 0.88 / 0.89 | 0.89 / 0.90 |
| NEG (584) | 0.57 / 0.54 | 0.58 / 0.54 | 0.65 / 0.64 | 0.65 / 0.63 | 0.70 / 0.65 |

Ma trận nhầm DeBERTa+ĐXH (hàng = gold, cột = dự đoán):

| gold \ pred | EQ | FWD | BWD | NEG |
|---|---:|---:|---:|---:|
| EQ | 830 | 44 | 44 | 58 |
| FWD | 39 | 954 | 7 | 71 |
| BWD | 39 | 7 | 954 | 71 |
| NEG | 61 | 73 | 80 | 370 |

Lỗi 594/3702. Nhầm nhiều nhất: NEG → BWD 80 (13%); NEG → FWD 73 (12%); FWD → NEG 71 (12%); BWD → NEG 71 (12%)

Ma trận nhầm Ensemble+ĐXH (hàng = gold, cột = dự đoán):

| gold \ pred | EQ | FWD | BWD | NEG |
|---|---:|---:|---:|---:|
| EQ | 860 | 35 | 35 | 46 |
| FWD | 47 | 959 | 7 | 58 |
| BWD | 47 | 7 | 959 | 58 |
| NEG | 67 | 63 | 76 | 378 |

Lỗi 546/3702. Nhầm nhiều nhất: NEG → BWD 76 (14%); NEG → EQ 67 (12%); NEG → FWD 63 (12%); FWD → NEG 58 (11%)

## 3. Accuracy theo độ dài cụm dài hơn (số từ)

| Độ dài | Dòng | XLM-R | XLM-R+ĐXH | DeBERTa | DeBERTa+ĐXH | Ensemble+ĐXH |
|---|---:|---:|---:|---:|---:|---:|
| 1-2 | 879 | 0.776 | 0.780 | 0.846 | 0.853 | 0.863 |
| 3-4 | 2085 | 0.784 | 0.791 | 0.831 | 0.833 | 0.847 |
| 5+ | 738 | 0.766 | 0.775 | 0.840 | 0.841 | 0.856 |

## 4. Loại mất nhất quán (1559 cặp đảo chiều)

| Loại | XLM-R | XLM-R+ĐXH | DeBERTa | DeBERTa+ĐXH | Ensemble+ĐXH |
|---|---:|---:|---:|---:|---:|
| đúng cả hai chiều | 78.3% | 83.2% | 84.7% | 87.8% | 89.1% |
| nhất quán nhưng sai nhãn | 6.7% | 9.6% | 4.4% | 5.8% | 5.7% |
| cùng một nhãn ở hai chiều | 6.7% | 7.2% | 5.2% | 6.4% | 5.2% |
| một chiều bị đẩy sang NEG | 4.7% | 0.0% | 3.2% | 0.0% | 0.0% |
| không nhất quán, loại khác | 3.5% | 0.0% | 2.4% | 0.0% | 0.0% |

XLM-R, nhãn của loại 'cùng một nhãn ở hai chiều': NEG 83, FWD 15, BWD 7

DeBERTa, nhãn của loại 'cùng một nhãn ở hai chiều': NEG 76, BWD 4, FWD 1

## 5. Accuracy theo nhóm hiện tượng (đã duyệt)

Nhóm gán theo cặp nguồn (results/phenomena/), hai chiều cùng nhóm.

| Nhóm | Dòng | Phân bố gold | XLM-R | XLM-R+ĐXH | DeBERTa | DeBERTa+ĐXH | Ensemble+ĐXH |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUBSET | 1260 | FWD 42% BWD 42% EQ 12% NEG 4% | 0.894 | 0.894 | 0.903 | 0.909 | 0.913 |
| SAME_CONTENT | 477 | EQ 33% FWD 27% BWD 27% NEG 12% | 0.836 | 0.836 | 0.901 | 0.912 | 0.920 |
| NUMBER_QUANT | 406 | FWD 37% BWD 37% NEG 17% EQ 8% | 0.734 | 0.734 | 0.818 | 0.825 | 0.842 |
| NO_OVERLAP/SYNONYM | 375 | EQ 84% NEG 7% FWD 5% BWD 5% | 0.776 | 0.803 | 0.827 | 0.837 | 0.872 |
| PARTIAL_OVERLAP/SYNONYM | 322 | EQ 68% FWD 12% BWD 12% NEG 7% | 0.748 | 0.758 | 0.798 | 0.804 | 0.829 |
| PARTIAL_OVERLAP/OTHER | 255 | NEG 62% FWD 14% BWD 14% EQ 10% | 0.627 | 0.639 | 0.753 | 0.761 | 0.761 |
| NO_OVERLAP/OTHER | 239 | NEG 56% FWD 17% BWD 17% EQ 9% | 0.615 | 0.615 | 0.649 | 0.636 | 0.674 |
| NO_OVERLAP/HYPERNYM | 201 | FWD 37% BWD 37% NEG 14% EQ 12% | 0.617 | 0.652 | 0.786 | 0.776 | 0.771 |
| PARTIAL_OVERLAP/HYPERNYM | 161 | FWD 32% BWD 32% NEG 19% EQ 17% | 0.547 | 0.571 | 0.733 | 0.696 | 0.714 |
| NEGATION | 6 | EQ 100% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## 6. So sánh XLM-R+ĐXH với DeBERTa+ĐXH (theo dòng)

| Ô | Dòng | Tỉ lệ | Ensemble đúng |
|---|---:|---:|---:|
| cả hai đúng | 2700 | 72.9% | 2700 |
| chỉ XLM-R+ĐXH đúng | 208 | 5.6% | 96 |
| chỉ DeBERTa+ĐXH đúng | 408 | 11.0% | 356 |
| cả hai sai | 386 | 10.4% | 4 |

Theo nhóm hiện tượng (số dòng mỗi ô):

| Nhóm | cả hai đúng | chỉ XLM-R+ĐXH đúng | chỉ DeBERTa+ĐXH đúng | cả hai sai |
|---|---:|---:|---:|---:|
| SUBSET | 1088 | 39 | 57 | 76 |
| SAME_CONTENT | 387 | 12 | 48 | 30 |
| NUMBER_QUANT | 272 | 26 | 63 | 45 |
| NO_OVERLAP/SYNONYM | 277 | 24 | 37 | 37 |
| PARTIAL_OVERLAP/SYNONYM | 225 | 19 | 34 | 44 |
| PARTIAL_OVERLAP/OTHER | 140 | 23 | 54 | 38 |
| NO_OVERLAP/OTHER | 114 | 33 | 38 | 54 |
| NO_OVERLAP/HYPERNYM | 117 | 14 | 39 | 31 |
| PARTIAL_OVERLAP/HYPERNYM | 74 | 18 | 38 | 31 |
| NEGATION | 6 | 0 | 0 | 0 |

Ô 'cả hai sai', gold → dự đoán DeBERTa+ĐXH nhiều nhất: NEG → BWD 61; NEG → EQ 47; NEG → FWD 46; FWD → NEG 43; BWD → NEG 43

## 7. Đối xứng hóa sửa được gì (cặp đảo chiều: loại trước → sau)


**XLM-R** (chỉ các cặp đổi loại):

| Trước ĐXH | Sau ĐXH | Số cặp |
|---|---:|---:|
| một chiều bị đẩy sang NEG | đúng cả hai chiều | 38 |
| không nhất quán, loại khác | đúng cả hai chiều | 29 |
| một chiều bị đẩy sang NEG | cùng một nhãn ở hai chiều | 29 |
| không nhất quán, loại khác | nhất quán nhưng sai nhãn | 25 |
| cùng một nhãn ở hai chiều | nhất quán nhưng sai nhãn | 13 |
| cùng một nhãn ở hai chiều | đúng cả hai chiều | 9 |
| một chiều bị đẩy sang NEG | nhất quán nhưng sai nhãn | 7 |
| không nhất quán, loại khác | cùng một nhãn ở hai chiều | 1 |

Theo dòng: sai → đúng 91, đúng → sai 64. Dòng NEG (không có chiều đảo): sai → đúng 14, đúng → sai 18

**DeBERTa** (chỉ các cặp đổi loại):

| Trước ĐXH | Sau ĐXH | Số cặp |
|---|---:|---:|
| một chiều bị đẩy sang NEG | cùng một nhãn ở hai chiều | 24 |
| một chiều bị đẩy sang NEG | đúng cả hai chiều | 23 |
| không nhất quán, loại khác | đúng cả hai chiều | 22 |
| không nhất quán, loại khác | nhất quán nhưng sai nhãn | 16 |
| cùng một nhãn ở hai chiều | đúng cả hai chiều | 3 |
| một chiều bị đẩy sang NEG | nhất quán nhưng sai nhãn | 3 |
| cùng một nhãn ở hai chiều | nhất quán nhưng sai nhãn | 2 |

Theo dòng: sai → đúng 64, đúng → sai 52. Dòng NEG (không có chiều đảo): sai → đúng 16, đúng → sai 17
