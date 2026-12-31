# Phân tích ngữ liệu DiCo-NLI

Sinh bằng `scripts/corpus_analysis.py`. Track 1 (EN), train + dev: 2143 cặp nguồn, 3702 dòng (kể cả chiều đảo). Mục 1–3 chỉ nhìn dữ liệu; mục 4 thêm dự đoán CV của mô hình để đo điểm mất do dịch.

## 1. Cấu trúc dữ liệu

| Quan sát | Kết quả |
|---|---:|
| Có bản đảo chiều ⇔ nhãn không phải NEGATIVE_OTHER | 2143/2143 cặp |
| Bản đảo = đổi chỗ text1/text2 của bản gốc | 1559/1559 cặp |
| Track 1, 2, 3 dùng chung tập pair_id | có |
| Cùng pair_id thì cùng nhãn ở EN, ES, EU | 2143/2143 cặp |

Hệ quả: (a) mọi cặp EQ/FWD/BWD có sẵn chiều đảo nên mô hình có thể tự kiểm tra hai chiều (đối xứng hóa); (b) chỉ cần biết dòng có bản đảo hay không là đoán đúng NEG 100%: đây là lỗ hổng của cách dựng dữ liệu, nhóm không khai thác; (c) Track 2–3 là bản dịch của Track 1 nên dịch ngược sang EN là hướng tự nhiên.

## 2. Bao nhiêu cặp giải được bằng bề mặt chữ

Nhóm hiện tượng gán bằng luật + Claude Haiku duyệt (`results/phenomena/README.md`).

| Nhóm | Cặp | Tỉ lệ | Phân bố nhãn gold |
|---|---:|---:|---:|
| SUBSET | 657 | 30.7% | EQ 11% · FWD 42% · BWD 39% · NEG 8% |
| SAME_CONTENT | 268 | 12.5% | EQ 29% · FWD 22% · BWD 27% · NEG 22% |
| NUMBER_QUANT | 238 | 11.1% | EQ 7% · FWD 33% · BWD 31% · NEG 29% |
| PARTIAL_OVERLAP/OTHER | 206 | 9.6% | EQ 6% · FWD 8% · BWD 10% · NEG 76% |
| NO_OVERLAP/SYNONYM | 200 | 9.3% | EQ 78% · FWD 6% · BWD 3% · NEG 12% |
| NO_OVERLAP/OTHER | 187 | 8.7% | EQ 6% · FWD 6% · BWD 16% · NEG 72% |
| PARTIAL_OVERLAP/SYNONYM | 173 | 8.1% | EQ 64% · FWD 10% · BWD 12% · NEG 14% |
| NO_OVERLAP/HYPERNYM | 115 | 5.4% | EQ 10% · FWD 27% · BWD 37% · NEG 25% |
| PARTIAL_OVERLAP/HYPERNYM | 96 | 4.5% | EQ 15% · FWD 29% · BWD 24% · NEG 32% |
| NEGATION | 3 | 0.1% | EQ 100% · FWD 0% · BWD 0% · NEG 0% |

Nhóm bề mặt (tập con, chỉ khác hư từ, số/lượng từ, phủ định): 1166/2143 (54%). Nhóm cần quan hệ từ vựng (đồng nghĩa, thượng/hạ danh, khác nghĩa): 977 (46%).

Trong nhóm tập con (657 cặp), EQ 11% · FWD 42% · BWD 39% · NEG 8%: cụm có thêm từ thường cụ thể hơn, nên luật 'cụm ngắn hơn ⇒ hướng entailment' đúng phần lớn nhưng không hết (EQ và NEG vẫn có).

## 3. Bất đối xứng độ dài và hướng entailment

Mọi dòng (gốc + đảo). FWD = text1 suy ra text2.

| Độ dài | Dòng | Phân bố nhãn gold |
|---|---:|---:|
| text1 ngắn hơn | 1357 | EQ 25% · FWD 4% · BWD 61% · NEG 10% |
| bằng nhau | 985 | EQ 31% · FWD 19% · BWD 19% · NEG 30% |
| text1 dài hơn | 1360 | EQ 25% · FWD 61% · BWD 4% · NEG 11% |

Trong 2142 dòng FWD/BWD, cụm dài hơn là cụm suy ra cụm kia ở 1648 dòng (77%). Độ dài là tín hiệu mạnh cho hướng, nhưng không phân biệt được entailment với EQ/NEG: khi hai cụm lệch độ dài vẫn có khoảng 25% EQ và 10% NEG.

Ghi chú: PhrasIS lấy cụm từ tiêu đề báo và chú thích ảnh, nhưng dữ liệu không ghi nguồn. Đã thử tách bằng heuristic (tên riêng, Title Case) nhưng sai nhiều vì tiêu đề báo cũng hay viết thường (vd `missiles` / `ballistic missiles`), nên không phân tích theo nguồn.

## 4. Bản dịch ES/EU → EN (NLLB-200-distilled-600M) và điểm mất do dịch

| Ngôn ngữ | Nhóm dòng | Dòng | Acc DeBERTa trên EN gốc | Acc DeBERTa trên bản dịch | Chênh |
|---|---:|---:|---:|---:|---:|
| ES | dịch khớp nguyên văn EN | 782 | 0.903 | 0.890 | -0.013 |
| ES | dịch khác EN | 2920 | 0.823 | 0.754 | -0.069 |
| EU | dịch khớp nguyên văn EN | 451 | 0.902 | 0.898 | -0.004 |
| EU | dịch khác EN | 3251 | 0.831 | 0.739 | -0.091 |

Cùng mô hình, cùng cặp, chỉ khác đầu vào (EN gốc hay bản dịch). Dòng dịch khớp nguyên văn là đối chứng: chênh ở đó gần 0 thì phần mất điểm nằm ở các dòng dịch lệch.
