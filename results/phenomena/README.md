# Nhóm hiện tượng ngôn ngữ, Track 1 (EN)

Gán cho 2143 cặp nguồn (`pair_id`) của train + dev, một nhóm mỗi cặp, hai chiều dùng chung. Dùng ở mục 5–6 của `results/error_analysis_cv.md`. Nhãn do luật và mô hình (Claude Haiku) gán, **không phải người gán**; người gán chưa kiểm.

## Quy trình

1. **Luật** (`scripts/phenomena.py`): chỉ nhìn `text1`/`text2` của chiều `__original`, không nhìn nhãn gold. Theo thứ tự ưu tiên: `NEGATION` → `NUMBER_QUANT` → `SAME_CONTENT` → `SUBSET` → `PARTIAL_OVERLAP` → `NO_OVERLAP` (định nghĩa ở đầu script). Kết quả: `rule_labels.csv`.
2. **Lượt 1, Haiku duyệt nhóm** (`review/chunk_<k>.csv` → `review/out_<k>.csv`, 5 phần, không kèm nhãn gold): sửa nhóm khi luật áp sai định nghĩa, ghi lý do; với hai nhóm chồng lấn thì gán thêm quan hệ từ vựng `SYNONYM` / `HYPERNYM` / `OTHER`. Sửa 213/2143 cặp (9.9%), cả 213 có note (cột `group_note`). Lỗi luật hay gặp: giới từ chưa tính là hư từ, `US`/`U.S.`, năm hoặc số trong tên riêng, `any`, số nhiều bất quy tắc.
3. **Lỗi đã phát hiện ở lượt 1:** file train xếp theo nhãn nên mỗi phần gần như chỉ một nhãn gold (phần 0 toàn BWD, 1 toàn EQ, 2 toàn FWD, 3 toàn NEG). Haiku không thấy nhãn, nhưng quan hệ có thể bị mồi theo ngữ cảnh (phần toàn EQ ra 74% SYNONYM). Nhóm bề mặt giữ lượt 1; quan hệ chấm lại.
4. **Lượt 2, quan hệ** (`review/rel_chunk_<k>.csv` → `rel_out_<k>.csv`): 977 cặp chồng lấn xáo trộn (seed 2027), 3 phần. Trùng lượt 1 ở 757 cặp (77.5%).
5. **Lượt 3, cặp tranh chấp** (`review/rel3_chunk_<k>.csv` → `rel3_out_<k>.csv`): 220 cặp lượt 1 ≠ lượt 2, xáo trộn (seed 2028), không cho xem nhãn hai lượt trước, bắt ghi độ chắc chắn và note lý do (từ nào khác, vì sao chọn, quan hệ nào cũng hợp lý). 171/220 tự đánh giá `low`.
6. **Ghép** (`scripts/phenomena.py --merge` → `phenomena_track1.csv`): quan hệ cuối = đa số 3 lượt; cả 3 khác nhau thì lấy lượt 3.

## Kết quả

| Nhóm | Cặp |
|---|---:|
| SUBSET | 657 |
| NO_OVERLAP | 502 |
| PARTIAL_OVERLAP | 475 |
| SAME_CONTENT | 268 |
| NUMBER_QUANT | 238 |
| NEGATION | 3 |

Quan hệ (977 cặp chồng lấn): OTHER 393, SYNONYM 373, HYPERNYM 211. Đồng thuận: 2/2 lượt 757, 2/3 lượt 203, 1/3 lượt 17.

## Cột của `phenomena_track1.csv`

`pair_id`, `rule_group` (luật), `group` (sau duyệt), `group_note` (lý do khi sửa), `relation` (cuối), `relation_agreement` (2/2, 2/3, 1/3), `relation_round1..3`, `relation_confidence` và `relation_note` (chỉ cặp đi lượt 3).

## Hạn chế

- Quan hệ từ vựng là nhãn nhiễu: hai lượt độc lập chỉ trùng 77.5%, các ca tranh chấp phần lớn được chính mô hình đánh giá là không chắc. Kết quả theo quan hệ nên đọc như xu hướng, không như số chính xác.
- Quan hệ từ vựng tương quan mạnh với nhãn gold (SYNONYM phần lớn là EQ, OTHER phần lớn là NEG), nên accuracy theo quan hệ một phần phản ánh accuracy theo nhãn.
- `NEGATION` chỉ 3 cặp, không đủ để kết luận.
