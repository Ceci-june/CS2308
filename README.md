# Mã nguồn đồ án CS2308: Phân loại quan hệ suy luận có hướng giữa hai cụm từ

SemEval-2027 Task 2 (DiCo-NLI), dữ liệu Anh, Tây Ban Nha, Basque. Giảng viên hướng dẫn: Nguyễn Trọng Chỉnh.

| MSHV | Học viên |
|---|---|
| 26848105 | Bùi Anh Kiệt |
| 250101078 | Lê Thị Phương Vy |
| 26848116 | Đặng Quốc Lộc |
| 250101058 | Nguyễn Hoàng Sơn |

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `scripts/` | Mã của nhóm: Các mô hình, cách chấm, phân tích và vẽ hình |
| `results/` | Xác suất dự đoán của từng mô hình, bảng điểm, hình |
| `data/organizers/` | Dữ liệu train, dev và chương trình chấm điểm của ban tổ chức, giữ nguyên bản (giấy phép GPL-3.0) |

## Chạy lại kết quả, không cần GPU

Cần Python 3.12. Chạy trong thư mục này:

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -X utf8 scripts/evaluate.py deberta-v3-large-nli-tf457 --decode sym --no-log
```

Lệnh cuối chấm DeBERTa-v3-large NLI có đối xứng hóa trên Track 1, ra Weighted F1 0,8391, SoftCons 0,9359, HardCons 0,8781.
Thay tên bằng một thư mục khác trong `results/probs/` để chấm mô hình khác; bỏ `--decode sym` để xem điểm trước đối xứng hóa.

## Thực nghiệm và mã tương ứng

| Thực nghiệm | Mã | Kết quả trong `results/` |
|---|---|---|
| Thống kê dữ liệu | `dataset_stats.py`, `corpus_analysis.py` | `dataset_stats.md`, `corpus_analysis.md` |
| TN1: Các họ phương pháp | `evaluate.py`, `offline_bootstrap.py` | `results.csv`, `offline/bootstrap_systems.csv`, `bootstrap_diffs.csv` |
| TN2: Nhất quán và đúng | `offline_bootstrap.py`, `offline_figures.py` | `offline/figures/fig_tn2_soft_vs_f1.png` |
| TN3: Đa ngôn ngữ | `offline_bootstrap.py`, `offline_figures.py` | `offline/figures/fig_tn3_main.png`, `offline/langpairs_track4.csv` |
| TN4: Cách hỏi LLM, giả thuyết H1 đến H3 | `offline_llm_hypotheses.py` | `offline/h1_*.csv`, `h2_*.csv`, `h3_*.csv` |
| TN5: Phân tích lỗi | `error_analysis_cv.py`, `phenomena.py` | `error_analysis_cv.md`, `offline/figures/fig_tn5_phenomena.png` |

Chạy lại toàn bộ phân tích theo thứ tự:

```
python -X utf8 scripts/dataset_stats.py
python -X utf8 scripts/corpus_analysis.py
python -X utf8 scripts/error_analysis_cv.py
python -X utf8 scripts/ensemble.py
python -X utf8 scripts/offline_bootstrap.py --workers 4     # khoảng 10 phút với 8 workers; thêm --draws 100 để thử nhanh
python -X utf8 scripts/offline_llm_hypotheses.py
python -X utf8 scripts/offline_figures.py
```

## Các mô hình

| Thư mục trong `results/probs/` | Mô hình | Mã | Track |
|---|---|---|---|
| `rule-subset` | Luật tập con từ | `baseline_rule.py` | 1 đến 4 |
| `zs-deberta-v3-large-nli` | Zero-shot NLI | `zeroshot_nli.py` | 1 đến 4 |
| `xlmr-large`, `xlmr-large-tf457` | XLM-R-large đọc văn bản gốc | `train_cls.py` | 1; 2 đến 4 |
| `deberta-v3-large-nli-tf457`, `...-mt` | DeBERTa-v3-large NLI, tiếng Anh gốc; bản dịch | `train_cls.py` | 1; 2 đến 4 |
| `deberta-v3-large-raw-tf457` | DeBERTa-v3-large chưa học NLI | `train_cls.py` | 1 |
| `post-dx-avg` | Ensemble hai encoder | `ensemble.py` | 1 đến 4 |
| `llm-qwen3-8b-zs`, `-fs8`, `-yn` | Qwen3-8B: 4 lựa chọn; thêm 8 ví dụ; hỏi tách Yes/No | `llm_score.py` | 1 đến 4 (`-fs8` chỉ Track 1) |

Mỗi file `track<N>_cv.csv` có xác suất 4 nhãn cho (A, B) ở các cột `p_*` và cho (B, A) ở các cột `r_*`. Mọi dự đoán của
mô hình có huấn luyện là out-of-fold: 5 fold trên train và dev, chia theo cặp nguồn (`results/folds.csv`).

## Chạy lại mô hình, cần GPU

Cài PyTorch hợp với GPU, rồi `pip install -r requirements-model.txt`. Kết quả ghi đè vào `results/probs/<tên>/`; đặt biến
môi trường `DICO_RESULTS` thành thư mục khác nếu muốn giữ số liệu nộp kèm.

```
# Encoder fine-tune, learning rate 1e-5, batch 16
python scripts/train_cls.py --run deberta-v3-large-nli-tf457 --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli --track 1 --folds 0 1 2 3 4 --epochs 4
python scripts/train_cls.py --run deberta-v3-large-nli-tf457-mt --model MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli --track 2 --folds 0 1 2 3 4 --epochs 4 --mt results/mt/nllb-200-distilled-600M.csv
python scripts/train_cls.py --run xlmr-large --model xlm-roberta-large --track 1 --folds 0 1 2 3 4 --epochs 8

# Zero-shot NLI (chạy được trên CPU) và Qwen3-8B
python scripts/zeroshot_nli.py --track 1
python scripts/llm_score.py --run llm-qwen3-8b-yn --variant yn --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --track 1 --batch-size 16

# Dịch ES/EU sang EN; bản dịch đã có sẵn trong results/mt/
python scripts/translate_mt.py
```

Cấu hình đầy đủ của từng lần chạy nằm ở `track<N>_train_info.json` và `track<N>_run_info.json` cạnh file xác suất. XLM-R-large
dùng 8 epoch ở Track 1 đến 3 và 4 epoch ở Track 4. Encoder chạy trên Kaggle (Tesla T4), khoảng 12 đến 20 phút mỗi fold ở
Track 1 đến 3 và khoảng 1 giờ mỗi fold ở Track 4.

## Ghi chú về số liệu

- Điểm do chương trình chấm của ban tổ chức tính. Các file `*_reference.csv` chỉ dùng để chấm, không đưa vào mô hình.
- Các encoder chạy với transformers 4.57.3, riêng `xlmr-large` (Track 1) chạy với 5.16.1. Fine-tune DeBERTa-v3 bằng 5.16.1
  trên Kaggle thì mô hình không học được, vì vậy phiên bản được ghim.
- XLM-R-large không ổn định khi huấn luyện: Một số fold ở Track 2 đến 4 chỉ đoán một nhãn hoặc gần như không học. Điểm
  chính vẫn tính đủ 5 fold. Trong `offline/`, cột `scope` có thêm phạm vi chỉ gồm các fold học được.
- Khoảng tin cậy 95% là bootstrap ghép cặp theo cặp nguồn (2000 lượt, seed 2027). Mỗi fold huấn luyện một seed (42), nên
  khoảng này không phản ánh ngẫu nhiên khi huấn luyện.
- Nhóm hiện tượng ở TN5 do luật và Claude Haiku gán, chưa có người kiểm. Quy trình ở `results/phenomena/README.md`.

## Nguồn

| | Nguồn |
|---|---|
| Dữ liệu và chương trình chấm | https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI |
| Trang cuộc thi | https://www.codabench.org/competitions/18038/ |
| DeBERTa-v3-large NLI | HuggingFace `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| DeBERTa-v3-large, XLM-R-large | HuggingFace `microsoft/deberta-v3-large`, `xlm-roberta-large` |
| Qwen3-8B, NLLB-200 | HuggingFace `Qwen/Qwen3-8B`, `facebook/nllb-200-distilled-600M` |
