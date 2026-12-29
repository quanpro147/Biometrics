# Tái lập JIPNet: xác thực và căn chỉnh tư thế vân tay một phần

Kho mã của **Nhóm 04**, môn Sinh trắc học (HCMUS), dùng cho Seminar 2 và đồ án cuối kỳ.

## 1. Bài báo gốc

Nhóm tái lập phương pháp **JIPNet**: một mạng lai CNN–Transformer đa nhiệm, cùng lúc **xác thực danh tính** (1:1) và **ước lượng tư thế tương đối** của cặp ảnh vân tay một phần (từ cảm biến kích thước nhỏ).

> X. Guan, Z. Pan, J. Feng, and J. Zhou, "Joint Identity Verification and Pose Alignment for Partial Fingerprints," *IEEE Transactions on Information Forensics and Security*, vol. 20, pp. 249–263, 2025, doi: 10.1109/TIFS.2024.3516566.

- Mã gốc: https://github.com/XiongjunGuan/JIPNet (giấy phép MIT)
- Bản arXiv: https://arxiv.org/abs/2405.03959

**Phạm vi tái lập dự kiến:** cốt lõi, dùng trọng số pretrained của tác giả, đánh giá trên FVC2002 DB1_A và DB3_A, so sánh với các baseline có sẵn trong mã gốc. Không tái lập được tập Hybrid DB của bài báo vì NIST SD14 đã bị NIST rút và THU Small là dữ liệu riêng. Chi tiết và lý do nằm trong báo cáo Seminar 2.

## 2. Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── configs/
│   ├── default.yaml          # đường dẫn, seed, mô hình
│   └── experiments/          # cấu hình từng thí nghiệm dự kiến            (Vinh)
├── scripts/
│   ├── check_env.py          # in thông tin môi trường                     (Quân)
│   └── download.py           # tải checkpoint + dữ liệu test               (Khoa)
├── src/
│   ├── pairs.py              # cặp genuine/impostor, chia val/test theo ngón (Khoa)
│   ├── models.py             # nạp JIPNet và baseline từ third_party/      (Hiếu)
│   ├── run_eval.py           # chạy đánh giá → results/.../scores.csv      (Kiên)
│   ├── metrics.py, plots.py  # EER, FMR/FNMR, TAR@FAR, ROC/DET            (Khoa, cuối kỳ)
│   ├── utils/seed.py         # cố định random seed                         (Kiên)
│   ├── improvements/         # cải tiến của nhóm (cuối kỳ)
│   └── experiments/          # thí nghiệm kiểm chứng hạn chế (cuối kỳ)
├── demo/                     # SCRIPT.md kịch bản video, demo.py           (Vinh)
├── docs/                     # code_mapping.md (Hiếu, Kiên), plan.md (Vinh)
├── tests/                    # kiểm thử cho phần nhóm tự viết
├── results/                  # chỉ CSV và biểu đồ, không có ảnh vân tay
└── third_party/JIPNet/       # mã gốc của tác giả, KHÔNG sửa (xem UPSTREAM.md)
```

**Phân biệt mã kế thừa và mã tự viết:**
- Toàn bộ `third_party/JIPNet/` là mã của tác giả, giữ nguyên, nguồn và commit gốc ghi trong `third_party/JIPNet/UPSTREAM.md`.
- Mọi thư mục khác là mã nhóm tự viết. Đoạn nào chép hoặc phỏng theo mã gốc thì ghi nguồn ngay trong docstring.
- Cải tiến không sửa vào `third_party/`. Nếu cần đổi bên trong mô hình thì viết lớp con hoặc wrapper trong `src/improvements/`.

## 3. Cài đặt

Môi trường chạy của nhóm: **Google Colab, GPU Tesla T4**, Python 3.13, PyTorch 2.14.1 (CUDA 13.0), timm 0.9.12. Phiên bản đầy đủ nằm trong `requirements.txt`.

Trên Colab, chọn `Runtime > Change runtime type > T4 GPU` rồi chạy trong một ô:

```python
!git clone https://github.com/quanpro147/Biometrics.git
%cd Biometrics
!pip install -q -r requirements.txt
%env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
!python scripts/check_env.py
```

Biến `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` cần thiết vì từ PyTorch 2.6, `torch.load` mặc định `weights_only=True` và không nạp được một số checkpoint của tác giả. Biến này cho phép checkpoint chạy mã khi nạp, nên chỉ dùng với trọng số tải từ nguồn của tác giả ở mục 4.

Các lệnh ở những mục sau viết cho terminal; trong ô Colab thêm `!` ở đầu lệnh (với `cd` thì dùng `%cd`).

`requirements.txt` khác bản của tác giả ở vài điểm (PyTorch của Colab, tên gói `scikit-image`, chỉ một gói OpenCV); lý do ghi ở đầu file.

## 4. Dữ liệu và trọng số

> Không commit dữ liệu sinh trắc hay trọng số mô hình. `data/` và `*.pth` đã nằm trong `.gitignore`.

| Thành phần | Nguồn | Đặt vào |
|---|---|---|
| Trọng số JIPNet và baseline | [Google Drive của tác giả](https://drive.google.com/drive/folders/1q9yopPjOFt9c9odCT1o4nheLvwrJaCu7) | `third_party/JIPNet/ckpts/<Tên mô hình>/` |
| Tập test FVC2002 DB1_A, DB3_A (cặp 160×160, đã cắt sẵn) | [Google Drive của tác giả](https://drive.google.com/drive/folders/17z14S86t9cs89rYL4_WkuJxek8Aaks1q) | `data/FVC2002_DB1A_160/`, `data/FVC2002_DB3A_160/` |
| FVC2002 bản đầy đủ (dùng DB2_A cho E7) | Tài liệu bổ sung chương 4, *Handbook of Fingerprint Recognition* (3rd ed., Springer, 2022), dẫn từ [trang FVC2002](http://bias.csr.unibo.it/fvc2002/download.asp) | `data/FVC2002/DB2_A/` |
| NIST SD302 | Đăng ký qua trang dataset request của NIST | `data/NIST_SD302/` |

### 4.1 Tải tự động

```bash
python scripts/download.py --what ckpt                        # trọng số JIPNet
python scripts/download.py --what ckpt --models JIPNet PFVNet DeepPrint DesNet AFRNet RidgeNet  # thêm baseline (cần cả PFVNet và RidgeNet)
python scripts/download.py --what fvc2002 --db DB1A DB3A      # khoảng 805 MB, giải nén vào data/
python scripts/download.py --what fvc2002 --sample --db DB1A  # bản mẫu 4000 cặp, dùng để thử nhanh
python scripts/download.py --what guide                       # hướng dẫn lấy thủ công FVC2002 bản đầy đủ, NIST SD302
```

Thêm `--dry-run` để chỉ in kế hoạch, `--overwrite` để tải lại. Script chặn đường dẫn nguy hiểm khi giải nén (zip-slip) và bỏ qua đích đã có. FVC2002 bản đầy đủ và NIST SD302 phải lấy thủ công.

### 4.2 Chia tập và sinh cặp

```bash
python -m src.pairs --db DB1A DB3A     # đọc info/*.txt, ghi data/pairs/*.csv và data/pairs/protocol.json (bản mẫu: protocol_sample1.json)
python -m src.pairs --fvc-raw data/FVC2002/DB2_A --val-ratio 0.3   # ảnh thô {ngón}_{lần lấy}, ghi data/pairs/FVC2002_DB2_A_{val,test}.csv
```

Giao thức (cấu hình trong khóa `protocol` của `configs/default.yaml`):
- **Cặp cắt sẵn của tác giả (FVC2002):** dùng nguyên cặp và nhãn trong `info/`. Tệp `info` không có mã ngón nên không chia theo ngón được; ngưỡng được chọn **chéo cơ sở dữ liệu** (chọn trên DB3_A, kiểm thử trên DB1_A và ngược lại). Mô hình được huấn luyện trên tập khác nên FVC2002 không lọt vào huấn luyện.
- **Dữ liệu thô (FVC2002 DB2_A):** chia theo ngón với seed 7, sinh cặp genuine/impostor riêng trong từng phần theo cách của bài báo (mọi cặp có thứ tự cùng ngón là genuine; ảnh đầu của mỗi cặp ghép với một lần lấy ngẫu nhiên của ngón khác làm impostor). Mã kiểm tra hai phần không trùng mã ngón và dừng nếu trùng.
- **NIST SD302:** chưa hỗ trợ. Bộ này đặt tên ảnh khác FVC và cần chia theo người; sẽ bổ sung khi nhận được dữ liệu.

Kiểm thử: `python -m pytest tests -q` (dữ liệu giả, không cần mạng).

## 5. Lệnh chạy dự kiến

Random seed: **7** (theo `configs/default.yaml`, cùng giá trị với mã gốc).

```bash
# Kiểm tra môi trường
python scripts/check_env.py

# Chạy thử mã gốc trên 4 cặp mẫu của tác giả (cần tự đặt ảnh mẫu vào third_party/JIPNet/examples/data/)
(cd third_party/JIPNet && python inference.py)
```

### 5.1 Xuất điểm so khớp

Từ **gốc kho mã**, sau khi chuẩn bị ảnh và checkpoint ở mục 4, chạy:

```bash
# Kiểm tra nhanh đường dẫn và mô hình (sau khi tải bản --sample).
python -m src.pairs --db DB1A --sample --check-size
python -m src.run_eval --model JIPNet --db DB1A --sample --device cpu

# Hai bộ đầy đủ theo cấu hình thí nghiệm E1 (có thể lọc riêng một mô hình).
python -m src.pairs --db DB1A DB3A --check-size
python -m src.run_eval --exp configs/experiments/E1_reproduce_fvc2002.yaml --model JIPNet --device cuda:0
python -m src.run_eval --exp configs/experiments/E1_reproduce_fvc2002.yaml --model AKAZE

# Hoặc chạy trực tiếp không qua --exp (dùng --device cpu nếu cần).
python -m src.run_eval --model JIPNet --db DB1A DB3A --device cuda:0
```

- `--exp` nhận tệp `configs/experiments/E*.yaml` (đọc `models`, `data.databases`, `data.sample`, `data.labels`, `input.patch_size`, `input.order`, `input.perturbation`, `output_dir`). Hiện hỗ trợ trực tiếp `E1`, `E3` (`order: as_is | swapped | both`), `E4` (xuất điểm cơ sở để phân tầng) và `E5` (`perturbation.type: center_crop_pad`, đệm viền trắng `255` để sau đảo cường độ của JIPNet thành `0.0`), kèm lọc `data.labels`. Cấu hình có khóa chưa hỗ trợ như `pose` (`E2`, dùng lại `two_way.csv` từ `src.experiments.two_way_scores` hoặc script riêng) hay `variants`/`timing` (`E9`) sẽ bị từ chối với thông báo lỗi rõ ràng.
- `--model` nhận một hoặc nhiều tên trong `JIPNet`, `PFVNet`, `DeepPrint`, `DesNet`, `AFRNet`, `AKAZE` (ghi đè `models` trong `--exp`). `--db` ghi đè `data.databases`. `--sample` / `--no-sample` ghi đè `data.sample`. Cần trọng số theo bảng ở `docs/code_mapping.md`; AKAZE chạy CPU và không cần checkpoint. Mã kiểm tra đủ trọng số của mọi mô hình trước khi bắt đầu chạy.
- `--config` mặc định là `configs/default.yaml`. `--data-dir` trỏ đến thư mục chứa `pairs/` và các thư mục ảnh. Seed 7 đọc từ cấu hình (hoặc `seed` trong `--exp`), áp dụng trước khi nạp mô hình.
- Mặc định ghi vào `results/<model>/<thời điểm UTC>/raw/`; khi có `--exp` và `output_dir` thì ghi vào `<output_dir>/raw/<model hoặc multi>_<thời điểm UTC>/`. Có thể chọn thư mục mới bằng `--out-dir`. `scores.csv` có cột `pair_id,db,model,label,score` (thêm cột `variant` khi có biến thể như `order=swapped`, `patch=128`), nhãn 1 là cùng ngón, 0 là khác ngón, `score` giữ độ chính xác gốc (điểm cao hơn ủng hộ cùng ngón). `run.json` ghi tham số, thiết bị, môi trường, thời gian, số cặp và SHA-256 của cấu hình chung, cấu hình thí nghiệm và danh sách cặp.
- Khi chạy nhiều mô hình cùng lúc, kết quả được lưu tạm ngay sau mỗi mô hình vào `scores_<model>.csv` và cập nhật `run.json` (`status: "partial"`), nên lỗi ở mô hình sau không làm mất điểm đã chạy xong; hoàn tất toàn bộ sẽ gộp thành `scores.csv` và đặt `status: "completed"`. Mã dừng khi thiếu dữ liệu, nhãn lỗi, trùng mã trong cùng bộ hoặc điểm không hợp lệ. Riêng AKAZE, nếu cặp không đủ đặc trưng hoặc đối sánh để căn chỉnh thì gán điểm cố định `-1000.0` (giữ nguyên đủ tập cặp) và ghi số lượng cùng mã cặp vào `run.json`; các mô hình khác vẫn dừng khi gặp lỗi.
- Bước này xuất điểm cho phần độ đo của Khoa. Chọn ngưỡng ACC ở DB còn lại theo `data/pairs/protocol.json`, giữ riêng kết quả mẫu. Xem [đối chiếu và giao thức](docs/code_mapping.md#5-hàm-mất-mát-so-khớp-và-đánh-giá-kiên).

Kiểm thử bằng ảnh tổng hợp, không cần tải dữ liệu hay trọng số:

```bash
python -m pytest tests/test_run_eval.py -q
```

### 5.2 Điểm và tư thế hai chiều (E3, I1, I2)

```bash
python -m src.pairs --db DB1A DB3A
python -m src.experiments.two_way_scores --device cuda:0   # khoảng 20 phút trên T4
```

Ghi p(A, B), p(B, A) và tư thế hai chiều của mọi cặp vào `results/E3_order_symmetry/raw/`. Mã ở `src/improvements/symmetric.py`, cấu hình I1 ở `configs/experiments/I1_symmetric_score.yaml`.

### 5.3 Cải tiến chính I2: đối chiếu đường vân theo tư thế

```bash
python -m src.experiments.ridge_scores --db DB1A --images data/FVC2002_DB1A_160   # cần two_way.csv của mục 5.2
python -m src.experiments.ridge_scores --db DB3A --images data/FVC2002_DB3A_160
python -m src.experiments.ridge_scores --db DB1A --images data/FVC2002_DB1A_160 --full-search --every 4
python -m src.experiments.ridge_scores --db DB3A --images data/FVC2002_DB3A_160 --full-search --every 4
python -m src.experiments.i2_ridge --external
```

I2 dùng tư thế JIPNet dự đoán để chồng hai mảnh, tinh chỉnh quanh vị trí đó, đo tương quan đường vân rồi cộng có trọng số với điểm của mạng. Phần này chạy trên CPU, không huấn luyện mạng. Ba bộ kiểm chứng ngoài phải cắt từ ảnh FVC gốc và chấm bằng GPU trước, xem `python -m src.experiments.external_pairs --help`. Bỏ `--external` nếu chưa có. Kết quả: `results/I2_pose_guided_ridge/`. Cấu hình: `configs/experiments/I2_pose_guided_ridge.yaml`.

### 5.4 Hướng đã thử I1: hiệu chỉnh quyết định theo tư thế

```bash
python -m src.experiments.i1_ablation   # cần two_way.csv của mục 5.2, dưới một phút, không cần GPU
```

Điểm đối xứng bỏ được phụ thuộc thứ tự ảnh nhưng không giảm EER; phạt điểm hoặc quét lại theo độ lệch tư thế cũng không giúp. Kết quả: `results/I1_symmetric_score/`.

### 5.5 Mở rộng: kết hợp điểm

```bash
python -m src.experiments.x1_fusion   # chỉ đọc điểm đã xuất, dưới một phút, không cần GPU
```

Mở rộng Bảng VI của bài báo, không phải cải tiến mới: cộng có trọng số điểm của JIPNet, PFVNet và A-KAZE, trọng số học trên cơ sở dữ liệu này và kiểm thử trên cơ sở dữ liệu kia. Cần các tệp điểm `<tiền tố>_<bộ>.csv` trong `data/doi_chieu_2026-12-25/` (không có trên GitHub). Kết quả: `results/X1_score_fusion/metrics.json`. Cấu hình: `configs/experiments/X1_score_fusion.yaml`.

### 5.6 Demo một cặp ảnh

```bash
python demo/demo.py --db DB1A --sample --pair-id 12          # một cặp trong bản mẫu
python demo/demo.py --db DB1A --sample --pair-id 12 --swap   # chạy thêm thứ tự ngược lại
python demo/demo.py --img1 a.png --img2 b.png                # hai ảnh bất kỳ
```

Lệnh in xác suất, quyết định theo ngưỡng (mặc định 0,5, tạm thời) và tư thế dự đoán. Ảnh chồng và tệp JSON ghi vào `demo/outputs/`, thư mục này Git bỏ qua vì chứa ảnh vân tay. Kịch bản video: [`demo/SCRIPT.md`](demo/SCRIPT.md).

## 6. Trạng thái hiện tại

- [x] Khung repo, mã gốc trong `third_party/`, `requirements.txt`, `.gitignore`
- [x] Chạy thử JIPNet với trọng số pretrained trên Colab
- [x] Script tải dữ liệu và chia tập
- [x] Bảng đối chiếu mã ↔ bài báo (`docs/code_mapping.md`)
- [x] Khung xuất điểm so khớp và kiểm thử trên dữ liệu giả
- [x] Khung demo, kịch bản video, cấu hình E1–E9, I1 và kế hoạch
- [ ] Độ đo và biểu đồ (`src/metrics.py`, `src/plots.py`)
- [ ] Chạy các thí nghiệm E1–E9
- [x] Cải tiến chính I2: đối chiếu đường vân theo tư thế (`src/improvements/ridge_match.py`, `src/experiments/i2_ridge.py`)
- [x] Hướng đã thử I1: hiệu chỉnh theo tư thế, kết quả âm (`src/improvements/symmetric.py`, `src/experiments/i1_ablation.py`)
- [x] Mở rộng: kết hợp điểm nhiều phương pháp (`src/experiments/x1_fusion.py`)
- [ ] Video demo và báo cáo cuối kỳ

Hạn nộp đồ án: 15/01/2027. Mốc từng giai đoạn và người phụ trách: [`docs/plan.md`](docs/plan.md).

## 7. Phân công

| Thành viên | Phụ trách trong repo |
|---|---|
| Quân | Khung repo, `third_party/`, môi trường (`requirements.txt`, `scripts/check_env.py`), `configs/default.yaml`, tổng hợp README |
| Khoa | `scripts/download.py`, `src/pairs.py`, mục 4 của README |
| Hiếu | `docs/code_mapping.md` (phần mô hình, tiền xử lý), khung `src/models.py` |
| Kiên | `docs/code_mapping.md` (phần loss, so khớp, đánh giá), `src/utils/seed.py`, khung `src/run_eval.py`, mục 5 của README |
| Vinh | `docs/plan.md`, `demo/SCRIPT.md` và khung `demo/demo.py`, `configs/experiments/`, mục 6 của README |

Mỗi thành viên commit phần của mình bằng tài khoản GitHub cá nhân.
