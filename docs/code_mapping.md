# Đối chiếu mã nguồn JIPNet với bài báo

Mã gốc: `third_party/JIPNet/` (commit `40d8445`, xem `UPSTREAM.md`). Số công thức, hình, bảng và mục lấy theo arXiv 2405.03959v4. Đường dẫn trong các bảng tính từ `third_party/JIPNet/`. Nội dung rút ra từ việc đọc mã, chưa kiểm chứng bằng cách chạy.

## 1. Tiền xử lý (Hiếu)

| Thành phần | File / hàm | Bài báo | Ghi chú |
|---|---|---|---|
| Căn chỉnh cặp ảnh đầy đủ | `make_data/affine_pairs.py`: `affine_pairs` | Mục IV-A | VeriFinger và RANSAC. Lớp bọc VeriFinger không được công bố. |
| Mặt nạ vùng vân | `make_data/extract_mask.py`: `feature_extraction` | Mục IV-A | Phân đoạn theo độ nhất quán hướng vân, rồi co bằng phần tử 90×90. |
| Cắt cặp ảnh partial | `make_data/generate_patch.py`: `make_data`, `generate_pos`, `cut_patch` | Mục IV-A, IV-B | Góc ngẫu nhiên trong ±180°, genuine và impostor tỉ lệ 1:1. |
| Nhãn tư thế | `data_loader.py`: `load_dataset_train.__getitem__`, `reverse_info` | Công thức (6) | `[cos, sin, tx, ty]` của ảnh 2 so với ảnh 1. |
| Chuẩn hóa đầu vào JIPNet | `inference.py`, `data_loader.py` | không nêu | `(255 - I) / 255`. |

## 2. Mô hình JIPNet (Hiếu)

| Thành phần | File / hàm | Bài báo | Ghi chú |
|---|---|---|---|
| Mạng tổng | `models/JIPNet.py`: `JIPNet.forward` | Hình 3, Bảng I | Nối hai ảnh theo chiều batch để dùng chung trọng số. |
| Stem, Stage 1 | `models/Enhancer.py`: `EnhancerEncoder` | Mục III-A | 3 tầng, mỗi tầng 2 khối FE; đầu ra 256×20×20. |
| Khối FE | `models/Enhancer.py`: `BaseBlock` | Hình 3 | Conv 1×1, depthwise 3×3, GELU, channel attention, FFN. |
| Stage 2 | `models/ResNet.py`: `ResBlock` | Bảng I | 4 khối, 264 kênh. |
| Mã hóa vị trí | `models/ViT/utils/position_encoding.py`: `PositionEncodingSine` | Công thức (1) | Tọa độ đánh số từ 1. |
| Lớp SA/CA | `models/ViT/module/transformer.py`: `LoFTREncoderLayer`, `LocalFeatureTransformer` | Công thức (2), Hình 3 | Stage 3 có 8 cặp SA/CA, 6 đầu. |
| Attention | `models/ViT/module/linear_attention.py`: `LinearAttention` | Công thức (3) | Xem mục 3. |
| Patch merging | `models/ViT/utils/merge.py`: `PatchMerging` | Mục III-B | 400 token × 264 thành 100 token × 384. |
| Stage 4-C | `models/ViT/ViT_reg_cla.py`: `local_transformer_cla`, `ClassificationHead` | Công thức (4) | 4 cặp SA/CA, 12 đầu; sigmoid ở `JIPNet.forward`. |
| Stage 4-R | `models/ViT/ViT_reg_cla.py`: `local_transformer_align`, `AlignHead` | Công thức (5) | Cùng cấu trúc, trọng số riêng. |

## 3. Chỗ mã khác bài báo hoặc bài báo không nêu (phần mô hình)

| Chi tiết | File / hàm | Ghi chú |
|---|---|---|
| Linear attention, không có softmax | `JIPNet.__init__` (`attention='linear'`) | Công thức (3) viết softmax attention. |
| Cross-attention tuần tự | `LocalFeatureTransformer.forward` | Ảnh 2 nhận đặc trưng ảnh 1 đã cập nhật, nên đổi thứ tự ảnh có thể đổi điểm. |
| Giảm mẫu bằng conv 2×2 bước 2 | `EnhancerEncoder.__init__` | Bài báo vẽ conv 3×3. |
| `beta`, `gamma` khởi tạo bằng 0 | `BaseBlock` | Bài báo không nêu. |
| FFN nhận đầu vào nối `2d → 2d → d` | `LoFTREncoderLayer` | Hình 3 có phép nối, không nêu kích thước. |
| Head chạy MLP từng token rồi mới pooling | `ClassificationHead`, `AlignHead` | Thứ tự khác cách viết ở công thức (4), (5). |
| Nhánh 4-R luôn được tính | `ViT_reg_cla.forward` | Bài báo nói có thể cắt bỏ khi suy luận. |

## 4. Baseline (Hiếu)

Nạp qua `src/models.py`. Cấu hình nạp chép theo các script `inference_*.py` của tác giả.

| Tên | Lớp mô hình | Trọng số cần có trong `ckpts/` | Ảnh vào mạng so khớp |
|---|---|---|---|
| JIPNet | `models/JIPNet.py`: `JIPNet` | `JIPNet/best.pth` | `(255 - I)/255` |
| PFVNet | `PFVNet_CompareNet.py`: `CompareNet` | `PFVNet/best.pth`, `PFVNet/alignnet.pth`, `RidgeNet/best.pth` | ảnh đã tăng cường, ảnh 2 đã căn |
| DeepPrint | `DeepPrint.py`: `DeepPrint_stn` | `DeepPrint/best.pth.tar`, `alignnet.pth`, `RidgeNet/best.pth` | xem ghi chú |
| DesNet | `PatchMatching.py`: `DesNet` | `DesNet/best.pth`, `alignnet.pth`, `RidgeNet/best.pth` | ảnh gốc đã căn, đệm 200×200, chuẩn hóa về [-1, 1] |
| AFRNet | `AFRNet.py`: `AFRNet` | `AFRNet/best.pth`, `alignnet.pth`, `RidgeNet/best.pth` | ảnh gốc đã căn, đệm 224×224, chuẩn hóa về [-1, 1], 3 kênh |
| AKAZE | `other_models/AKAZE/match.py`: `matchDes` | không có | ảnh qua CLAHE |

Ở các baseline học sâu, RidgeNet tăng cường ảnh rồi AlignNet ước lượng tư thế từ ảnh đã tăng cường.

Ghi chú cho người viết phần đánh giá:

- `inference_DeepPrint.py` căn chỉnh `enh2` nhưng lại trích đặc trưng từ `input1`, `input2` chưa tăng cường và chưa căn. Cần quyết định giữ nguyên mã gốc hay sửa trong wrapper trước khi báo cáo số liệu DeepPrint.
- `PFVNet/PFVNet.py` có lớp `PFVNet` gộp sẵn, nhưng script của tác giả không dùng nó (lớp này bỏ bước chuẩn hóa cos, sin). `src/models.py` làm theo script.
- `scripts/download.py` chỉ tải trọng số RidgeNet khi có tên `RidgeNet` trong `--models`.

## 5. Loss, so khớp, đánh giá (Kiên)

TODO.
