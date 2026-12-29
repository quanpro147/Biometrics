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

## 5. Hàm mất mát, so khớp và đánh giá (Kiên)

Với một cặp ảnh, mô hình trả về điểm cùng ngón `p` và bốn giá trị mô tả tư thế tương đối. Hai nhánh tác động lên bộ trích đặc trưng qua hàm mất mát chung. Nhánh phân loại cho điểm ngay trên đặc trưng của cặp ảnh. Phép căn ảnh để minh họa diễn ra sau đó. Các liên kết dưới đây trỏ đến bản mã tác giả mà nhóm lưu trong kho. [Nguồn và phiên bản](../third_party/JIPNet/UPSTREAM.md) · [Bài báo, mục III–V](https://arxiv.org/html/2405.03959v4)

### 5.1. Đối chiếu công thức với mã gốc

| Thành phần | Bài báo | File và hàm | Đầu vào, cách xử lý và đầu ra |
|---|---|---|---|
| Nhãn | IV-A, IV-B | [`make_data/generate_patch.py · make_data`](../third_party/JIPNet/make_data/generate_patch.py#L149-L249), [`data_loader.py · load_dataset_train.__getitem__`](../third_party/JIPNet/data_loader.py#L125-L177) | Hai lần lấy vân tay cùng ngón có `y=1`, khác ngón có `y=0`. Mã trả `[y, 1-y]`. Khi huấn luyện, `target[:, 0:1]` lấy nhãn cùng ngón. |
| Tư thế đích | (5)–(6) | [`data_loader.py · reverse_info`](../third_party/JIPNet/data_loader.py#L96-L103), [`__getitem__`](../third_party/JIPNet/data_loader.py#L157-L170) | Chuyển hai bộ thông tin cắt ảnh thành `[cos θ, sin θ, tx, ty]`. Loader trả tọa độ theo thứ tự x, y sau khi đọc hàng, cột. |
| Điểm xác thực | (4), III-C | [`ViT_reg_cla.forward`](../third_party/JIPNet/models/ViT/ViT_reg_cla.py#L183-L193), [`JIPNet.forward`](../third_party/JIPNet/models/JIPNet.py#L84-L95) | Nhánh phân loại nối đặc trưng cặp ảnh theo chiều kênh. Đầu ra qua sigmoid một lần thành `p`. Nhánh căn chỉnh trả vector riêng `[r_c, r_s, tx, ty]`. |
| Phân loại | (8) | [`loss.py · BinaryFocalLoss.forward`](../third_party/JIPNet/loss.py#L21-L56) | Nhận `p` và `y`. Với `y=1`, hệ số trước âm log là `0.2(1-p)²`. Với `y=0`, hệ số là `0.8p²`. Mã cộng `1e-9` trong log rồi lấy trung bình trên cả batch. Đầu vào đã qua sigmoid. Áp dụng sigmoid lần nữa sẽ thu hẹp miền điểm. |
| Xoay và tịnh tiến | (6), (9) | [`loss.py · CompareAlignLoss.forward`](../third_party/JIPNet/loss.py#L65-L99) | Chia hai phần tử đầu cho `sqrt(r_c²+r_s²)+1e-6`. Giữ hai độ dịch theo pixel. Nhân tổng sai số bình phương của cos/sin với 0.99 và tổng sai số bình phương của hai độ dịch với 0.01. |
| Ghép hai nhiệm vụ | (7) | [`loss.py · CompareAlignLoss`](../third_party/JIPNet/loss.py#L59-L107) và [`train_JIPNet.py · train`](../third_party/JIPNet/train_JIPNet.py#L111-L129) | Đặt `e_i` là sai số tư thế từng cặp ở dòng trên. `L_reg = Σ(y_i e_i)/(Σy_i + 1e-6)`. Tổng loss là `L_cla + 0.002 L_reg`. Mã trả một tensor để lan truyền ngược và hai số để ghi log. |
| Phân đoạn khi tiền huấn luyện | (10), III-A, V-A | [`models/JIPNet.py · JIPNet.__init__`](../third_party/JIPNet/models/JIPNet.py#L41-L55), [README của tác giả](../third_party/JIPNet/README.md#L94-L112) | Bài báo dùng ảnh nhị phân VeriFinger làm đích và focal loss phân đoạn. Script huấn luyện cặp chỉ nạp trọng số encoder nếu chỉ định đường dẫn. Kho này chưa cung cấp trọn quy trình huấn luyện (10). |
| Tối ưu | V-A | [`train_JIPNet.py · train`](../third_party/JIPNet/train_JIPNet.py#L63-L153), [`__main__`](../third_party/JIPNet/train_JIPNet.py#L275-L286) | `train()` → dự đoán → tính loss → xóa gradient cũ → lan truyền ngược → AdamW. Lịch cosine cập nhật cuối mỗi epoch. Lưu trọng số khi `epoch > số_epoch - 6`, nghĩa là các chỉ số 11–15 với 16 epoch. |
| Kiểm định | V-A, V-C | [`train_JIPNet.py · train`](../third_party/JIPNet/train_JIPNet.py#L155-L192) | `eval()` và `no_grad()`, tính trung bình các giá trị loss theo batch. Đây là kiểm định trong khi huấn luyện. Các số đo xác thực trong Bảng V cần tính riêng từ điểm và nhãn. |
| So khớp khi suy luận | (4), (6), V-C, V-D | [`inference.py · __main__`](../third_party/JIPNet/inference.py#L101-L143), [`norm_pred`](../third_party/JIPNet/inference.py#L27-L41), [`models/utils.py · AffinePatch.forward`](../third_party/JIPNet/models/utils.py#L27-L68) | Ảnh xám được đảo cường độ rồi chia 255. Script lấy điểm, chuẩn hóa tư thế và căn ảnh thứ hai để vẽ. Dòng ghi điểm làm tròn tới 2 chữ số thập phân. |

### 5.2. Những điểm ảnh hưởng đến tái lập

- **Tại sao chỉ lấy tư thế của cặp cùng ngón?** Hai ảnh khác ngón không có tư thế tương đối đúng để giám sát. Nếu một batch có một cặp cùng ngón với sai số 4 và một cặp khác ngón với sai số 9, loss tư thế xấp xỉ 4. Nếu tất cả đều khác ngón và đầu vào hữu hạn, tử số bằng 0. Hằng số nhỏ ở mẫu tránh phép chia 0/0. Đây là ví dụ tính tay.
- **Tại sao có hai trọng số?** Trong (9), thành phần xoay dùng cos/sin, còn độ dịch tính theo pixel nên có thang giá trị khác. Hệ số 0.99 điều chỉnh tương quan xoay và dịch. Hệ số 0.002 của (7) điều chỉnh mức đóng góp của cả nhánh tư thế vào loss chung. Focal loss giảm đóng góp của cặp dễ. Đây là diễn giải tác dụng của công thức.
- **Đổi thứ tự ảnh có ý nghĩa gì?** [Bộ nạp](../third_party/JIPNet/data_loader.py#L136-L157) đổi cả đường dẫn lẫn thông tin tư thế với xác suất 0.5 lúc train. Nhãn cùng ngón giữ nguyên, còn hướng biến đổi đổi theo thứ tự ảnh. [`get_dataloader_train`](../third_party/JIPNet/data_loader.py#L180-L202) mặc định bật hoán đổi và tắt tăng cường từng ảnh. [`augmentation.py · img_aug`](../third_party/JIPNet/augmentation.py#L28-L59) có thể tạo nhiễu, mờ và đảo màu khi bật. [`get_dataloader_valid`](../third_party/JIPNet/data_loader.py#L208-L232) mặc định tắt hoán đổi. Các bước này khác bước tạo cặp ở IV-A và tiền huấn luyện ở III-A.
- **Hai cấu hình phục vụ mục đích gì?** Mục V-A dùng AdamW, batch 128, khoảng 12 epoch, cosine từ `1e-3` xuống `1e-6`. [YAML mẫu](../third_party/JIPNet/configs/JIPNet.yaml#L1-L19) đặt batch 2 và 16 epoch, với cùng tệp `example.npy` ở train và validation. [Mã chọn AdamW](../third_party/JIPNet/train_JIPNet.py#L81-L92) đặt `weight_decay=0.01`. Hai đường dẫn trùng nhau khiến cấu hình mẫu không phù hợp để đo trên tập độc lập. Nhóm chạy suy luận với trọng số công bố, không huấn luyện lại.
- **Seed nằm ở đâu?** [`train_JIPNet.py`](../third_party/JIPNet/train_JIPNet.py#L32-L39) định nghĩa `set_seed` mặc định 0, [điểm vào](../third_party/JIPNet/train_JIPNet.py#L195-L196) truyền 7. [`inference.py`](../third_party/JIPNet/inference.py#L44-L55) cũng dùng 7. Tệp `src/utils/seed.py` của nhóm ghi nguồn và giữ cách đặt seed Python, NumPy, PyTorch, CUDA và cờ cuDNN. Khi sinh cặp riêng, cần giữ cả CSV đầu vào vì seed lúc suy luận không thay đổi được những cặp đã sinh.
- **Vì sao lấy điểm trước khi ghi tệp?** Ví dụ 0.811 và 0.814 đều thành 0.81 trong demo. Ngưỡng 0.813 có thể tách chúng trên điểm gốc. Vì vậy `src/run_eval.py` dùng điểm trực tiếp, không qua tệp demo hay sigmoid lần hai. Mục V-E nêu có thể bỏ nhánh tư thế khi triển khai. Mã phát hành vẫn tính cả hai nhánh.

### 5.3. Phần nhóm viết và ranh giới với phép đo

`src.pairs` → `read_pairs_csv` → `src.models.load_model` → `src.run_eval.score_pair` → `scores.csv`. Mô hình được nạp một lần cho tất cả cơ sở dữ liệu đã chọn. Xem lệnh ở [README, mục 5](../README.md).

- Điểm cao hơn nghiêng về cùng ngón. JIPNet và PFVNet trả điểm sigmoid. DeepPrint và DesNet dùng cosine, AFRNet kết hợp hai cosine với trọng số 0.2 và 0.8, AKAZE dùng điểm âm từ `matchDes`. Với DeepPrint, nhóm bám theo đầu vào thực tế của [`get_embedding`](../third_party/JIPNet/inference_DeepPrint.py#L160-L188) là ảnh ban đầu đã đệm. Ảnh đã căn chỉnh phục vụ phần hiển thị. DesNet và AFRNet dùng ảnh thứ hai đã căn.
- Đầu ra chứa `pair_id,db,model,label,score` (thêm cột `variant` khi có biến thể như đảo thứ tự hoặc cắt cỡ ảnh). Khóa là `(db,pair_id)` trên mỗi cặp `(model,variant)`, vì mã số có thể lặp giữa hai bộ. Đối chiếu với CSV gốc theo khóa và nhãn trước khi so sánh phương pháp. Điểm từng cặp chỉ lưu cục bộ.
- Phần độ đo do Khoa phụ trách. Với ACC, dùng `folds` của `protocol.json` để chọn ngưỡng trên DB3A rồi giữ nguyên khi đo DB1A, và ngược lại. Tách ngưỡng đó khỏi các điểm trên đường ROC dùng để mô tả EER, AUC và TAR tại FAR mục tiêu. Không làm tròn trước khi quét và xử lý đồng thời các cặp có điểm trùng. Với 5.513 cặp khác ngón (ví dụ DB1_A theo kiểm đếm của nhóm), 5 lần nhận nhầm cho FAR ≈ 0,000907 và 6 lần cho FAR ≈ 0,001088. Điểm thực nghiệm thỏa FAR ≤ 0,001 vì thế có tối đa 5 lần nhận nhầm. Đây là ví dụ tính từ cỡ mẫu.


### 5.4. Ba bước kiểm tra trước khi chạy trên dữ liệu thật

1. Chạy `python -m pytest tests/test_run_eval.py -q`. Ca kiểm thử của JIPNet dùng một ảnh đen và một ảnh trắng để kiểm tra thứ tự, phép đảo cường độ và việc giữ nguyên điểm sau sigmoid.
2. So khớp số cặp theo từng cơ sở dữ liệu với `protocol.json`. CSV của hai cơ sở dữ liệu có thể dùng lại cùng `pair_id`. Xác nhận mỗi cặp xuất hiện đúng một lần cho từng phương pháp.
3. Ghi phiên bản checkpoint, commit, cấu hình và thiết bị. Chạy thử với bản mẫu trước. Nếu một cặp gây lỗi, giữ lại mã cặp và nguyên nhân. Không bỏ cặp theo từng phương pháp vì các tập kiểm thử sẽ khác nhau.

**Phạm vi kiểm chứng.** Khi kiểm tra đường đi của chương trình trên CPU, nhóm dùng ảnh tổng hợp và trọng số khởi tạo ngẫu nhiên cho các mạng học sâu. AKAZE dùng bộ trích đặc trưng của OpenCV. Riêng hàm mất mát của tác giả được gọi với hai cặp giả, sai số dịch của cặp cùng ngón là 2 pixel theo trục x và sai số của cặp khác ngón là 100 pixel theo trục y. Thành phần tư thế xấp xỉ 0,04 trong batch hỗn hợp và bằng 0 khi đổi cả hai nhãn thành 0. Đây là kiểm tra cách nhân nhãn trong mã, chưa đo hiệu năng trên FVC2002.
