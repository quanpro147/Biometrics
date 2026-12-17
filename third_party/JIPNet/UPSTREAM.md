# Mã nguồn kế thừa: JIPNet

Thư mục này là bản sao **mã gốc của tác giả**, nhóm **không chỉnh sửa**. Mọi phần nhóm tự viết nằm ngoài `third_party/`.

| Mục | Giá trị |
|---|---|
| Kho gốc | https://github.com/XiongjunGuan/JIPNet |
| Commit | `40d8445c5b3afa55b409ae3221377e54e3ace53f` (16/04/2026) |
| Giấy phép | MIT, xem `LICENSE` trong thư mục này |
| Bài báo | X. Guan, Z. Pan, J. Feng, J. Zhou, "Joint Identity Verification and Pose Alignment for Partial Fingerprints," *IEEE TIFS*, vol. 20, pp. 249–263, 2025, doi: 10.1109/TIFS.2024.3516566 |

## Những gì không được sao chép

Để tuân thủ quy định không đưa dữ liệu sinh trắc lên GitHub, các phần sau của kho gốc bị loại bỏ:

- `examples/`: ảnh vân tay mẫu và kết quả căn chỉnh.
- `data/`: ảnh vân tay mẫu, file thông tin cặp và `example.npy`.
- `make_data/data_affine/`: ảnh vân tay mẫu cho bước sinh dữ liệu.
- `__pycache__/`, `.git/`.

Trọng số mô hình (`ckpts/*/best.pth`, ...) không có trong kho gốc. Hướng dẫn tải nằm trong `README.md` ở gốc repo.
