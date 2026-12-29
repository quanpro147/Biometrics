# Kịch bản video demo (cuối kỳ)

Phụ trách: Vinh. Thời lượng mục tiêu: **5–10 phút** theo yêu cầu đồ án (các cảnh dưới đây cộng lại 5 phút, nên nới thêm cảnh 3–6 để không bị thiếu).
Ngôn ngữ: tiếng Việt, thuật ngữ giữ tiếng Anh khi bài báo dùng (genuine, impostor, EER, TAR@FAR).

## Chuẩn bị trước khi quay

- [ ] Colab đã chọn GPU T4, đã chạy sẵn: clone repo, `pip install`, tải trọng số JIPNet và
      bản mẫu FVC2002 DB1A (`scripts/download.py --what fvc2002 --sample --db DB1A`). Quay lại
      các ô này nhưng cắt bớt phần chờ khi dựng.
- [ ] Chọn trước 3 cặp và ghi mã cặp vào bảng dưới: một genuine điểm cao, một impostor điểm
      thấp, một **trường hợp sai** (genuine ít chồng lấn, điểm dưới ngưỡng nên bị từ chối); thêm một cặp có `gap` lớn
      nhất ở E3 cho cảnh 5. E1, E3 chạy trên bản đầy đủ, nên nếu chọn từ `scores.csv` thì
      tải bản đầy đủ DB1A và **bỏ `--sample`** trong các lệnh bên dưới; nếu chỉ có bản mẫu
      thì chạy thử demo trên vài cặp để chọn.
- [ ] Ngưỡng demo: thay `DEFAULT_THRESHOLD` trong `demo/demo.py` bằng ngưỡng EER chọn
      chéo từ E1 (hoặc truyền `--threshold`). Ghi giá trị vào bảng.
- [ ] Biểu đồ E1 (ROC/DET), bảng so sánh với Table V, một biểu đồ E4 hoặc E5 trong
      `results/*/figures/`.
- [ ] Phóng to font Colab (Ctrl + +), ẩn thanh bên, tắt thông báo. Quay 1920 × 1080.
- [ ] **Không** hiển thị dữ liệu cá nhân, email, token Drive. Ảnh vân tay chỉ lấy từ FVC2002
      (bộ dữ liệu công khai), không đưa ảnh vào repo. Khi dựng, **làm mờ Gauss** mọi ảnh vân tay
      và ảnh chồng để không đọc được minutiae.
- [ ] Quay ở đúng commit nộp bài.

| Mục | Giá trị (điền khi quay) |
|---|---|
| Cặp genuine dễ | `DB1A`, pair-id `____` |
| Cặp impostor | `DB1A`, pair-id `____` |
| Cặp genuine bị từ chối (trường hợp sai) | `DB1A`, pair-id `____` |
| Cặp lệch thứ tự lớn (E3) | `DB1A`, pair-id `____` |
| Ngưỡng | `____` (chọn trên DB3A) |

## Các cảnh

| # | Thời lượng | Màn hình | Lời thoại (gợi ý) | Người nói |
|---|---|---|---|---|
| 1 | 0:00 – 0:30 | Slide tiêu đề → hình `third_party/JIPNet/images/flowchart.png` | "Nhóm 04 tái lập JIPNet, bài báo IEEE TIFS 2025. Cảm biến vân tay trên điện thoại rất nhỏ, hai lần chạm chỉ chồng lên nhau một phần, ít minutiae. JIPNet nhận một cặp ảnh và cùng lúc trả lời hai câu hỏi: hai ảnh có cùng ngón không, và ảnh thứ hai lệch bao nhiêu so với ảnh thứ nhất." | Vinh |
| 2 | 0:30 – 1:10 | Colab: `git log -1` để hiện mã commit, các ô clone, `pip install`, `check_env.py`, `download.py` (cắt nhanh) | "Toàn bộ chạy trên Google Colab với GPU T4. Mã gốc của tác giả giữ nguyên trong `third_party`; phần nhóm viết nằm trong `src`, `scripts` và `demo`. Trọng số là bản pretrained của tác giả vì dữ liệu huấn luyện có NIST SD14 đã bị rút." | Vinh |
| 3 | 1:10 – 2:10 | `python demo/demo.py --db DB1A --sample --pair-id <genuine dễ>` → kết quả in ra → mở ảnh chồng | "Ảnh thứ nhất là ảnh đăng ký, ảnh thứ hai là ảnh xác thực. Đây là một cặp genuine. Mạng trả về xác suất 0,9x, lớn hơn ngưỡng nên chấp nhận. Nhánh tư thế dự đoán góc và độ dịch; so với tư thế thật từ dữ liệu, sai số chỉ vài độ và vài pixel. Trong ảnh chồng, vân của ảnh một màu đỏ, ảnh hai sau khi căn chỉnh màu xanh; chỗ trùng nhau chuyển đen, cho thấy căn chỉnh khớp." | Vinh |
| 4a | 2:10 – 2:35 | Demo với cặp impostor | "Một cặp khác ngón: xác suất gần 0, từ chối. Với impostor không có tư thế đúng nên chương trình không tính sai số tư thế, và ảnh chồng không khớp." | Vinh |
| 4b | 2:35 – 3:00 | Demo với cặp genuine bị từ chối | "Đây là một trường hợp hệ thống quyết định sai: hai ảnh cùng ngón nhưng bị từ chối. Vùng chung rất nhỏ nên điểm thấp hơn ngưỡng. Nhóm kiểm chứng ảnh hưởng này ở thí nghiệm E4." | Vinh |
| 5 | 3:00 – 3:40 | Demo `--swap` với cặp lệch thứ tự lớn | "Khi đọc mã, nhóm thấy cross-attention được tính tuần tự nên đổi thứ tự hai ảnh có thể đổi điểm. Ở đây p(A,B) và p(B,A) lệch nhau ___. Lấy trung bình hai chiều thì kết quả không còn phụ thuộc ảnh nào là ảnh đăng ký. Dòng 'Bất định tư thế' là đề xuất Pose-aware Decision Calibration ở Seminar 1: yêu cầu quét lại khi hai tư thế không nghịch đảo nhau. Nhóm đã thử trên toàn tập và cách này không giảm lỗi, nên chuyển sang cải tiến I2 ở cảnh sau." | Vinh |
| 6 | 3:40 – 4:40 | Bảng E1 (nhóm vs Table V), ROC/DET, một biểu đồ E4 hoặc E5, rồi biểu đồ `results/I2_pose_guided_ridge/figures/frr_by_distance.png` | "Trên FVC2002 DB1_A, nhóm đo được EER ___ và TAR@FAR 10⁻³ là ___, so với 0,01 và 0,93 trong bài báo. Thứ hạng với các baseline ___. Khoảng tin cậy bootstrap cho thấy ___. Hiệu năng giảm khi ___. Cải tiến I2 của nhóm chồng hai ảnh theo tư thế mạng dự đoán rồi đo đường vân có trùng nhau không. EER giảm từ 2,76% xuống 2,00% trên DB1_A; với cặp có tâm cách nhau trên 100 pixel, tỉ lệ từ chối sai giảm từ 55,8% xuống 30,8%." (chỗ trống điền từ `results/`) | Người phụ trách thí nghiệm tương ứng |
| 7 | 4:40 – 5:00 | Slide kết luận + link GitHub | "Tóm lại, nhóm tái lập được ___, xác nhận/chưa xác nhận ___, và đề xuất ___. Mã, cấu hình và kết quả ở github.com/quanpro147/Biometrics." | Quân |

## Lệnh dùng trong video

```bash
# Ô chuẩn bị (README, mục 3–4)
%env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
!python scripts/download.py --what ckpt
!python scripts/download.py --what fvc2002 --sample --db DB1A

# Cảnh 3, 4a, 4b
!python demo/demo.py --db DB1A --sample --pair-id <ID> --threshold <NGƯỠNG>

# Cảnh 5
!python demo/demo.py --db DB1A --sample --pair-id <ID> --threshold <NGƯỠNG> --swap

# Hiện ảnh chồng trong Colab
from IPython.display import Image; Image("demo/outputs/DB1A_<ID>_overlay.png")
```

## Dựng và nộp

- Cắt các đoạn chờ tải/cài đặt, ghi trên màn hình khoảng thời gian đã bỏ qua; giữ lại lệnh và
  kết quả in ra, không cắt ghép kết quả.
- Thêm phụ đề cho các con số chính (xác suất, sai số, EER, TAR@FAR).
- Xuất MP4 H.264, kiểm tra âm thanh, đặt tên `Nhom04_JIPNet_demo.mp4`; tải lên Google Drive
  hoặc OneDrive, chỉ chia sẻ cho giảng viên và TA, ghi đường dẫn trong `url.txt` của bài nộp.
  Không đưa tệp video hay đường dẫn video vào repo công khai.
