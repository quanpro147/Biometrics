# Kế hoạch đến cuối kỳ

Phụ trách: Vinh. Tài liệu này là bản chi tiết của mục *Kế hoạch đến cuối kỳ* trong báo cáo
Seminar 2; cấu hình từng thí nghiệm nằm trong `configs/experiments/`, kịch bản video trong
`demo/SCRIPT.md`.

**Mốc thời gian:** 4 giai đoạn, từ 28/12/2026 đến ngày nhóm nộp 10/01/2027, sớm 5 ngày so với hạn
chính thức 15/01/2027 để dự phòng; giai đoạn 4 luôn dành cho tổng hợp.

## 1. Hạn chế cần kiểm chứng và hướng cải tiến

Các hạn chế dưới đây rút ra từ việc đọc mã (báo cáo Seminar 2, mục 2), từ giao thức
đánh giá (Seminar 2, mục 1.3–1.4) và từ phần đánh giá kỹ thuật của báo cáo Seminar 1
(mục 4.2 và 5.1); chưa hạn chế nào được kiểm chứng bằng cách chạy.

| # | Hạn chế | Cơ sở | Thí nghiệm kiểm chứng |
|---|---|---|---|
| 1 | **Điểm số phụ thuộc thứ tự hai ảnh.** Cross-attention tính tuần tự: f₁ᶜ = CA(f₁ˢ, f₂ˢ) rồi f₂ᶜ = CA(f₂ˢ, f₁ᶜ), khác công thức (2) của bài báo. Với hệ xác thực, p(A, B) ≠ p(B, A) nghĩa là kết quả phụ thuộc ảnh nào là ảnh đăng ký. | `models/ViT/module/transformer.py` | **E3**: chạy cả hai chiều, đo \|p(A,B) − p(B,A)\|, số cặp đổi quyết định, EER khi đảo toàn bộ tập. |
| 2 | **Phụ thuộc vùng chồng lấn và kích thước ảnh.** Bài báo chỉ báo cáo số trung bình trên toàn tập; cặp genuine có vùng chung nhỏ (tâm cách nhau tới ~115 px) có thể là nguồn lỗi chính. Seminar 1 (mục 5.1) đã nêu chồng lấp quá nhỏ và biến dạng lớn là điểm yếu nhưng chưa có số đo. Trọng số công bố chỉ có cỡ 160. | `make_data/generate_patch.py`, `ckpts/JIPNet/config.yaml`; Seminar 1, mục 4.2, 5.1 | **E4**: TAR theo tầng tỉ lệ chồng lấn và góc lệch. **E5**: cắt giữa 128, 96 rồi đệm về 160. |
| 3 | **Khả năng tổng quát khi đổi cảm biến hoặc điều kiện chụp.** Mô hình học trên Hybrid DB A, chưa có đánh giá với ảnh khô, ướt, ấn mạnh hay cảm biến khác ngoài các tập trong bài báo; Seminar 1 (mục 4.2) lưu ý kết quả khác miền chưa thể suy rộng sang mọi điều kiện thu nhận. | Seminar 2, mục 3.1; `add_noise.py`; Seminar 1, mục 4.2 | **E6**: nhiễu cảm biến của tác giả trên ảnh thứ hai. **E7**: FVC2002 DB2_A, bộ không có trong tập huấn luyện của tác giả. |
| – | **Độ tin cậy thống kê và ngưỡng vận hành.** ~5 500 cặp impostor: FAR = 10⁻³ chỉ ứng với 5–6 cặp. Seminar 1 (mục 4.2) chỉ ra EER tốt hơn không bảo đảm tốt hơn ở mọi ngưỡng (THU Small: JIPNet EER 0,10 < VeriFinger 0,15 nhưng TAR@FAR=10⁻³ 0,70 < 0,76). | Seminar 2, mục 1.4; Seminar 1, mục 4.2 | **E8**: bootstrap khoảng tin cậy 95% cho EER, TAR@FAR; so sánh ở nhiều mức FAR, không chỉ EER. |
| – | **Chi phí triển khai.** Bài báo chỉ đo trên RTX 3090, chưa phản ánh thiết bị tài nguyên hạn chế. | Seminar 1, mục 5.1 | **E9**: số tham số, bộ nhớ, độ trễ trên T4 và CPU; fp16, int8. |

**Hướng cải tiến chính (I2, cập nhật 29/12/2026): đối chiếu đường vân sau khi căn ảnh.** Gắn với
hạn chế 2. Dùng tư thế JIPNet dự đoán để chồng hai mảnh, tinh chỉnh quanh vị trí đó, đo tương quan
đường vân rồi cộng có trọng số với điểm của mạng; không huấn luyện lại. Mã ở
`src/improvements/ridge_match.py`, giao thức và kết quả ở `configs/experiments/I2_pose_guided_ridge.yaml`.
I2 thay I1 làm cải tiến chính vì I1 không giảm được EER.

**Hướng đã thử (I1): hiện thực *Pose-aware Decision Calibration* đã đề xuất ở
báo cáo Seminar 1 (mục 5.2).** Seminar 1 đề xuất dùng độ bất định của tư thế dự đoán để hỗ
trợ quyết định và yêu cầu quét lại khi tư thế không đáng tin, nhưng chưa nêu cách ước lượng
độ bất định. Sau khi đọc mã ở Seminar 2, nhóm cụ thể hóa như sau (gắn với hạn chế 1, hỗ trợ
hạn chế 2), không huấn luyện lại, đặt trong `src/improvements/symmetric.py`:

1. Chạy mạng hai chiều, lấy p(A,B), p(B,A) và tư thế H(A→B), H(B→A).
2. Điểm đối xứng s = (p(A,B) + p(B,A)) / 2 (biến thể: min). Điểm mới không còn phụ thuộc
   thứ tự, khắc phục trực tiếp hạn chế 1.
3. **Độ bất định tư thế** = sai lệch d giữa H(A→B) và H(B→A)⁻¹ (góc d_θ, độ dịch d_t). Với
   cặp genuine hai tư thế phải gần nghịch đảo nhau; impostor và cặp chồng lấn quá nhỏ thường
   không có tính chất này.
4. **Hiệu chỉnh quyết định** theo hai cách: (a) điểm cuối s · exp(−d_θ/τ_θ − d_t/τ_t);
   (b) đúng như Seminar 1: nếu d vượt ngưỡng thì *yêu cầu quét lại* thay vì quyết định ngay.
   τ và ngưỡng chọn trên DB3A, kiểm thử trên DB1A (và ngược lại). Đánh giá bằng FAR, FRR và
   tỉ lệ yêu cầu quét lại như Seminar 1 đã nêu, cùng EER, TAR@FAR.

Lý do chọn: tiếp nối đúng đề xuất của nhóm ở Seminar 1; tận dụng nhánh tư thế mà bài báo
nói có thể bỏ khi chỉ cần xác thực; chi phí chỉ là suy luận gấp đôi; chạy được trên T4 trong
thời gian đồ án. Nếu không cải thiện, nhóm vẫn báo cáo kết quả âm cùng phân tích.

**Hướng phụ (E9, P2): tối ưu cho thiết bị tài nguyên hạn chế** (đề xuất thứ hai ở Seminar 1,
mục 5.2). Trong phạm vi đồ án chỉ làm phần không cần huấn luyện lại: đo chi phí, chạy fp16 và
lượng tử hóa int8 động. Cắt tỉa và chưng cất tri thức cần huấn luyện lại nên để ngoài phạm vi.

## 2. Các thí nghiệm dự kiến

Ưu tiên: **P0** bắt buộc (cốt lõi tái lập), **P1** nên có, **P2** làm nếu còn thời gian.

| Mã | Loại | Mô tả | Kết quả kỳ vọng | Ưu tiên |
|---|---|---|---|---|
| E1 | Tái lập | JIPNet + PFVNet, DeepPrint, DesNet, AFR-Net, A-KAZE trên DB1_A, DB3_A; EER, TAR@FAR=10⁻², 10⁻³, AUC, ACC; ROC/DET. | So với Table V, báo cáo chênh lệch kèm khoảng tin cậy (EER / TAR@FAR=10⁻³ — DB1_A: 0,01 / 0,93; DB3_A: 0,03 / 0,67; PFVNet: 0,10 / 0,61 và 0,11 / 0,39). Bảng đầy đủ trong `E1_reproduce_fvc2002.yaml`. | P0 |
| E2 | Tái lập | Sai số góc và dịch của nhánh tư thế trên cặp genuine; tỉ lệ căn chỉnh thành công. | Đa số cặp sai số < 10° và < 10 px. | P1 |
| E3 | Hạn chế 1 | Đảo thứ tự hai ảnh, đo độ lệch điểm và số cặp đổi quyết định. | Lệch trung bình nhỏ (đã huấn luyện có đảo ngẫu nhiên) nhưng có cặp sát ngưỡng đổi quyết định. | P0 |
| E4 | Hạn chế 2 | TAR theo tầng tỉ lệ chồng lấn và góc lệch (JIPNet, PFVNet). | TAR giảm mạnh khi chồng lấn < ~0,3; JIPNet giảm chậm hơn PFVNet. | P1 |
| E5 | Siêu tham số | Kích thước ảnh 160 / 128 / 96 (cắt giữa, đệm 0). | Giảm dần theo kích thước, nhiều hơn bài báo vì không huấn luyện lại. | P1 |
| E6 | Hạn chế 3 | Nhiễu khô, ướt, ấn mạnh (`add_noise.py`) trên ảnh thứ hai. | Ướt làm giảm nhiều nhất. | P2 |
| E7 | Cross-dataset | FVC2002 DB2_A đưa về 500 dpi, mảnh 160 cắt giữa, chia theo ngón (`src/pairs.py --fvc-raw`). | Thấp hơn E1 do không kiểm soát chồng lấn; đọc như cận dưới. | P1 |
| E8 | Siêu tham số | Ngưỡng chọn chéo vs tối ưu vs 0,5; bootstrap CI 95% cho E1. | Ngưỡng chéo gần tối ưu; CI của TAR@FAR=10⁻³ rộng vài điểm %. | P0 |
| E9 | Siêu tham số (hiệu quả) | Số tham số, bộ nhớ, độ trễ một cặp trên T4 và CPU; fp32 / fp16 / int8 động; EER, TAR trên bản mẫu. | ~25,7 triệu tham số như bài báo; fp16 gần như không đổi độ chính xác. | P2 |
| I2 | Cải tiến chính, ablation | JIPNet + đối chiếu đường vân; bỏ tinh chỉnh; bỏ trọng số diện tích; tìm mọi vị trí thay cho tư thế. Kiểm chứng trên FVC2002 DB2_A, FVC2000 DB2_A, FVC2004 DB3_A. | Giảm EER, lợi ích lớn nhất ở cặp có tâm cách xa nhau. | P1 |
| X1 | Mở rộng Bảng VI | Cộng có trọng số điểm JIPNet, PFVNet, A-KAZE, trọng số học chéo cơ sở dữ liệu. | EER giảm so với JIPNet. | P2 |
| I1 | Đã thử, ablation | Gốc / sym_mean / sym_min / sym_mean + nhất quán tư thế / sym_mean + quét lại. | sym_mean bằng hoặc tốt hơn nhẹ; thêm tư thế giúp ở FAR thấp; quét lại giảm FRR với tỉ lệ quét lại vài %. | P1 |

Theo Bảng 3 của báo cáo Seminar 2: **Tái lập** = E1, E2; **Ablation** = I2, I1; **Cross-dataset** = E7;
**Siêu tham số** = E5, E8, E9; **Kiểm chứng hạn chế** = E3, E4, E6.

Mọi số liệu trong báo cáo phải truy được về một tệp `configs/experiments/*.yaml` và một thư
mục `results/<mã>/` có `scores.csv`, `metrics.json`.

## 3. Kịch bản video demo

Chi tiết từng cảnh, lời thoại, thời lượng: [`demo/SCRIPT.md`](../demo/SCRIPT.md). Tóm tắt
(5–10 phút):

1. Giới thiệu bài toán vân tay một phần và ý tưởng JIPNet (30 s).
2. Mở Colab, hiển thị mã commit, clone repo, `check_env.py`, tải trọng số và dữ liệu mẫu (40 s).
3. `demo/demo.py`: đăng ký rồi xác thực một cặp genuine: xác suất, quyết định theo ngưỡng, tư thế dự đoán so
   với tư thế thật, ảnh chồng sau căn chỉnh (60 s).
4. Một cặp impostor bị từ chối, và một trường hợp sai: cặp genuine ít chồng lấn bị từ chối, chọn
   từ kết quả E1 (50 s).
5. `--swap`: đổi thứ tự hai ảnh, minh họa hạn chế 1, điểm đối xứng và độ bất định tư thế
   của I1 (Pose-aware Decision Calibration, đề xuất ở Seminar 1, đã thử và không giảm lỗi) (40 s).
6. Bảng kết quả E1 và ROC/DET, so với bài báo; một biểu đồ hạn chế (E4 hoặc E5); bảng và biểu đồ
   của cải tiến I2 (60 s).
7. Kết luận và hướng phát triển (20 s).

## 4. Phân công và mốc thời gian

| Giai đoạn | Công việc | Phụ trách |
|---|---|---|
| **1** (28/12 – 30/12) | `src/run_eval.py` đọc cấu hình E*.yaml, ghi `scores.csv` | Kiên |
| | `src/metrics.py`, `src/plots.py` (EER, FMR/FNMR, TAR@FAR, ROC/DET) + kiểm thử | Khoa |
| | Chạy thử JIPNet và từng baseline trên bản mẫu 4 000 cặp; sửa lỗi tương thích PyTorch 2.14 | Hiếu |
| | `demo/demo.py` chạy được trên Colab; kiểm tra quy ước dấu tư thế bằng ảnh chồng (tiền đề E2) | Vinh |
| | Tải FVC2002 bản đầy đủ (DB2_A cho E7); sao lưu trọng số và dữ liệu vào Drive riêng của nhóm | Quân |
| **2** (31/12 – 03/01) | E1 đầy đủ (JIPNet + 5 baseline), E8 | Kiên, Hiếu, Vinh |
| | E2, E3 | Kiên, Vinh |
| | E4 (tính tỉ lệ chồng lấn từ tư thế trong CSV) | Khoa |
| | Khung `src/improvements/symmetric.py` (I1) | Quân |
| **3** (04/01 – 06/01) | E5 | Vinh |
| | E6 | Hiếu |
| | E7 | Khoa |
| | I2, X1 và ablation I1 (đã xong 29/12) | Quân |
| | E9 (nếu còn thời gian) | Kiên |
| | Quay bản nháp video demo | Vinh |
| **4** (07/01 – 10/01) | Viết báo cáo cuối kỳ: mỗi người viết phần thí nghiệm mình chạy | Cả nhóm |
| | Tổng hợp báo cáo, kiểm tra số liệu khớp `results/` | Quân |
| | Dựng video final, cập nhật README (lệnh chạy, trạng thái), gắn tag phát hành | Vinh |

Mốc kiểm tra: cuối giai đoạn 1 có `scores.csv` của JIPNet trên bản mẫu; cuối giai đoạn 2 có bảng
E1 đầy đủ (điều kiện tối thiểu để nộp); cuối giai đoạn 3 khóa số liệu, sau đó chỉ sửa lỗi; 08/01
xong bản viết của từng người; 09/01 xong báo cáo ghép và video; nộp đồ án ngày 10/01/2027 (hạn chính
thức 15/01/2027).

## 5. Rủi ro và phương án dự phòng

| Rủi ro | Ảnh hưởng | Phương án dự phòng |
|---|---|---|
| **GPU**: Colab ngắt phiên, hết hạn mức T4 | Chạy 6 mô hình × 2 tập × nhiều biến thể bị gián đoạn, mất kết quả giữa chừng | Ghi `scores.csv` theo từng lô và chạy tiếp từ cặp cuối; lưu kết quả vào Drive; chạy bản mẫu 4 000 cặp trước; chia mô hình cho nhiều tài khoản; A-KAZE chạy trên CPU; E8 và I1 dùng lại điểm đã có, không chạy lại mạng. |
| **Dữ liệu**: link Drive của tác giả hoặc link tải FVC2002 hỏng | Không có E1 (P0) hoặc E7 | Sao lưu trọng số và tập test vào Drive riêng ngay giai đoạn 1 (chỉ trong nhóm, không công khai); nếu không lấy được DB2_A thì bỏ E7, ghi rõ trong báo cáo và tăng trọng tâm E5, E6. |
| **Mã lỗi**: baseline không chạy với PyTorch 2.14 / timm mới; sai quy ước tư thế | Thiếu cột baseline; E2, I1 sai | Sửa qua wrapper trong `src/`, không sửa `third_party/`; nếu không sửa được, bỏ baseline đó và ghi lý do; kiểm tra tư thế bằng ảnh chồng trên vài cặp trước khi chạy toàn tập; `pytest` cho metrics. |
| **Kết quả lệch bài báo** | Khó kết luận tái lập thành công | Báo cáo trung thực kèm CI (E8), liệt kê nguyên nhân khả dĩ (số cặp, phiên bản thư viện); đối chiếu thứ hạng giữa các phương pháp, không chỉ số tuyệt đối. |
| **Tiến độ**: thành viên trễ hạn | Dồn việc vào giai đoạn 4 | Mốc kiểm tra cuối mỗi giai đoạn; thí nghiệm P2 (E6, E9) bỏ trước; người phụ trách mỗi thí nghiệm có một người dự phòng. |
