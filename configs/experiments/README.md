# Cấu hình thí nghiệm (cuối kỳ)

Mỗi tệp `E*.yaml` mô tả **một** thí nghiệm trong `docs/plan.md` (mục 2). Tệp chỉ ghi
những gì khác với `configs/default.yaml`; đường dẫn, seed và thiết bị lấy từ tệp chung.

| Tệp | Loại | Câu hỏi cần trả lời | Phụ trách |
|---|---|---|---|
| `E1_reproduce_fvc2002.yaml` | Tái lập | Có đạt EER, TAR@FAR=10⁻³ của Table V trên DB1_A, DB3_A không? | Kiên, Hiếu |
| `E2_pose_accuracy.yaml` | Tái lập | Nhánh tư thế ước lượng góc và độ dịch chính xác đến đâu? | Kiên |
| `E3_order_symmetry.yaml` | Kiểm chứng hạn chế 1 | Đổi thứ tự hai ảnh làm điểm thay đổi bao nhiêu? | Vinh |
| `E4_overlap_strata.yaml` | Kiểm chứng hạn chế 2 | TAR giảm ra sao khi vùng chồng lấn nhỏ, góc lệch lớn? | Khoa |
| `E5_patch_size.yaml` | Siêu tham số | Ảnh nhỏ hơn (128, 96) làm hiệu năng giảm bao nhiêu? | Vinh |
| `E6_noise_robustness.yaml` | Kiểm chứng hạn chế 3 | Ảnh khô, ướt, ấn mạnh ảnh hưởng thế nào? | Hiếu |
| `E7_cross_dataset_fvc2002_db2.yaml` | Cross-dataset | Trọng số có tổng quát sang cảm biến khác không? | Khoa |
| `E8_threshold_bootstrap.yaml` | Siêu tham số | Ngưỡng chọn chéo lệch bao nhiêu so với ngưỡng tối ưu; khoảng tin cậy của EER, TAR? | Vinh |
| `E9_efficiency.yaml` | Siêu tham số (hiệu quả) | Tham số, bộ nhớ, độ trễ trên T4/CPU; fp16, int8 làm giảm độ chính xác bao nhiêu? | Kiên |
| `I1_symmetric_score.yaml` | Ablation (cải tiến) | Gộp điểm hai chiều, hiệu chỉnh quyết định theo độ tin cậy tư thế (Pose-aware Decision Calibration của Seminar 1) và lựa chọn quét lại có giúp không? | Quân, Vinh |

## Khóa dùng chung

```yaml
id: E1                     # mã thí nghiệm, trùng tên thư mục kết quả
type: reproduction         # reproduction | limitation | ablation | cross_dataset | hyperparameter
status: planned            # planned | running | done | dropped
owner: [Kiên]
question: ...              # một câu hỏi duy nhất mà thí nghiệm trả lời
models: [JIPNet]           # tên trong src/models.py: MODEL_NAMES
data:
  databases: [DB1A, DB3A]  # mã trong khóa protocol.databases của default.yaml
  pairs_dir: data/pairs/   # CSV do src/pairs.py sinh ra
  sample: false            # true: dùng bản mẫu 4 000 cặp để thử nhanh
input:                     # biến đổi ảnh trước khi đưa vào mạng (mặc định: không đổi)
  patch_size: 160
  order: as_is             # as_is | swapped | both
  perturbation: null
metrics: [eer, tar_at_far, auc, acc]
far_levels: [1.0e-2, 1.0e-3]
output_dir: results/E1_reproduce_fvc2002/
expected: ...              # kết quả kỳ vọng, để so sánh khi viết báo cáo
```

## Quy ước

- Kết quả ghi vào `output_dir`: `scores.csv` (một dòng một cặp), `metrics.json`,
  biểu đồ trong `figures/`. Không lưu ảnh vân tay (xem `.gitignore`).
- `scores.csv` có tối thiểu các cột `pair_id, db, model, label, score`; thí nghiệm
  có biến thể thêm cột `variant` (ví dụ `order=swapped`, `patch=128`).
- Muốn đổi tham số thì tạo tệp mới hoặc sửa tệp kèm commit ghi rõ lý do, không sửa
  tay trong notebook, để số liệu trong báo cáo truy ngược được về một cấu hình.
- Định dạng này là bản thống nhất ban đầu; `src/run_eval.py` (Kiên) đọc các khóa
  trên. Nếu đổi khóa thì sửa đồng thời README này.
