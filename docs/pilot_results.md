# Kết quả pilot benchmark

Chạy ngày 2026-12-22 và 23. Pilot so sánh 2 model change detection nhẹ với 5 baseline cổ điển, theo protocol thống nhất. Đây là **kết quả 1 seed**, dùng để quyết định GO/HOLD, chưa phải kết quả để công bố.

## Thiết lập

**Dữ liệu và đánh giá** (xem thêm [dataset_notes.md](dataset_notes.md)):
- Ground truth: mask > 127.
- Ba tập đánh giá: `val` (523 ảnh), `test` (533 ảnh) và `test_dedup`. `test_dedup` là tập test đã bỏ 13 bộ ảnh trùng hoàn toàn với train, còn 520 ảnh. Các danh sách nằm trong `splits/`.
- F1 và IoU theo từng loại lỗi: cộng dồn pixel trong từng loại lỗi. Thước đo tổng là **macro-F1** (trung bình 6 loại lỗi).
- Khoảng tin cậy: bootstrap 95%, lấy mẫu lại theo ảnh trong từng loại lỗi, 2.000 lần cho CI đơn và 4.000 lần cho so sánh cặp.

**Model DL** (`scripts/train.py`):
- Công thức train chung cho mọi model:
  - train chung cả 6 loại lỗi;
  - augmentation: xoay 90° và lật ngang;
  - loss: BCE + soft Dice;
  - AdamW với lr 1e-3, weight decay 1e-2, lịch cosine có 1 epoch warm-up;
  - batch 16, bf16 autocast, 25 epoch, seed 0.
- Chọn checkpoint có macro-F1 trên val cao nhất ở ngưỡng 0,5.
- **TinyCD:** port từ [repo gốc](https://github.com/AndreaCodegoni/Tiny_model_4_CD), dùng EfficientNet-B4 pretrained trên ImageNet. Chỉ thay Sigmoid cuối bằng Identity để xuất logit. Code gốc chỉ được dùng cho nghiên cứu, phi thương mại.
- **LightCDNet-small:** port sang PyTorch thuần từ [repo gốc](https://github.com/NightSongs/LightCDNet) (Apache 2.0).
  - Viết lại `CrissCrossAttention` của `mmcv` bằng PyTorch thuần.
  - Đổi sang 1 logit với BCE thay cho softmax 2 lớp, và không dùng OHEM.
  - Giữ auxiliary head (trọng số 0,4) chỉ khi train.
  - Giữ nguyên một điểm lạ trong code gốc: chỉ số lấy feature không tính đến các lớp CCA.
- Số tham số khớp với bản gốc: TinyCD 0,285M (paper: 0,28M); LightCDNet-s 0,348M kể cả auxiliary head (README: 0,35M) và 0,342M khi suy luận.

**Baseline cổ điển** (`scripts/classical_baselines.py`):
- Không train. Mỗi phương pháp dùng một ngưỡng chung cho mọi loại lỗi.
- Tham số và ngưỡng được chọn trên val theo macro-F1, rồi áp dụng một lần lên test.

| Phương pháp | Điểm số mỗi pixel | Lưới tham số | Tham số được chọn | Ngưỡng |
|---|---|---|---|---|
| `rgb_diff` | Khoảng cách Euclid giữa A và B trong RGB | – | – | 74 |
| `delta_e` | ΔE76 trong CIELAB | – | – | 23 |
| `delta_e_adaptive` | Điểm z theo từng ảnh: (ΔE − median) / (1,4826·MAD + eps) | eps ∈ {0,5 … 32} | 32 | 0,5 |
| `delta_e_smooth` | ΔE sau khi làm mờ Gaussian A và B | σ ∈ {0,5 … 6} | 2 | 18,5 |
| `delta_e_edge` | ΔE / (1 + α·G), G là biên Sobel của kênh L ảnh master, qua max filter 3×3 | α ∈ {0,005 … 0,1} | 0,02 | 15 |

**Tốc độ** (`scripts/benchmark_speed.py`):
- Phần cứng: CPU i5-12400F (4 thread), GPU RTX 5060 8 GB.
- Phần mềm: PyTorch 2.14.1+cu130, chạy eager ở fp32, ảnh đầu vào 256×256.
- Mỗi phép đo: 20 lần warm-up, 200 lần đo.

## Độ chính xác trên test

F1 ở ngưỡng 0,5 với model DL, ngưỡng chọn trên val với baseline cổ điển.

| Phương pháp | macro-F1 [CI 95%] | test_dedup | blackspot | colorshift | friction | hair | line | pinhole |
|---|---|---|---|---|---|---|---|---|
| rgb_diff | 0,605 [0,55; 0,63] | 0,604 | 0,762 | 0,683 | 0,439 | 0,690 | 0,232 | 0,823 |
| delta_e | 0,660 [0,60; 0,69] | 0,640 | 0,824 | 0,716 | 0,374 | 0,704 | 0,495 | 0,843 |
| delta_e_adaptive | 0,648 [0,59; 0,69] | 0,633 | 0,723 | 0,713 | 0,403 | 0,645 | 0,554 | 0,852 |
| delta_e_smooth | 0,694 [0,63; 0,73] | 0,677 | 0,842 | 0,717 | 0,493 | 0,716 | 0,544 | 0,852 |
| delta_e_edge | 0,714 [0,66; 0,75] | 0,698 | 0,901 | 0,664 | 0,458 | 0,813 | 0,601 | 0,846 |
| TinyCD | 0,816 [0,77; 0,84] | 0,793 | 0,928 | 0,838 | 0,756 | 0,912 | 0,667 | 0,797 |
| LightCDNet-s | **0,836** [0,79; 0,86] | **0,826** | 0,934 | 0,856 | 0,764 | 0,921 | 0,676 | 0,862 |

Thông tin thêm về hai model DL:
- **Val macro-F1:** TinyCD 0,783, LightCDNet 0,774.
- **Macro-IoU trên test:** TinyCD 0,699, LightCDNet 0,727.
- **Epoch tốt nhất:** TinyCD ở epoch 19; LightCDNet ở epoch 24/25, có thể chưa hội tụ.
- **Ngưỡng chọn trên val** chỉ thay đổi macro-F1 dưới 0,01 (TinyCD 0,29 → 0,819; LightCDNet 0,35 → 0,837).
- **Precision và recall trên test:**

  | | TinyCD (P / R) | LightCDNet (P / R) |
  |---|---|---|
  | friction | 0,85 / 0,68 | 0,85 / 0,70 |
  | line | 0,78 / 0,58 | 0,82 / 0,58 |
  | pinhole | 0,89 / 0,72 | 0,83 / 0,89 |

  Cả hai model bỏ sót nhiều hơn là báo nhầm ở `friction` và `line`.

## So sánh cặp (paired bootstrap, chênh lệch F1, CI 95%)

Dấu ✱ nghĩa là CI không chứa 0.

| So sánh | macro-F1 (test) | macro-F1 (test_dedup) | Chi tiết theo loại lỗi |
|---|---|---|---|
| LightCDNet − ΔE-edge | +0,123 [+0,10; +0,15] ✱ | +0,131 [+0,10; +0,17] ✱ | ✱ ở 5/6 loại; pinhole +0,02 [−0,05; +0,08] |
| TinyCD − ΔE-edge | +0,107 [+0,07; +0,15] ✱ | +0,108 [+0,05; +0,17] ✱ | friction +0,30 ✱, colorshift +0,17 ✱; line và pinhole không có ý nghĩa |
| LightCDNet − TinyCD | +0,016 [−0,02; +0,06] | +0,023 [−0,03; +0,07] | Chỉ ✱ ở blackspot (+0,006), colorshift (+0,019), hair (+0,009) |
| ΔE-edge − ΔE | +0,055 [+0,04; +0,08] ✱ | +0,060 [+0,04; +0,09] ✱ | colorshift −0,052 ✱ (kém đi) |

## Tốc độ và độ phức tạp

| Phương pháp | Tham số | GFLOPs | CPU p50 / p95 (ms) | GPU p50 (ms, batch 1) | GPU throughput (ảnh/s, batch 64) | Bộ nhớ GPU ở batch 1 |
|---|---|---|---|---|---|---|
| rgb_diff | 0 | – | 0,7 / 1,4 | – | – | – |
| delta_e | 0 | – | 25,5 / 32,8 | – | – | – |
| delta_e_adaptive | 0 | – | 25,6 / 35,5 | – | – | – |
| delta_e_smooth | 0 | – | 16,3 / 21,8 | – | – | – |
| delta_e_edge | 0 | – | 28,9 / 36,2 | – | – | – |
| TinyCD | 0,285M | 2,65 | 94,2 / 136,9 | 15,0 | 241 | 135 MB |
| LightCDNet-s | 0,342M | 3,30 | **81,1 / 90,7** | 19,5 | 253 | 57 MB |

Cách đếm GFLOPs: một phép nhân-cộng tính là 2 FLOPs. LightCDNet có 3,30 GFLOPs, tương ứng 1,65 GMACs như README gốc.

**Latency CPU của các baseline ΔE chưa đại diện cho tốc độ thật.** Phần lớn thời gian đến từ hàm `rgb2lab` của scikit-image tính bằng float64. `delta_e_smooth` nhanh hơn `delta_e` chỉ vì nó đưa ảnh float32 vào hàm này. Cần viết lại ΔE tối ưu trước khi so sánh tốc độ với model DL.

## Phát hiện

1. **DL vượt baseline cổ điển tốt nhất một cách có ý nghĩa thống kê**: +0,11 đến +0,13 macro-F1, giữ nguyên trên `test_dedup`. Mức tăng lớn nhất ở `friction` (+0,30) và `colorshift` (+0,17–0,19). Riêng `pinhole`, DL không hơn ΔE.
2. **Lợi thế của DL không đến từ việc baseline dùng ngưỡng toàn cục cứng nhắc.** Với ngưỡng thích nghi theo từng ảnh, kết quả càng thích nghi càng tệ: val macro-F1 tăng đều từ 0,34 lên 0,60 khi eps tăng, tức là khi phương pháp tiến dần về ΔE với ngưỡng toàn cục. Hai cải tiến thật sự cho baseline là bỏ phản hồi ở mép chữ và làm mờ, nâng macro-F1 lên 0,71. Khoảng cách tới DL vẫn khoảng 0,1.
3. **Ít tham số và ít FLOPs chưa chắc đã nhanh hơn.** TinyCD có ít tham số và ít FLOPs hơn LightCDNet nhưng chậm hơn trên CPU (94 so với 81 ms), p95 dao động nhiều hơn (137 so với 91 ms), và cần nhiều bộ nhớ GPU hơn. Lý do là TinyCD xử lý feature ở độ phân giải đầy đủ.
4. **Trên GPU ở batch 1, hai model gần như không khác biệt** (15 so với 19 ms; 241 so với 253 ảnh/s).
5. **Leakage làm thổi phồng F1 của `pinhole`.** Khi bỏ ảnh trùng, F1 `pinhole` giảm:

   | | Giảm F1 `pinhole` |
   |---|---|
   | TinyCD | −0,117 (0,797 → 0,680) |
   | LightCDNet | −0,043 |
   | Baseline cổ điển (không train) | −0,03 đến −0,05 |

   Baseline cổ điển không train nên mức giảm của nó chỉ do thay đổi tập mẫu. Phần TinyCD giảm thêm nhiều khả năng do model đã nhớ các ảnh trùng lúc train.
6. **Thời gian xử lý một tờ A4** (300 dpi, khoảng 133 patch, không chồng lấn) với LightCDNet:

   | | CPU (4 thread) | GPU (fp32) |
   |---|---|---|
   | Quét toàn tờ | ~10,8 s/tờ | ~0,53 s/tờ |
   | Chỉ ~20 vùng nghi ngờ | ~1,6 s/tờ | ~0,08 s/tờ |

   Máy in tờ rời chạy 15.000 tờ/giờ, tức khoảng 0,24 s/tờ. Như vậy quét toàn tờ không theo kịp, kể cả trên GPU.

## Hạn chế của pilot

- Chỉ chạy 1 seed, và chỉ train 25 epoch. LightCDNet có thể chưa hội tụ.
- Hai model DL có kích thước gần nhau, nên **chưa thấy đường đánh đổi giữa độ chính xác và chi phí**. Cần thêm một model cỡ 1–5M và một model lớn làm mốc tham chiếu.
- CI của `line` (18 ảnh test) và `pinhole` (42 ảnh) rất rộng. Ví dụ chênh lệch `pinhole` giữa LightCDNet và TinyCD có CI từ −0,10 đến +0,29.
- Chưa đo trên ONNX Runtime, chưa thử bf16 khi suy luận, chưa đo bộ nhớ CPU, và chưa tối ưu code ΔE.
- Chưa dùng augmentation dịch ngẫu nhiên. Theo data audit, lỗi luôn nằm giữa patch, nên model có thể học mẹo này.

## Quyết định đề xuất

Kết quả rơi vào hai trường hợp trong bảng quyết định của plan v4:
- "Lightweight vượt rõ classical"
- "Model ít tham số nhưng chạy chậm"

Đề xuất: **GO**, kèm các bổ sung sau:
1. Thêm model cỡ 1–5M và một model lớn để làm mốc tham chiếu.
2. Chạy 3 seed và train lâu hơn.
3. Viết ΔE tối ưu để so sánh tốc độ công bằng.
4. Đo latency trên ONNX Runtime.

## Tái lập

```bash
python scripts/make_splits.py
python scripts/classical_baselines.py
python scripts/train.py --model tinycd --epochs 25 --seed 0
python scripts/train.py --model lightcdnet --epochs 25 --seed 0
python scripts/benchmark_speed.py --threads 4 --runs 200
```

Kết quả được ghi vào các thư mục sau (không commit lên git):

| Thư mục | Nội dung |
|---|---|
| `outputs/classical/` | `results.json` và histogram điểm số theo từng ảnh của baseline cổ điển |
| `runs/<model>_s<seed>/` | `best.pt`, `log.csv`, `hists.npz`, `results.json` |
| `outputs/speed/` | `speed.json` |
