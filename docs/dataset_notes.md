# Ghi chú về dataset Taktpixel2025PD-CD

Ghi chú tạm, rút ra từ `scripts/data_audit.py` (chạy ngày 2026-12-22). Sẽ chỉnh lại khi cần.

Tái lập: `python scripts/data_audit.py`. Kết quả ghi vào `outputs/data_audit/`: `report.txt`, `per_image.csv`, `separability.csv`, `samples.png`.

## Tổng quan

- 5.323 bộ ảnh (A, B, OUT): train 4.267, val 523, test 533. Số lượng theo từng loại lỗi khớp README gốc.
- Mọi ảnh đều là PNG 256×256, RGB 8-bit. Mask OUT cũng lưu RGB, ba kênh giống nhau.
- Mỗi ảnh thuộc đúng một loại lỗi. Loại lỗi là phần đầu tên file.
- Tên file có dạng `<category>_<source>_<product>_<sheet>_<patch>.png`, ví dụ `blackspot_taktpixel_tech_back_00018_0046.png`.
  - `source`: `proofrog` hoặc `taktpixel`.
  - `product`: `a4pera_back`, `a4pera_front`, `kakaku`, `tech_back`, `tech_front`.
  - Tờ in (sheet) = `<source>_<product>_<sheet>`. Tổng cộng có 82 tờ.
- **Mọi ảnh đều có lỗi.** Không có cặp ảnh sạch, nên không đo được tỉ lệ báo động nhầm trên ảnh không lỗi.

## Các vấn đề cần xử lý

### 1. Ảnh trùng hoàn toàn giữa các tập (leakage)

Có 59 nhóm bộ ảnh mà A, B và OUT trùng nhau từng pixel, chỉ khác tên file. 23 nhóm trong số đó nằm ở nhiều tập khác nhau. Ngoài ra tập train còn 40 bản trùng thừa.

| Tập | Số bộ ảnh trùng với train |
|---|---|
| val | `line` 4/17, `pinhole` 6/41 |
| test | `line` 4/18 (22%), `pinhole` 9/42 (21%) |

Các loại lỗi khác không bị trùng.

Cách xử lý: báo kết quả trên cả tập test gốc lẫn tập test đã loại các ảnh trùng với train. Sau khi loại trùng, `line` chỉ còn 14 ảnh test.

### 2. Mask không phải nhị phân

README gốc ghi mask nhận giá trị 0/1, nhưng thực tế mask có đủ 256 mức xám (0–255) và **mọi mask** đều có giá trị trung gian. Khoảng 90% pixel trung gian nằm trong phạm vi 3 px quanh lõi vùng lỗi (lõi là các pixel >127), nên nhiều khả năng đây là viền bị làm mờ hoặc khử răng cưa.

| | blackspot | colorshift | friction | hair | line | pinhole |
|---|---|---|---|---|---|---|
| % pixel dương có giá trị đúng 255 | 32% | 55% | 55% | 26% | **8%** | 26% |
| Số pixel dương: ngưỡng >0 so với >127 | 1,66× | 1,30× | 1,34× | 1,74× | **2,20×** | 1,78× |

Ngoài ra:
- 306 mask không có pixel nào bằng 255.
- 2 mask bị rỗng nếu lấy ngưỡng >127: `train/line_taktpixel_tech_back_00005_0307.png` và `train/line_taktpixel_tech_back_00005_0314.png`.

Cách xử lý: chốt một ngưỡng nhị phân hóa (đề xuất `> 127`) và ghi rõ trong paper. Thêm phân tích độ nhạy của F1 theo ngưỡng (`>0`, `>127`, `==255`), nhất là với `line`.

### 3. Colorshift chiếm phần lớn số pixel lỗi

Diện tích vùng lỗi (ngưỡng >127, tính theo tỉ lệ ảnh):

| | blackspot | colorshift | friction | hair | line | pinhole |
|---|---|---|---|---|---|---|
| Trung vị | 0,4% | 13,8% | 2,9% | 0,5% | 0,7% | 0,2% |
| Số vùng tách rời (trung vị) | 1 | 6 | 2 | 1 | 2,5 | 1 |

`colorshift` chiếm khoảng **87% tổng số pixel lỗi** (16,7 triệu trên 19,1 triệu). Vì vậy F1 tính kiểu micro trên toàn dataset gần như chỉ là F1 của colorshift.

Cách xử lý: dùng **macro-F1** (trung bình 6 loại lỗi) làm thước đo tổng. Nếu báo thêm micro-F1 thì phải giải thích rõ.

### 4. Độ khó theo tín hiệu thô

Baseline: đặt một ngưỡng toàn cục lên ΔE76 (Lab) hoặc lên |A−B| xám, tính F1 cộng dồn pixel cho từng loại lỗi. Ngưỡng được chọn trên toàn bộ dữ liệu nên con số này lạc quan, chỉ dùng để so sánh độ khó tương đối.

| | blackspot | pinhole | colorshift | hair | friction | line |
|---|---|---|---|---|---|---|
| Best-F1 với ΔE | 0,84 | 0,79 | 0,77 | 0,67 | 0,52 | 0,46 |
| Best-F1 với \|A−B\| xám | 0,85 | 0,80 | 0,72 | 0,72 | 0,52 | 0,21 |
| CNR (trung vị) | 28,3 | 9,7 | 7,2 | 13,2 | 4,8 | 4,2 |

CNR là độ tương phản giữa trong và ngoài vùng lỗi: hiệu giữa ΔE trung bình trong vùng lỗi và ΔE trung bình ở nền, chia cho độ lệch chuẩn ΔE của nền.

Nhận xét:
- Xét theo tín hiệu, hai loại khó nhất là `line` và `friction`, không phải `colorshift`.
- Giả thuyết cần kiểm chứng: colorshift khó vì **cấu trúc nhãn**, không phải vì độ tương phản thấp.
  - Mask colorshift là các viền mảnh quanh chữ, nhiều vùng tách rời.
  - Nhiễu nền ΔE của colorshift cao nhất (p99 = 21,5). Cả patch lệch khoảng 2,4 px nhưng nhãn chỉ đánh dấu một phần các mép.
- Với `line`, dùng ΔE tốt hơn hẳn |A−B| xám (0,46 so với 0,21). Hiệu màu chứa nhiều thông tin hơn hiệu độ sáng.

### 5. Loại lỗi bị lẫn với nền và nguồn in

| | Độ xám trung bình của master (trung vị) | Tỉ lệ nền trắng | Hướng thay đổi của B so với A |
|---|---|---|---|
| blackspot | 241 | 90% | tối hơn (−148) |
| colorshift | 228 | 78% | tối hơn (−24) |
| friction | 198 | 55% | sáng hơn (+40) |
| hair | 237 | 86% | tối hơn (−76) |
| line | 138 | 32% | sáng hơn (+13) |
| pinhole | 57 | 0% | sáng hơn (+79) |

Theo sản phẩm (product):
- `line` không có ảnh nào từ `kakaku`.
- 69% ảnh `pinhole` (285/411) đến từ `a4pera_front`.

Hệ quả: khi so độ khó giữa các loại lỗi, kết quả còn phản ánh nền và nguồn in, không chỉ bản chất của lỗi. Cần nói rõ trong phần Discussion và Limitations.

### 6. Lỗi luôn nằm giữa patch

Khoảng cách trung vị từ tâm vùng lỗi đến tâm ảnh: blackspot 2 px, pinhole 3,5 px, hair 9 px, friction 24 px, colorshift 31 px, line 42 px. Điều này khớp với cách dataset được tạo: cắt patch có lề quanh vết lỗi.

Model có thể học mẹo "lỗi thường ở giữa". Khi triển khai với cửa sổ trượt, lỗi không còn nằm giữa nữa. Nên dùng augmentation dịch hoặc cắt ngẫu nhiên, và ghi nhận trong Limitations.

### 7. Split theo patch, không theo tờ in

Cả 82 tờ in đều có mặt ở train, val và test. Benchmark chỉ đo khả năng tổng quát hóa trên các tờ in đã gặp khi train, chưa đo được trên lệnh in mới. Có thể thêm một split chia theo tờ in làm phân tích phụ.

## Những điểm ổn

- **Căn chỉnh tốt:** trên các patch master có nội dung (độ lệch chuẩn xám >20, diện tích lỗi <5%), độ lệch giữa A và B đo bằng phase correlation có trung vị khoảng 0,3 px, p90 ≤ 1,4 px. Riêng colorshift có trung vị 2,4 px, nhưng đó chính là bản chất của lỗi.
  - Trên patch trắng trơn, phase correlation không có ý nghĩa. Bỏ qua cột `shift_px` của các patch này.
- **Ba tập cân bằng:** diện tích lỗi, CNR, độ lệch và độ phức tạp của master có trung vị gần như bằng nhau giữa train, val và test.
- **Patch master trắng trơn:** có 551 patch (độ lệch chuẩn <2), trong đó 275 patch hoàn toàn giống nhau (giấy trắng 255). Chúng thuộc `blackspot` (367), `hair` (178) và `line` (6). Đây là nền trắng giống nhau chứ không phải leakage, vì ảnh B và mask khác nhau.

## Tác động đến kế hoạch thực nghiệm

1. Dùng macro-F1 làm thước đo tổng.
2. Báo kết quả trên cả tập test gốc và tập test đã loại trùng.
3. Chốt ngưỡng ground truth `> 127` và thêm phân tích độ nhạy theo ngưỡng.
4. Baseline cổ điển: ΔE với ngưỡng chọn trên tập val. Không dùng Otsu, vì vùng lỗi chỉ chiếm khoảng 1% ảnh nên histogram không có hai đỉnh.
5. Dùng augmentation dịch ngẫu nhiên. Ghi các yếu tố gây nhiễu (nền, nguồn in, lỗi luôn ở giữa, split theo patch) vào Limitations.

## Việc còn mở

- Mở trực tiếp vài mask để xác nhận giá trị trung gian là do làm mờ hay khử răng cưa.
- Tạo file danh sách tập test và val đã loại trùng.
- Kiểm tra ảnh gần trùng (không giống hệt từng pixel nhưng gần như giống), ví dụ các patch cắt chồng lên nhau trong cùng một tờ in.
- Đối chiếu với protocol của paper gốc khi có bản toàn văn: ngưỡng mask, cách tính F1, có loại trùng hay không.
