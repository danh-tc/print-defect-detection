# Print Defect Detection

Phát hiện lỗi in bằng change detection: so sánh ảnh mẫu (master) với ảnh in thực tế (target) và dự đoán mask vùng lỗi theo từng pixel.

## Yêu cầu

- Python 3.10 trở lên
- Khoảng 1.5 GB dung lượng trống (file zip 640 MB + dữ liệu giải nén 665 MB)
- Linux (Debian/Ubuntu) cần thêm gói venv: `sudo apt install python3-venv`

## Cài đặt

Script setup tạo virtual environment `.venv`, cài thư viện trong `requirements.txt`, rồi tải và giải nén dataset.

**Linux / macOS**

```bash
./setup.sh                  # hoặc: ./setup.sh --skip-download
source .venv/bin/activate
```

**Windows**

```powershell
.\setup.bat                 # hoặc: .\setup.bat -SkipDownload
.\.venv\Scripts\Activate.ps1
```

Muốn chọn bản Python cụ thể thì đặt biến môi trường `PYTHON`, ví dụ `PYTHON=python3.12 ./setup.sh`.

Chạy lại script setup bất cứ lúc nào cũng được: file đã tải và đã giải nén sẽ được bỏ qua.

## Dataset

Dataset: **Taktpixel2025PD-CD** (Taktpixel 2025 Printing Defect Change Detection), [Zenodo record 15318946](https://zenodo.org/records/15318946), giấy phép [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Chỉ tải và giải nén lại dataset (không cài đặt lại môi trường):

```bash
python main.py
```

Script tải tiếp được nếu bị ngắt giữa chừng (file `.part`), tự thử lại khi lỗi mạng, và chỉ giải nén một lần (đánh dấu bằng file `.extracted`).

### Vị trí dữ liệu

```
zenodo_data/
├── Taktpixel2025PD-CD.zip      # file gốc tải về
└── Taktpixel2025PD-CD/         # dữ liệu đã giải nén
    ├── train/  A/ B/ OUT/      # 4,267 bộ ảnh
    ├── val/    A/ B/ OUT/      #   523 bộ ảnh
    ├── test/   A/ B/ OUT/      #   533 bộ ảnh
    ├── README.md               # mô tả gốc của dataset
    └── legalcode.txt           # toàn văn giấy phép
```

- `A/`: ảnh master (mẫu chuẩn, không lỗi)
- `B/`: ảnh target (có lỗi)
- `OUT/`: mask vùng lỗi. README gốc ghi là nhị phân, nhưng thực tế mask là ảnh RGB 3 kênh giống nhau với giá trị 0–255: viền vùng lỗi có giá trị trung gian. Phải chọn ngưỡng nhị phân hóa (ví dụ `> 127`) và ghi rõ khi báo kết quả.

Ba thư mục dùng chung tên file, nên `train/A/x.png`, `train/B/x.png` và `train/OUT/x.png` là một bộ. Tên file bắt đầu bằng loại lỗi, ví dụ `blackspot_taktpixel_tech_back_00018_0046.png`.

### Các loại lỗi

| Loại lỗi    | Mô tả                                       | Train | Val | Test |
|-------------|---------------------------------------------|------:|----:|-----:|
| `blackspot` | Vết bẩn, đốm mực đen                        | 1,262 | 158 |  158 |
| `colorshift`| Lệch màu do bản in không thẳng hàng         | 1,380 | 163 |  169 |
| `friction`  | Mất mực do ma sát hoặc truyền mực kém       |   318 |  39 |   41 |
| `hair`      | Tóc, sợi bám vào mực hoặc bề mặt            |   836 | 105 |  105 |
| `line`      | Vệt mực dài theo chiều chạy máy             |   143 |  17 |   18 |
| `pinhole`   | Lỗ nhỏ mất mực do bụi trên bản in hoặc giấy |   328 |  41 |   42 |

Số lượng lấy theo README gốc của dataset. Chạy `python scripts/data_audit.py` để kiểm tra mask, độ tương phản, ảnh trùng lặp giữa các tập và các thống kê khác. Các đặc điểm và vấn đề đã phát hiện được ghi trong [docs/dataset_notes.md](docs/dataset_notes.md). Dữ liệu mất cân bằng khá mạnh (`line` chỉ có 143 mẫu train), cần lưu ý khi train và khi đánh giá theo từng loại lỗi.

## Cấu trúc dự án

```
.
├── main.py                       # tải và giải nén dataset từ Zenodo
├── src/pdcd/                     # package: đọc dữ liệu, metric, model (TinyCD, LightCDNet)
├── scripts/
│   ├── data_audit.py             # thống kê và kiểm tra dataset (kết quả ở outputs/data_audit/)
│   ├── make_splits.py            # tạo splits/*.txt, gồm val/test đã loại ảnh trùng với train
│   ├── classical_baselines.py    # RGB diff, ΔE và các biến thể (không cần GPU)
│   ├── train.py                  # train và đánh giá một model DL
│   └── benchmark_speed.py        # đo tham số, FLOPs, latency CPU/GPU
├── splits/                       # danh sách ảnh cho từng tập
├── docs/
│   ├── dataset_notes.md          # đặc điểm và vấn đề của dataset
│   └── pilot_results.md          # kết quả pilot benchmark
├── requirements.txt              # thư viện Python (chưa gồm PyTorch)
├── setup.sh / setup.ps1 / setup.bat
└── zenodo_data/                  # dataset (không commit lên git)
```

`.venv/`, `zenodo_data/`, `outputs/`, `runs/`, file zip và checkpoint model đã được liệt kê trong `.gitignore`.

### PyTorch

`requirements.txt` không có PyTorch, vì bản cài phụ thuộc vào GPU. Cần cài riêng sau khi chạy setup. Ví dụ với GPU RTX 50xx (cần CUDA 12.8 trở lên):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```
