# Thử nghiệm AdaBoost trên WDBC

**Bành Văn Hiệp · 24021467** · [Đọc báo cáo](REPORT.md) · [Kết quả](results/metrics.csv)

## Chạy bằng Google Colab hoặc Kaggle

1. Tải tệp `AdaBoost.ipynb` về máy. Mở [Colab](https://colab.research.google.com/), chọn **File → Upload notebook**. Trên Kaggle, tạo notebook và chọn **File → Import Notebook**.
2. Dùng CPU và chọn **Runtime → Run all** hoặc **Run All**. Notebook chứa bản nén dữ liệu UCI và mã nguồn, không yêu cầu gắn thêm dataset. Nếu thiếu thư viện, chạy ô lệnh cài đặt ghi ở đầu notebook rồi khởi động lại phiên.
3. Kiểm tra ba dòng ví dụ trang 25, bảng 22 dòng kết quả và biểu đồ. Tải `ket_qua.zip` từ bảng Files của Colab hoặc thư mục working trên Kaggle. Tệp này chứa kết quả chạy lại. Khi thay phiên bản thư viện, cần đối chiếu số liệu với báo cáo.

## Chạy bằng Python 3.12 trên Windows

Tại thư mục chứa main.py, mở PowerShell và chạy lần lượt

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Trên Linux hoặc macOS, dùng `python3 -m venv .venv` rồi thay đường dẫn Python trong hai lệnh cuối bằng `.venv/bin/python`. Chạy lại sẽ ghi đè các tệp kết quả cùng tên.

## Tệp và nguồn

- `main.py` chứa thuật toán và các thí nghiệm. Notebook chứa cùng mã tại thời điểm đóng gói.
- `data/wdbc.data` và `data/wdbc.names` là dữ liệu và mô tả gốc của Wolberg, Street, Mangasarian và cộng sự, [UCI WDBC](https://doi.org/10.24432/C5DW2B), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Không sửa tệp gốc.
- `results/slide25.csv` lưu trọng số dạng tử số trên 8. `split.csv` lưu chỉ số dòng từ 0. `history.csv` ghi đặc trưng từ 0, ngưỡng, nhãn bên trái, lỗi và trọng số cây. `metrics.csv` dùng thang 0–1. `f1.png` dùng phần trăm.
- [Báo cáo và danh mục nguồn](REPORT.md) giải thích cách tái hiện ví dụ bài giảng, bản đầy đủ theo Freund và Schapire cùng cách đối chiếu scikit-learn.
