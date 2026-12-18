# Thử nghiệm AdaBoost trong phân loại nhị phân

**Bành Văn Hiệp · 24021467**

Trên 114 mẫu kiểm thử của bộ Wisconsin Diagnostic Breast Cancer (WDBC), một cây quyết định một tầng phân loại đúng 100 mẫu. Sau 100 vòng, phiên bản đơn giản trong bài giảng phân loại đúng 111 mẫu và AdaBoost theo Freund – Schapire phân loại đúng 112 mẫu. Chênh lệch giữa hai phiên bản chỉ là một mẫu.

## 1. Mục tiêu và công việc thực hiện

Thí nghiệm đặt ra hai câu hỏi. Liệu cách cập nhật trọng số trong bài giảng có tái hiện được các bước minh họa trên trang 25(trong slide bài giảng), Khi thay hệ số nhân cố định và cách bỏ phiếu đa số bằng công thức AdaBoost đầy đủ, kết quả trên cùng dữ liệu thay đổi thế nào.

Trong [main.py](main.py), hàm `stump_search` tìm cây một tầng, `train` thực hiện hai cách cập nhật trọng số, `demo` kiểm tra ví dụ bài giảng và `experiment` chạy thí nghiệm trên UCI. Thuật toán đầy đủ dựa trên [1], dữ liệu thực nghiệm từ [2]. Các điểm đọc từ hình trong [3] chỉ dùng để kiểm tra cách cài đặt.

## 2. Đối chiếu cài đặt với bài giảng

Theo trang 21–23 của [3], mỗi mẫu có nhãn nhị phân. Chương trình quy ước lớp 0 thành −1 và lớp 1 thành +1 để tính tổng phiếu. Mỗi cây chỉ xét một đặc trưng. Với từng đặc trưng, chương trình sắp xếp giá trị, xét ngưỡng giữa hai giá trị phân biệt liên tiếp và thử hai cách gán nhãn trái và phải. Cây có tổng trọng số các mẫu sai nhỏ nhất được chọn. Khi hòa thì ưu tiên đặc trưng có chỉ số nhỏ hơn rồi đến ngưỡng nhỏ hơn, trừ trường hợp đối chiếu riêng ở mục 3.

| Thành phần | Simplified AdaBoost, trang 24 | AdaBoost theo [1], hình 1 |
|---|---|---|
| Khởi tạo | Mỗi mẫu có trọng số 1/n | Giống bài giảng |
| Bộ học yếu | Cây một tầng | Dùng cùng cách tìm cây để so sánh |
| Mẫu sai | Nhân 2 | Nhân exp(αₜ) |
| Mẫu đúng | Giữ nguyên trước chuẩn hóa | Nhân exp(−αₜ) |
| Sau mỗi vòng | Chia cho tổng trọng số | Giống bài giảng |
| Dự đoán | Mỗi cây một phiếu | Mỗi cây có trọng số αₜ |

Gọi εₜ là tổng trọng số đã chuẩn hóa của các mẫu bị cây thứ t phân loại sai. Bản đầy đủ sử dụng

$$
\alpha_t=\frac12\ln\frac{1-\epsilon_t}{\epsilon_t},\qquad
w_{i,t+1}=\frac{w_{i,t}\exp(-\alpha_t y_i h_t(x_i))}{Z_t}.
$$

Ở đây Zₜ là tổng các trọng số mới trước chuẩn hóa. Nếu εₜ = 0,25, tỷ lệ giữa hệ số nhân của mẫu sai và mẫu đúng là 3, trong khi bản đơn giản dùng 2. Khi dự đoán, tổng phiếu dương cho nhãn +1, còn tổng bằng 0 hoặc âm cho nhãn −1. Bản đầy đủ dừng nếu lỗi từ 0,5 trở lên hoặc sau khi gặp cây hoàn hảo. Khi lỗi bằng 0, chương trình chặn mẫu số ở 10⁻¹⁵ để tính log.

## 3. Kiểm tra ví dụ trong slide

Trang 25 dùng bốn điểm xanh (2,2), (2,3), (4,1), (5,4) và bốn điểm đỏ (1,1), (1,4), (3,2), (4,4). Bảng dưới giữ thứ tự này. Mỗi hàng ghi trọng số sau vòng học dưới dạng tử số với mẫu số chung 8 như hình minh họa. Trong tính toán, chương trình chuẩn hóa trọng số theo trang 24. Việc chia mọi trọng số cho cùng một số dương giữ nguyên thứ tự ưu tiên của các cây.

| Vòng | Điều kiện dự đoán xanh | Lỗi có trọng số trước cập nhật | Tử số sau cập nhật |
|---|---|---:|---|
| 0 | Khởi tạo | — | 1 1 1 1 1 1 1 1 |
| 1 | x ≥ 1,5 | 2/8 | 1 1 1 1 1 1 2 2 |
| 2 | x ≥ 4,5 | 3/10 | 2 2 2 1 1 1 2 2 |
| 3 | y ≤ 3,5 | 4/13 | 2 2 2 2 2 1 4 2 |

Hai dãy sau vòng 1 và 2 khớp với dãy in ở trang 25. Thứ tự vòng được suy ra từ hai dãy này. Ở vòng 3, ngưỡng x = 1,5 và y = 3,5 cùng có lỗi 4/13. Chương trình ưu tiên y = 3,5 để đối chiếu hình sau khi kiểm tra đây là một nghiệm tối ưu. Quy tắc ưu tiên riêng này chỉ áp dụng cho ví dụ trang 25.

Sau ba vòng, bỏ phiếu đa số cho **7/8 điểm đúng**. Điểm đỏ (3,2) bị hai cây ở vòng 1 và 3 dự đoán xanh. Dãy trọng số cuối và tỷ lệ 7/8 do chương trình tính thêm. Trang 25 không công bố độ chính xác cuối. Con số **5/6 ở trang 22** thuộc tập kiểm thử khác của ví dụ phân loại nhị phân. Không thể lấy 5/6 làm kết quả chuẩn cho tám điểm huấn luyện trên trang 25 hay cho WDBC. Xem [kết quả từng vòng](results/slide25.csv).

## 4. Dữ liệu và thiết kế thí nghiệm

Bộ WDBC [2] có 569 mẫu, gồm 357 mẫu lành tính (B) và 212 mẫu ác tính (M). Bỏ cột ID và tách nhãn chẩn đoán, còn 30 đặc trưng số mô tả nhân tế bào. Chương trình kiểm tra dữ liệu hữu hạn và mã kiểm tra SHA-256 của tệp gốc. Cây chỉ dùng thứ tự giá trị nên không cần chuẩn hóa thang đo đặc trưng.

Chia phân tầng theo nhãn với 80% huấn luyện và 20% kiểm thử, seed 42. Tập huấn luyện có 285 B và 170 M. Tập kiểm thử có 72 B và 42 M. Cả bốn mô hình dùng [cùng cách chia](results/split.csv). Một cây đơn là mốc đối chiếu. Ba mô hình tổ hợp chạy đến 100 vòng, ghi kết quả tại 1, 3, 5, 10, 20, 50 và 100 vòng. Bản scikit-learn [4] dùng cây sâu tối đa 1, tiêu chí Gini và tốc độ học 1. Hai bản tự cài tối thiểu hóa lỗi phân loại có trọng số, nên có thể chọn cây khác với thư viện.

Lớp dương là M. Accuracy là tỷ lệ đúng trên toàn tập. Precision là tỷ lệ mẫu M thật trong số mẫu được dự đoán M. Recall là tỷ lệ mẫu M được nhận ra trong 42 mẫu M thật. F1 là trung bình điều hòa của Precision và Recall.

## 5. Kết quả và nhận xét

Kết quả ở mốc cuối 100 vòng, ngoại trừ cây đơn. Các chỉ số tính theo phần trăm.

| Mô hình | Accuracy | Precision | Recall | F1 | Báo nhầm B thành M | Bỏ sót M |
|---|---:|---:|---:|---:|---:|---:|
| Một cây | 87,72 | 93,75 | 71,43 | 81,08 | 2 | 12 |
| Simplified AdaBoost | 97,37 | 100,00 | 92,86 | 96,30 | 0 | 3 |
| AdaBoost tự cài | 98,25 | 100,00 | 95,24 | 97,56 | 0 | 2 |
| AdaBoost scikit-learn | 97,37 | 100,00 | 92,86 | 96,30 | 0 | 3 |

![F1 lớp ác tính theo số vòng](results/f1.png)

Ở vòng đầu, cả bốn mô hình có cùng các chỉ số. Với bản đơn giản, số mẫu M bị bỏ sót giảm từ 12 xuống 5 sau ba vòng và còn 3 sau 50 vòng. Từ 50 đến 100 vòng, F1 của bản này giữ ở 96,30%.

Thứ tự các mô hình thay đổi theo số vòng. Tại 50 vòng, F1 của bản thư viện đạt 97,56%, cao hơn bản đầy đủ tự cài (95,00%). Tại 100 vòng, bản thư viện bỏ sót thêm một mẫu so với vòng 50, trong khi bản tự cài nhận ra thêm hai mẫu. Tăng số vòng không bảo đảm F1 luôn tăng.

## 6. Kết luận và giới hạn

Cách nhân đôi trọng số trong bài giảng tái hiện được các dãy trọng số đã cho và giúp giảm đáng kể số mẫu bỏ sót so với một cây đơn trên lần chia này. Ở vòng 100, bản đầy đủ nhận ra 40/42 mẫu M so với 39/42 của bản đơn giản. Chỉ một mẫu đã làm Accuracy thay đổi khoảng 0,88 điểm phần trăm. Thí nghiệm dùng một lần chia và xem nhiều mốc trên cùng tập kiểm thử, nên chưa đủ căn cứ kết luận bản nào luôn tốt hơn hay chọn số vòng tối ưu. Có thể dùng kiểm định chéo trên tập huấn luyện để chọn số vòng và đánh giá một lần trên tập kiểm thử độc lập.

Kết quả đầy đủ có trong [metrics.csv](results/metrics.csv) và [nhật ký hai bản tự cài](results/history.csv). Môi trường đã chạy gồm Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0 và Matplotlib 3.10.8.

## 7. Tài liệu, dữ liệu và nguồn mã

1. Y. Freund và R. E. Schapire (1999). [A Short Introduction to Boosting](https://cseweb.ucsd.edu/~yfreund/papers/IntroToBoosting.pdf), hình 1. Nguồn mã giả và công thức AdaBoost.
2. W. H. Wolberg, W. N. Street, O. L. Mangasarian và cộng sự. [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI Machine Learning Repository. Hai tệp gốc trong thư mục data giữ nguyên, theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
3. Pedro Paredes (2026). *Multiplicative Weights*, tài liệu bài giảng 99MultiplicativeWeights.pdf, trang 21–25. Nguồn thuật toán đơn giản và hình minh họa.
4. Scikit-learn. [AdaBoostClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) và [mã nguồn phiên bản 1.8.0](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_weight_boosting.py). Chương trình gọi thư viện để đối chứng, chia dữ liệu và đánh giá.
