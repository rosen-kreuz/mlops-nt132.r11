# Churn MLOps · Kiểm thử tích hợp

**NT132.R11 · Nhóm 17 · Kiểm thử ngày 20/12/2026 · [Ảnh chụp lại ngày 21/12/2026](#ảnh-dashboard)**

Nhánh `feat/multi-candidate`. Mã đầu vào `ba38fa5`. Bản sửa dịch vụ `e6257f0`, sau đó sửa Monitor và cấu hình Grafana ở `0cee303`.

## Đọc kết quả trong một phút

**Bản tốt nhất vẫn duyệt được sau hai lần train mới hơn.** Khi v2 đang chạy, cả v4, v5 và v6 cùng vượt ngưỡng. Nhóm thử từ chối v5, chọn v4 có F1 kiểm định cao nhất. API và Monitor cùng nạp v4. Bản còn lại v6 hết hạn. Rollback qua lại không làm v7 đã hết hạn xuất hiện trở lại.

![Ba bản chờ cùng so với v2, xếp theo F1 kiểm định](kiem-thu/04-waiting.png)

Cột **Hơn production** lấy F1 kiểm định của bản chờ trừ F1 của v2 trên cùng 64.374 dòng. Chẳng hạn v4 tăng từ 0,8789 lên 0,9293, tức tăng khoảng 5,04 điểm phần trăm. F1 kết hợp khả năng tìm đúng khách rời bỏ và hạn chế báo nhầm. F1 test giữa những lần lấy tập con khác nhau không đo trên cùng một nhóm khách hàng.

![Sau duyệt, số bản chờ là 0 và hai dịch vụ cùng nạp v4](kiem-thu/05-approved.png)

Trong ảnh trên, **Hết hạn duyệt** mô tả lần train gần nhất là v6. Ô **Phiên bản đang phục vụ** bên phải cho biết cả hai dịch vụ đang dùng v4. Lịch sử từng quyết định nằm trong [dữ liệu đối chiếu đã lược bỏ thông tin không cần thiết](kiem-thu/ket-qua.json).

## Ảnh dashboard

Ngày 21/12/2026, nhóm chạy lại tám tình huống trên cụm Docker riêng `nt17shots` sau khi đồng bộ đồng hồ. Bảng dưới ghi giờ chụp theo **giờ Việt Nam (ICT, UTC+7)**. Trên Grafana, ô **Cập nhật lúc** ghi thời điểm thay đổi trạng thái mô hình. Trên Prometheus, cột **Active Since** cho biết điều kiện cảnh báo đã kéo dài bao lâu.

| Giờ chụp | Ảnh | Điều cần xem |
|---|---|---|
| 15:25:44 | [Bản đầu chờ duyệt](kiem-thu/01-waiting.png) | v1 chờ duyệt. API và Monitor chưa nạp mô hình. |
| 15:30:31 | [Ba bản chờ duyệt](kiem-thu/04-waiting.png) | v4, v6 và v5 cùng được so với v2. |
| 15:30:49 | [Sau khi duyệt](kiem-thu/05-approved.png) | API và Monitor cùng chạy v4. Không còn bản chờ. |
| 15:31:54 | [500 mẫu mô phỏng](kiem-thu/06-drift-synthetic.png) | Cả ba nhóm rủi ro đều thấp. |
| 15:32:52 | [500 mẫu kiểm định](kiem-thu/07-drift-validation.png) | Tỉ lệ dự đoán rời bỏ tăng lên 46,8%. Rủi ro về hiệu năng vẫn thấp. |
| 15:36:34 | [500 mẫu cố ý gây lệch](kiem-thu/08-drift-forced.png) | Cả 15 đặc trưng đều lệch. |
| 15:36:41 | [Cảnh báo drift](kiem-thu/09-alerts.png) | Cả ba quy tắc đều ở trạng thái `FIRING`. Prometheus ghi nhận các điều kiện từ 15:33:22. |
| 15:39:32 | [Cảnh báo mất dịch vụ](kiem-thu/10-alerts-down.png) | `ApiDown` và `MonitorDown` đều ở trạng thái `FIRING`. Prometheus ghi nhận mất kết nối từ 15:37:22. |

Kết quả 176/176 ca kiểm thử, `kiem-tra.txt` và `ket-qua.json` thuộc đợt ngày 20/12/2026. Lần chụp lại tập trung vào tám tình huống trong bảng.

## Phạm vi và cách chạy

- Dùng Docker Desktop trên Windows, container Linux x86-64, Python 3.14 và MLflow 3.18.2. Chạy `docker compose up -d --build` với project riêng `nt17qa` và tệp ghi đè để tránh xung đột với cụm cũ. Cổng host của MLflow, API, Monitor, Prometheus và Grafana lần lượt là 15550, 28580, 28581, 19590 và 13500 trên loopback. Grafana thử cho phép đọc ẩn danh để chụp ảnh. Cấu hình đó chỉ có ở cụm thử.
- Dùng volume MLflow và bản sao `data/`, `artifacts/` riêng. Giữ nguyên tập kiểm định và các ngưỡng. Tập con được lấy không hoàn lại từ những dòng CSV gốc bằng `random.Random(17).sample(rows, n)`. Mỗi lần đều phục hồi tệp và cuối đợt đối chiếu SHA-256.
- Chạy `python -m pytest -p no:cacheprovider -W error -v` với `MLFLOW_TRACKING_URI=http://localhost:5000` trong container dùng chung không gian mạng với MLflow thử. Test API dùng TestClient. Test mô hình đọc registry và tệp production thật. Một số test biên dùng đối tượng giả để tạo lỗi. Các lượt HTTP, quyết định, rollback và cảnh báo trong bảng bên dưới chạy riêng qua dịch vụ thật.
- Chạy `python scripts/generate_traffic.py --n 500` trong không gian mạng của API. Lượt thứ hai thêm `--source validation --out artifacts/replay.csv`. Lượt thứ ba cố tình gửi 500 hồ sơ giống nhau và gán nhãn trái với kết quả. Chỉ thử cách kích hoạt cảnh báo trong môi trường cô lập.

## Bảng đánh giá từng công đoạn

| Công đoạn | Việc đã chạy và kết quả | Bằng chứng | Giới hạn |
|---|---|---|---|
| Khởi động | Build đủ 6 dịch vụ. Trước duyệt, dự đoán trả 503, rollback trên mã gốc trả 409. Bản sửa mở cổng API sau khoảng 3,1 giây và Monitor sau 3,7 giây ở lượt đo lại. | [Nhật ký chọn lọc](kiem-thu/kiem-tra.txt) | Mở cổng chưa đồng nghĩa đã có mô hình. Tốc độ phụ thuộc máy và cache. |
| Dữ liệu | 440.832 dòng nguồn, 64.374 dòng kiểm định. Không loại dòng nào. Ghép theo 9 đầu vào, rồi theo 9 đầu vào kèm nhãn đều có 0 dòng chung. | [Kiểm tra CSV](kiem-thu/kiem-tra.txt) | Chưa xác minh nguồn thu thập hay thời hạn định nghĩa churn. Tỉ lệ churn lần lượt 37,17% và 47,37%. |
| Huấn luyện | 7 lần train thành công, mỗi lần 4 thuật toán. MLflow ghi 12 run của mã đầu vào và 16 run của bản sửa. Lượt toàn bộ v4 mất khoảng 107 giây. | [Bản đầu chờ duyệt](kiem-thu/01-waiting.png) · [Run](kiem-thu/kiem-tra.txt) | Đã xác nhận lịch 43.200 phút và lần chạy khi khởi động. Chưa chờ 30 ngày. Dữ liệu train vẫn là CSV cố định. |
| Kiểm định | Lần đầu phải hơn mốc luôn đoán rời bỏ ít nhất 0,05. Lần sau F1 valid phải tăng ít nhất 0,005 và F1 test không giảm quá 0,02. | [Các bản đăng ký](kiem-thu/ket-qua.json) | Tập test đang dùng để chọn thuật toán. Cần tập khác chưa dùng để có đánh giá độc lập cuối cùng. |
| Duyệt | Khi thiếu scaler của v4, hệ thống giữ v2 và đủ 3 bản chờ. Phục hồi scaler, từ chối v5 rồi duyệt v4. V6 hết hạn và lệnh duyệt v6 bị chặn. | [Bảng chờ](kiem-thu/04-waiting.png) · [Sau duyệt](kiem-thu/05-approved.png) | Việc đổi alias, ghi tag và nạp lại dịch vụ gồm nhiều bước. Sau lỗi mạng cần đối chiếu alias và hai endpoint health. |
| Rollback | Chuyển v4 → v2, train v7, rồi chuyển v2 → v4 → v2 → v4. V7 hết hạn ngay lần rời v2, không thể duyệt khi quay lại. Khi đang train, rollback trả 409 và lệnh duyệt bị chặn. | [Các mốc rollback](kiem-thu/ket-qua.json) | Chỉ giữ một alias archived. Monitor đồng bộ khi nhận health hoặc metrics. |
| API và log | 21 đầu vào sai trả 422, hai feedback sai trả 404 và 422. 6 lần gọi quản trị thiếu hoặc sai token trả 401. Với 8 luồng, 64 cặp đầu và 500 cặp gây lệch đều thành công. Trước thử mất dịch vụ, cả 3 CSV có 1.565 dòng, khớp 1.565 ID duy nhất giữa dự đoán và phản hồi. | [Số đo](kiem-thu/ket-qua.json) | Đây là kiểm tra tính đúng khi đồng thời. Chưa đo tải tối đa hoặc chạy bền. Chỉ mục ID dùng RAM tăng theo lịch sử. |
| Lỗi dữ liệu | Tạm cất tệp train rồi đổi tên cột Age trong hai lần riêng. Cả hai dừng trước train, trạng thái failed, v4 tiếp tục phục vụ. | [Nhật ký lỗi](kiem-thu/kiem-tra.txt) | Đã phục hồi hai bản sao. Chưa thử hết dung lượng hay hỏng volume. |
| Mất MLflow | Khi v4 có sẵn trong RAM, predict vẫn trả 200. Rollback và reload trả 503. Sau khi khởi động lại API và Monitor lúc MLflow vẫn tắt, predict trả 503. Hai dịch vụ tự nạp lại v4 khi MLflow trở lại và được gọi health. | [Đo trước và sau sửa](kiem-thu/kiem-tra.txt) | Truy vấn DNS vẫn có thể mất khoảng 4 giây, rollback gần 8 giây. Lần đầu Monitor vượt ngưỡng 5 giây. Sau khi loại truy vấn lặp, Prometheus ghi nhận up ở 4,05 giây trên máy thử. |
| Drift và cảnh báo | 33 biểu thức dashboard được Prometheus chấp nhận. 3 quy tắc drift chuyển từ pending sang firing khi dữ liệu bị ép lệch. | [Drift](kiem-thu/08-drift-forced.png) · [Cảnh báo](kiem-thu/09-alerts.png) | Trong ảnh ngày 21/12, cả hai chỉ số của PredictionDriftHigh (PSI và tỉ lệ dự đoán rời bỏ) đều ở trạng thái firing. Cảnh báo không tự kích hoạt huấn luyện. |
| Dừng dịch vụ | Tắt riêng API và Monitor, quan sát ApiDown và MonitorDown, khởi động lại rồi kiểm tra cả 2 endpoint health và chạy smoke. | [Ảnh Prometheus](kiem-thu/10-alerts-down.png) · [Kết quả sau khôi phục](kiem-thu/kiem-tra.txt) | Chưa mô phỏng hỏng toàn bộ máy chủ. |
| Kiểm thử tự động | 174/174 ca đạt trên v2 và v4. Sau khi bổ sung kiểm thử mất registry, **176/176** ca đạt trên v4. Smoke **9/9** trước và sau sự cố. | [Kết quả kiểm thử](kiem-thu/kiem-tra.txt) | Lần đầu phát hiện trùng tên chỉ số khi import API và Monitor trong cùng tiến trình. Đã đổi tên và chạy lại. Thử nghiệm không thay thế kiểm thử dài hạn. |
| Scheduler | Khi dừng scheduler đang rảnh, `docker-init` là tiến trình cha, Python nhận tín hiệu dừng, container thoát 143 và Docker không báo lỗi. | [Trạng thái tiến trình](kiem-thu/kiem-tra.txt) | Chưa thử cưỡng bức dừng giữa khi đang ghi mô hình, chưa thể khẳng định mọi tình huống zombie đã được loại bỏ. |

## Kết quả mô hình

Lượt v4 dùng 352.665 dòng để khớp mô hình và 88.167 dòng để so bốn thuật toán. Scaler chỉ học từ phần huấn luyện. Quy tắc hiện tại chọn F1 cao nhất nên XGBoost được chọn dù Random Forest có ROC-AUC nhỉnh hơn.

| Thuật toán | Accuracy | Precision | Recall | F1 test | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,8203 | 0,7719 | 0,7331 | 0,7520 | 0,8923 |
| Random Forest | 0,9253 | 0,8738 | 0,9341 | 0,9029 | 0,9874 |
| Gradient Boosting | 0,9215 | 0,8694 | 0,9282 | 0,8978 | 0,9859 |
| XGBoost | 0,9256 | 0,8723 | 0,9369 | **0,9035** | 0,9873 |

| Bản | Dòng nguồn trước chia | So với | F1 valid | F1 test | Quyết định trong cụm thử |
|---|---:|---|---:|---:|---|
| v1 | 440.832 | Chưa có | 0,9293 | 0,9035 | Hết hạn khi chọn v2 |
| v2 | 1.200 | Chưa có | 0,8789 | 0,8506 | Cố ý duyệt bản thấp để kiểm tra việc vượt ngưỡng ở các lần tiếp theo |
| v3 | 7.500 | Chưa có | 0,9019 | 0,8917 | Từ chối, v1 và v2 vẫn chờ |
| v4 | 440.832 | v2 | 0,9293 | 0,9035 | Duyệt, cuối bài thử là production |
| v5 | 7.500 | v2 | 0,9019 | 0,8917 | Từ chối, v4 và v6 vẫn chờ |
| v6 | 35.000 | v2 | 0,9146 | 0,8894 | Hết hạn khi chọn v4 |
| v7 | 7.500 | v2 sau rollback | 0,9019 | 0,8917 | Hết hạn khi rollback trở lại v4 |

## Ba câu hỏi khi đọc drift

1. **Khách hàng có thay đổi không?** Monitor so số người trong từng nhóm với tỉ lệ lúc train. Ví dụ, 500 người cùng loại hợp đồng là dấu hiệu rất khác so với tập có đủ ba loại. Chi-square là cách đánh giá mức khác biệt của các số đếm. Nhóm rất hiếm được xử lý riêng.
2. **Đầu ra có thay đổi không?** Hệ thống theo dõi cả tỉ lệ dự đoán rời bỏ và phân bố xác suất. PSI đo mức dịch chuyển của phân bố. Với 500 mẫu CSV, mô hình dự đoán rời bỏ 234 người, cao hơn mốc khoảng 200 người lúc train. Chỉ riêng chênh lệch này đã lên mức cao dù PSI vẫn thấp.
3. **Mô hình có sai nhiều hơn không?** Cần ghép từng dự đoán với nhãn phản hồi. Mốc lỗi của v4 là 7,44%. Lượt CSV chỉ sai 29 người trong 500, tức 5,8%. Cảnh báo thay đổi đầu ra trong lượt này không đủ để kết luận chất lượng đã giảm.

| Cửa sổ v4 | Dữ liệu | Dự đoán rời bỏ | PSI | Tỉ lệ sai | Mức tổng hợp |
|---|---|---:|---:|---:|---|
| [500 mẫu mô phỏng](kiem-thu/06-drift-synthetic.png) | Thấp | 38,8% | 0,0200 | 42/500 = 8,4% | Thấp |
| [500 mẫu lấy từ validation](kiem-thu/07-drift-validation.png) | Thấp | 46,8% | 0,0559 | 29/500 = 5,8% | Cao do tỉ lệ dự đoán |
| [500 mẫu cố ý gây lệch](kiem-thu/08-drift-forced.png) | Cao, 15/15 đặc trưng | 0% | 8,2810 | 500/500 = 100% | Cao ở cả ba nhóm |

Lượt cuối dùng một hồ sơ lặp lại và cố tình gửi phản hồi ngược. Chỉ có một lớp phản hồi nên ROC-AUC không xác định. Lượt đầu dùng mô hình phụ học từ tập train và loại Gender. Lượt thứ hai dùng nhãn sẵn có trong tập kiểm định. Không lượt nào là hành vi khách hàng phát sinh sau triển khai.

**Kiểm tra bổ sung ngoài luồng HTTP.** Dùng baseline v4 và lấy 500 dòng không lặp trong từng cửa sổ từ tập khớp mô hình, seed từ 0 đến 399. Hàm phát hiện data drift cho 384 cửa sổ thấp, 16 trung bình và 0 cao. Thay riêng từng cột thành tuổi 65, số lần gọi hỗ trợ 10, trễ thanh toán 25 hoặc mã hợp đồng 0 đều bị phát hiện đúng cột. Kết quả 0/400 không khẳng định sẽ không bao giờ báo nhầm. Nhóm từng ghi nhận 0,5% bằng cách lấy mẫu khác chưa có đủ thông tin để tái lập chính xác.

Sau khi khởi động lại dịch vụ, chạy lại bộ 500 hồ sơ mô phỏng cho đủ 500 dự đoán và 500 phản hồi. Cả ba nhóm drift trở về mức thấp. Tệp [nhật ký chọn lọc](kiem-thu/kiem-tra.txt) ghi lại các giá trị sau phục hồi.

## Giới hạn vận hành

- Mỗi lần khởi động scheduler có một lượt train, sau đó theo lịch 30 ngày. Cảnh báo không tự train, không tự duyệt. Thông báo train vẫn nằm trên Grafana. Phạm vi này không gồm CI/CD.
- MLflow chạy 1 worker, tắt job nền, đo được khoảng 432–444 MiB trong những lần quan sát. Đây là số đo tức thời, chưa phải đỉnh RAM hay thử nghiệm đối chứng. Máy chủ MLflow vẫn phát cảnh báo thư viện về `starlette.middleware.wsgi` khi khởi động.
- Trên Linux x86-64, chuyển sang XGBoost CPU. Theo `docker compose images`, dung lượng hiển thị của API và Monitor giảm từ 580 xuống 322 MB mỗi image, Scheduler và MLflow từ 615 xuống 357 MB. `docker image ls` hiển thị dung lượng khác, lần lượt khoảng 1,42 và 1,56 GB trên bản mới. Các image chia sẻ layer. Đã ghim các gói Python trực tiếp, chưa khóa mọi phụ thuộc bắc cầu hay digest của image nền.
- Token quản trị dùng chung trên volume. Cần bảo vệ thư mục này và giới hạn quyền truy cập máy chủ. Chưa có phân quyền theo cá nhân, HTTPS hay bài thử chịu tải dài hạn. Feedback công khai chỉ phù hợp môi trường tin cậy.

## Tệp thay đổi so với ba38fa5

| Phần | Tệp |
|---|---|
| Quản trị và dữ liệu phục vụ | `churn/admin.py`, `churn/api/main.py`, `churn/logs.py`, `churn/monitoring/drift.py`, `churn/monitoring/main.py` |
| Quyết định MLflow | `churn/registry/approve.py`, `churn/registry/production.py`, `churn/registry/promote.py` |
| Dựng và vận hành | `Makefile`, `docker-compose.yml`, `requirements.txt`, `scripts/generate_traffic.py` |
| Giám sát | `deploy/grafana/dashboards/churn.json`, `deploy/grafana/provisioning/dashboards/dashboards.yml`, `deploy/prometheus/prometheus.yml`, `deploy/prometheus/alert_rules.yml` |
| Kiểm thử | `tests/test_approval.py`, `tests/test_deploy_safety.py`, `tests/test_operations.py` |
| Hướng dẫn và kết quả | `README.md`, `docs/kien-truc-he-thong.md`, `docs/kiem-thu-multi-candidate.md`, 8 ảnh PNG, `ket-qua.json` và `kiem-tra.txt` trong `docs/kiem-thu/` |
