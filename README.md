# Hệ thống MLOps dự đoán khách hàng rời bỏ (Customer Churn)

Đồ án môn NT132.R11 · Nhóm 17 · Dùng cho mục đích học tập.

Hệ thống huấn luyện mô hình dự đoán khách hàng có rời bỏ dịch vụ hay không, đưa mô hình lên chạy qua API, theo dõi chất lượng mô hình khi chạy thật và cảnh báo khi cần huấn luyện lại. Phạm vi dự án là **MLOps Level 1** theo cách chia của Google: tự động hoá pipeline huấn luyện, kiểm định mô hình trước khi đưa lên, quản lý phiên bản mô hình và giám sát. Dự án chưa làm CI/CD.

Mô tả kiến trúc chi tiết: [docs/kien-truc-he-thong.md](docs/kien-truc-he-thong.md)

---

## Mục lục

1. [Tính năng](#1-tính-năng)
2. [Kiến trúc tóm tắt](#2-kiến-trúc-tóm-tắt)
3. [Yêu cầu](#3-yêu-cầu)
4. [Cài đặt và chạy bằng Docker (khuyến nghị)](#4-cài-đặt-và-chạy-bằng-docker-khuyến-nghị)
5. [Kiểm tra hệ thống](#5-kiểm-tra-hệ-thống)
6. [Tạo dữ liệu giả lập và xem giám sát](#6-tạo-dữ-liệu-giả-lập-và-xem-giám-sát)
7. [Thao tác vận hành](#7-thao-tác-vận-hành)
8. [Chạy không dùng Docker](#8-chạy-không-dùng-docker)
9. [Cấu trúc thư mục](#9-cấu-trúc-thư-mục)
10. [Xử lý sự cố](#10-xử-lý-sự-cố)
11. [Thuật ngữ](#11-thuật-ngữ)
12. [Hạn chế và hướng phát triển](#12-hạn-chế-và-hướng-phát-triển)
13. [Ghi công](#13-ghi-công)

---

## 1. Tính năng

- **Huấn luyện tự động:** huấn luyện 4 mô hình (Logistic Regression, Random Forest, Gradient Boosting, XGBoost) và chọn mô hình có F1 cao nhất.
- **Kiểm định trước khi đưa lên:** mô hình mới chỉ thay mô hình đang chạy khi F1 tăng ít nhất 0.005 trên tập kiểm định.
- **Quản lý phiên bản bằng MLflow:** lưu lịch sử huấn luyện, đăng ký phiên bản mô hình, hỗ trợ quay lại phiên bản trước (rollback).
- **API dự đoán (FastAPI):** nhận dữ liệu khách hàng, trả kết quả dự đoán, nhận phản hồi kết quả thật.
- **Giám sát 3 loại drift:** dữ liệu đầu vào, kết quả dự đoán, độ chính xác (dựa trên phản hồi).
- **Cảnh báo:** Prometheus bật cảnh báo khi drift cao hoặc khi dịch vụ ngừng hoạt động; Grafana để vẽ biểu đồ.
- **Huấn luyện định kỳ:** scheduler chạy lại pipeline mỗi 5 phút.

## 2. Kiến trúc tóm tắt

```mermaid
flowchart LR
  S[Scheduler<br/>5 phút/lần] --> TP[Training pipeline]
  TP -- mô hình đạt yêu cầu --> ML[(MLflow<br/>:5000)]
  ML -- nạp mô hình mới --> API[churn-api<br/>:8000]
  U((Người dùng)) -- /predict, /feedback --> API
  API -- log --> MON[churn-monitor<br/>:8001]
  API -- metric --> PR[Prometheus<br/>:9090]
  MON -- metric drift --> PR
  PR --> GF[Grafana<br/>:3000]
  PR -. cảnh báo nên retrain .-> OPS((Người vận hành))
```

| Dịch vụ | Cổng | Vai trò |
|---|---|---|
| `mlflow` | 5000 | Lưu lịch sử huấn luyện và phiên bản mô hình |
| `scheduler` | – | Chạy pipeline huấn luyện định kỳ, báo API và monitor nạp mô hình mới |
| `api` (`churn-api`) | 8000 | API dự đoán |
| `monitor` (`churn-monitor`) | 8001 | Tính drift, xuất metric |
| `prometheus` | 9090 | Thu thập metric, cảnh báo |
| `grafana` | 3000 | Biểu đồ giám sát |

## 3. Yêu cầu

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Docker Desktop (có Docker Compose v2) | mới | Bắt buộc. Cần khoảng **10 GB** ổ đĩa cho các image |
| Git | bất kỳ | Để tải mã nguồn |
| Python | 3.14 | Chỉ cần khi chạy `scripts/generate_traffic.py`, chạy test hoặc chạy không dùng Docker |
| RAM | ≥ 8 GB | Huấn luyện trên ~440.000 dòng dữ liệu |

Các cổng 5000, 8000, 8001, 9090, 3000 trên máy phải đang trống.

## 4. Cài đặt và chạy bằng Docker (khuyến nghị)

Các lệnh dưới đây dùng PowerShell trên Windows. Trên Linux/macOS, lệnh Docker và Git giống hệt; phần môi trường ảo Python xem ghi chú ở bước 4.4.

### 4.1. Tải mã nguồn

```powershell
git clone https://github.com/rosen-kreuz/mlops-nt132.r11.git
cd mlops-nt132.r11
```

Dữ liệu đã có sẵn trong thư mục `data/` (`train_data_new.csv`, `valid_data.csv`), không cần tải thêm.

### 4.2. Khởi động toàn bộ hệ thống

Mở Docker Desktop, đợi Docker chạy xong, rồi chạy:

```powershell
docker compose up --build -d
```

Lần đầu mất vài phút để build image. Kiểm tra các container đã chạy:

```powershell
docker compose ps
```

Kết quả mong đợi: 6 container `mlflow`, `churn-api`, `churn-monitor`, `prometheus`, `grafana`, `churn-scheduler` đều ở trạng thái `running`.

### 4.3. Đợi mô hình đầu tiên được huấn luyện

**Không cần huấn luyện thủ công.** Ngay khi khởi động, scheduler tự huấn luyện mô hình đầu tiên, đưa nó lên production, rồi báo API và monitor nạp mô hình. Quá trình này mất vài phút. Theo dõi tiến trình:

```powershell
docker compose logs -f scheduler
```

Khi thấy dòng `api reloaded: version 1` và `monitor reloaded: version 1` là xong. Nhấn `Ctrl + C` để thoát xem log.

Trước thời điểm đó, API trả lỗi `503 Model is not loaded`. Đây là hành vi bình thường.

### 4.4. (Tuỳ chọn) Tạo môi trường Python trên máy

Cần cho bước 6 (tạo dữ liệu giả lập) và khi chạy test.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

Trên Linux/macOS, thay lệnh kích hoạt bằng `source .venv/bin/activate`.

## 5. Kiểm tra hệ thống

| Địa chỉ | Nội dung |
|---|---|
| http://localhost:8000/docs | Giao diện thử API (Swagger) |
| http://localhost:8000/health | Trạng thái API và phiên bản mô hình |
| http://localhost:5000 | MLflow: lịch sử huấn luyện (Experiments) và phiên bản mô hình (Models) |
| http://localhost:9090/targets | Prometheus: hai target `fastapi` và `drift-monitor` phải ở trạng thái **UP** |
| http://localhost:9090/alerts | Danh sách cảnh báo |
| http://localhost:3000 | Grafana (đăng nhập lần đầu: `admin` / `admin`) |

### Gửi thử một yêu cầu dự đoán

```powershell
$body = @{ Age = 35; Tenure = 24; Usage_Frequency = 20; Support_Calls = 2; Payment_Delay = 0; Subscription_Type = "Basic"; Contract_Length = "Monthly"; Total_Spend = 500; Last_Interaction = 5 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $body
```

Linux/macOS:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"Age":35,"Tenure":24,"Usage_Frequency":20,"Support_Calls":2,"Payment_Delay":0,"Subscription_Type":"Basic","Contract_Length":"Monthly","Total_Spend":500,"Last_Interaction":5}'
```

Kết quả trả về gồm `prediction_id`, `prediction` (1 = rời bỏ, 0 = ở lại) và `probability` (xác suất rời bỏ).

Giá trị hợp lệ: `Subscription_Type` là `Basic`, `Standard` hoặc `Premium`; `Contract_Length` là `Monthly`, `Quarterly` hoặc `Annual`.

### Gửi phản hồi kết quả thật

```powershell
$fb = @{ prediction_id = "<prediction_id vừa nhận>"; actual = 1 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/feedback -ContentType "application/json" -Body $fb
```

## 6. Tạo dữ liệu giả lập và xem giám sát

Monitor chỉ tính drift khi phiên bản mô hình đang chạy đã có **ít nhất 100 lượt dự đoán**. Trước đó các chỉ số hiển thị `NaN` và mức rủi ro là `-1` (chưa đủ dữ liệu).

`scripts/generate_traffic.py` tạo khách hàng giả lập, gửi tới `/predict`, rồi gửi phản hồi tới `/feedback`. Chạy trong môi trường Python ở bước 4.4:

```powershell
python scripts/generate_traffic.py --n 500
```

Mặc định script đọc `data/train_data_new.csv` và `data/valid_data.csv`, lưu khách hàng đã gửi vào `artifacts/new_customers.csv`. Tuỳ chọn khác: `--base-url` (mặc định `http://localhost:8000`), `--delay` (số giây nghỉ giữa các yêu cầu), `--seed`, `--dry-run` (chỉ sinh dữ liệu, không gửi).

Sau đó xem metric drift tại http://localhost:8001/metrics hoặc trên Prometheus.

### Cài Grafana

Repo chưa có dashboard dựng sẵn, cần tạo thủ công:

1. Vào http://localhost:3000, đăng nhập và đổi mật khẩu.
2. **Connections → Data sources → Add data source → Prometheus**, điền URL `http://prometheus:9090`, bấm **Save & test**.
3. **Dashboards → New dashboard → Add visualization**, chọn nguồn Prometheus và nhập truy vấn. Gợi ý:

| Biểu đồ | Truy vấn |
|---|---|
| Số yêu cầu dự đoán mỗi giây | `rate(prediction_requests_total[1m])` |
| Độ trễ dự đoán (p95) | `histogram_quantile(0.95, rate(prediction_latency_seconds_bucket[5m]))` |
| Mức rủi ro drift | `drift_risk_level` |
| Điểm data drift tổng | `overall_data_drift` |
| F1 hiện tại | `model_performance{metric="f1_score"}` |

### Cảnh báo

Định nghĩa trong `deploy/prometheus/alert_rules.yml`, xem tại http://localhost:9090/alerts. Cảnh báo **chỉ để thông báo**, không tự kích hoạt huấn luyện lại.

| Cảnh báo | Khi nào bật |
|---|---|
| `DataDriftHigh` | Rủi ro data drift ở mức cao (2) liên tục 2 phút |
| `PredictionDriftHigh` | Rủi ro prediction drift ở mức cao liên tục 2 phút |
| `ModelPerformanceDrop` | F1 giảm mạnh so với lúc huấn luyện, liên tục 2 phút |
| `ApiDown`, `MonitorDown` | Prometheus không kết nối được dịch vụ trong 1 phút |

## 7. Thao tác vận hành

| Việc cần làm | Lệnh |
|---|---|
| Xem log một dịch vụ | `docker compose logs -f <tên-dịch-vụ>` (ví dụ `api`, `scheduler`) |
| Huấn luyện lại ngay, không đợi lịch | `docker compose restart scheduler` |
| Quay lại phiên bản mô hình trước | `Invoke-RestMethod -Method Post -Uri http://localhost:8000/admin/rollback_and_load` |
| Báo API nạp lại mô hình production | `Invoke-RestMethod -Method Post -Uri http://localhost:8000/admin/reload-production` |
| Dừng hệ thống, giữ dữ liệu | `docker compose down` |
| Xoá sạch để làm lại từ đầu | `docker compose down -v`, sau đó xoá thư mục `artifacts/` |

Ghi chú:
- Rollback trả lỗi `409` nếu chưa có phiên bản cũ (mới huấn luyện một lần). Monitor tự nhận phiên bản mới ở lần thu thập metric kế tiếp.
- `docker compose down -v` xoá luôn dữ liệu MLflow và Grafana. Thư mục `artifacts/` chứa mô hình và log trên máy, phải xoá cùng lúc để hai bên khớp nhau.
- Trên máy có `make`, có thể dùng `make up`, `make down`, `make logs S=api`, `make rollback`. Lưu ý: `make up` yêu cầu có file `.env` (tạo bằng cách chép `.env.example`).

## 8. Chạy không dùng Docker

Dùng khi cần thử code nhanh. Prometheus và Grafana vẫn cần Docker.

1. Làm bước 4.4 để có môi trường Python.
2. Huấn luyện mô hình. Không đặt biến `MLFLOW_TRACKING_URI` thì MLflow ghi vào file `mlflow.db` ở thư mục gốc:

   ```powershell
   python -m churn.training.pipeline
   ```

   Pipeline hỏi `Deploy new training model? (y/N)`, gõ `y` để đưa mô hình lên. Thêm `--auto-promote` để bỏ qua câu hỏi.
3. Chạy API và monitor, mỗi lệnh trong một cửa sổ PowerShell riêng:

   ```powershell
   uvicorn churn.api.main:app --port 8000
   ```

   ```powershell
   uvicorn churn.monitoring.main:app --port 8001
   ```

**Không trộn hai cách chạy.** Khi chạy ngoài Docker, phiên bản mô hình nằm trong `mlflow.db` trên máy; khi chạy bằng Docker, nó nằm trong MLflow server. Nếu muốn chạy pipeline trên máy nhưng ghi vào MLflow của Docker, đặt biến môi trường trước:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

### Chạy test

Cần có mô hình production (chạy bước 2 ở trên trước):

```powershell
python -m pytest
```

## 9. Cấu trúc thư mục

```text
.
├── churn/                        # Mã nguồn (package Python)
│   ├── config.py                 #   Đường dẫn, tên mô hình, địa chỉ MLflow
│   ├── api/main.py               #   API dự đoán (FastAPI, cổng 8000)
│   ├── monitoring/
│   │   ├── main.py               #   Dịch vụ giám sát, xuất metric (cổng 8001)
│   │   └── drift.py              #   Cách tính 3 loại drift và mức rủi ro
│   ├── training/
│   │   ├── pipeline.py           #   Điểm vào của pipeline huấn luyện
│   │   ├── load_data.py          #   Đọc dữ liệu
│   │   ├── feature_engineering.py#   Tạo feature
│   │   ├── preprocessing.py      #   Chia train/test, chuẩn hoá
│   │   ├── train.py              #   Huấn luyện 4 mô hình, ghi vào MLflow
│   │   ├── compare_models.py     #   So mô hình mới với mô hình đang chạy
│   │   └── save_artifacts.py     #   Lưu mô hình và baseline theo phiên bản
│   ├── registry/
│   │   ├── register.py           #   Đăng ký phiên bản vào MLflow Registry
│   │   ├── promote.py            #   Gắn alias production / archived
│   │   └── production.py         #   Đọc mô hình production, rollback
│   └── scheduler/main.py         #   Chạy pipeline định kỳ 5 phút
├── deploy/
│   ├── docker/                   # Dockerfile cho api, monitor, scheduler
│   └── prometheus/               # prometheus.yml, alert_rules.yml
├── scripts/generate_traffic.py   # Tạo dữ liệu giả lập để thử giám sát
├── data/                         # Dữ liệu huấn luyện và kiểm định
├── tests/                        # Test API, metric, mô hình
├── docs/                         # Tài liệu kiến trúc
├── docker-compose.yml            # Định nghĩa 6 dịch vụ
├── Makefile
├── pytest.ini
└── requirements.txt
```

Khi chạy, hệ thống tạo thêm thư mục `artifacts/` (mô hình theo phiên bản `versions/vN/` và các file log). Thư mục này không đưa lên Git.

## 10. Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| API trả `503 Model is not loaded` | Chưa có mô hình production. Đợi scheduler huấn luyện xong (bước 4.3) |
| Log scheduler báo lỗi kết nối MLflow ở lần chạy đầu | MLflow khởi động chậm hơn scheduler. Đợi lượt 5 phút kế tiếp, hoặc chạy `docker compose restart scheduler` |
| Metric drift là `NaN`, rủi ro `-1` | Chưa đủ 100 lượt dự đoán cho phiên bản hiện tại. Chạy `scripts/generate_traffic.py` (bước 6) |
| Prometheus target `DOWN` | Container chưa chạy hoặc bị lỗi. Kiểm tra bằng `docker compose ps` và `docker compose logs <tên-dịch-vụ>` |
| Lỗi `port is already allocated` | Cổng đang bị chương trình khác dùng. Tắt chương trình đó, hoặc đổi cổng trong `docker-compose.yml` |
| Script giả lập báo `UnicodeEncodeError` trên Windows | Chạy bằng `python -X utf8 scripts/generate_traffic.py ...` |
| Muốn làm lại từ đầu | `docker compose down -v`, xoá thư mục `artifacts/`, rồi `docker compose up --build -d` |

## 11. Thuật ngữ

| Thuật ngữ | Giải thích |
|---|---|
| Pipeline huấn luyện | Chuỗi bước tự động: đọc dữ liệu → tạo feature → huấn luyện → kiểm định → lưu mô hình |
| Production | Phiên bản mô hình đang phục vụ người dùng qua API |
| Model Registry | Nơi MLflow lưu các phiên bản mô hình đã đăng ký và nhãn (alias) của chúng (`production`, `archived`) |
| Rollback | Quay lại dùng phiên bản mô hình trước đó |
| Drift | Sự thay đổi so với lúc huấn luyện: dữ liệu đầu vào khác đi, kết quả dự đoán khác đi, hoặc độ chính xác giảm |
| PSI | Chỉ số đo phân bố dữ liệu hiện tại lệch bao nhiêu so với lúc huấn luyện; trên 0.25 là lệch nhiều |
| F1 | Điểm đánh giá mô hình phân loại, cân bằng giữa đoán đúng khách rời bỏ và không báo nhầm; từ 0 đến 1, càng cao càng tốt |
| Feedback | Kết quả thật (khách có rời bỏ hay không) gửi về sau khi đã dự đoán, dùng để đo độ chính xác thực tế |

## 12. Hạn chế và hướng phát triển

- Bước kiểm tra chất lượng dữ liệu trước khi huấn luyện (validate data) chưa được làm.
- Huấn luyện lại theo lịch cố định 5 phút và vẫn dùng dữ liệu trong `data/`, chưa dùng log và phản hồi thu được khi chạy thật.
- Cảnh báo drift chưa tự kích hoạt huấn luyện lại; nhóm đang cân nhắc cơ chế này.
- Grafana chưa có dashboard dựng sẵn.
- Dự kiến: lưu trữ bằng MinIO và PostgreSQL thay cho file cục bộ.

## 13. Ghi công

Cấu trúc ban đầu của dự án tham khảo từ [arpanneupane75/churn-prediction-mlops](https://github.com/arpanneupane75/churn-prediction-mlops). Nhóm mở rộng thêm phần quản lý phiên bản bằng MLflow Registry, rollback, giám sát 3 loại drift, phản hồi kết quả thật, huấn luyện định kỳ và cảnh báo. Một phần mã nguồn được viết với sự hỗ trợ của công cụ AI.
