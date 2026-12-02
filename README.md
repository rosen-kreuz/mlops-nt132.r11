# Customer Churn MLOps

![Python](https://img.shields.io/badge/python-3.12+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![MLflow](https://img.shields.io/badge/MLflow-registry-0194E2)
![Docker](https://img.shields.io/badge/docker-compose-2496ED)

Hệ thống dự đoán khách hàng rời bỏ dịch vụ, triển khai theo **MLOps Level 1** (Google): huấn luyện tự động định kỳ, kiểm định mô hình trước khi đưa lên production, quản lý phiên bản bằng MLflow, giám sát drift bằng Prometheus và Grafana.

Đồ án môn NT132.R11, Nhóm 17.

```mermaid
flowchart LR
  S[Scheduler] --> T[Training pipeline] --> R[(MLflow Registry)]
  R --> A[API] --> M[Monitor] --> P[Prometheus] --> G[Grafana]
  A --> P
```

## Yêu cầu

- Docker Desktop (Docker Compose v2)
- Python 3.12+ (chỉ cần cho script kiểm tra và chạy test)
- `make` (không bắt buộc, xem lệnh tương đương bên dưới)

## Bắt đầu nhanh

```bash
git clone https://github.com/rosen-kreuz/mlops-nt132.r11.git
cd mlops-nt132.r11
make up
make smoke
```

Lần chạy đầu, scheduler huấn luyện mô hình đầu tiên mất vài phút. `make smoke` tự đợi mô hình rồi kiểm tra MLflow, API, Monitor, Prometheus và Grafana.

## Lệnh

| Make | Lệnh tương đương | Mô tả |
|---|---|---|
| `make up` | `docker compose up -d --build` | Build và chạy hệ thống |
| `make smoke` | `python scripts/smoke_test.py` | Kiểm tra toàn bộ hệ thống |
| `make logs S=scheduler` | `docker compose logs -f scheduler` | Xem log một service |
| `make retrain` | `docker compose exec scheduler python -m churn.scheduler.main --once` | Retrain ngay |
| `make rollback` | `curl -X POST http://localhost:8000/admin/rollback_and_load` | Quay về phiên bản trước |
| `make traffic` | `python scripts/generate_traffic.py --n 500` | Gửi dữ liệu giả lập để có drift |
| `make test` | `MLFLOW_TRACKING_URI=http://localhost:5000 python -m pytest` | Chạy test |
| `make down` | `docker compose down` | Dừng hệ thống |
| `make clean` | `docker compose down -v` và xoá `artifacts/` | Xoá toàn bộ dữ liệu |

`make traffic` và `make test` cần cài thư viện: `pip install -r requirements.txt`.

## Chu kỳ retrain

Mặc định 30 ngày. Khi demo, sửa trong `.env` (tạo tự động từ `.env.example` khi chạy `make up`):

```env
RETRAIN_INTERVAL_MINUTES=5
```

Áp dụng: `docker compose up -d scheduler`. Giá trị mặc định nằm trong [churn/scheduler/main.py](churn/scheduler/main.py).

## Dịch vụ

| Service | URL | Ghi chú |
|---|---|---|
| API | http://localhost:8000/docs | Swagger UI để thử `/predict`, `/feedback` |
| Monitor | http://localhost:8001/metrics | Metric drift |
| MLflow | http://localhost:5000 | Experiment và Model Registry |
| Prometheus | http://localhost:9090/alerts | Cảnh báo drift |
| Grafana | http://localhost:3000 | `admin` / `admin`, datasource `http://prometheus:9090` |

Ví dụ request `/predict`:

```json
{
  "Age": 35, "Tenure": 24, "Usage_Frequency": 20, "Support_Calls": 2,
  "Payment_Delay": 0, "Subscription_Type": "Basic", "Contract_Length": "Monthly",
  "Total_Spend": 500, "Last_Interaction": 5
}
```

## Chạy không dùng Docker

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m churn.training.pipeline
uvicorn churn.api.main:app --port 8000
uvicorn churn.monitoring.main:app --port 8001
python -m pytest
```

## Cấu trúc

```text
churn/
├── api/            FastAPI phục vụ dự đoán
├── monitoring/     Tính data, prediction, performance drift
├── training/       Pipeline huấn luyện
├── registry/       Đăng ký, promote, rollback trên MLflow
├── scheduler/      Retrain định kỳ
└── config.py
deploy/
├── docker/         Dockerfile
└── prometheus/     Cấu hình scrape và alert
scripts/            smoke_test.py, generate_traffic.py
data/               Dữ liệu huấn luyện và kiểm định
tests/
docs/               Tài liệu kiến trúc
```

## Tài liệu

- [Kiến trúc hệ thống](docs/kien-truc-he-thong.md)

## Ghi công

Tham khảo từ [arpanneupane75/churn-prediction-mlops](https://github.com/arpanneupane75/churn-prediction-mlops).
