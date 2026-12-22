# Customer Churn MLOps

![Python](https://img.shields.io/badge/python-3.12+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688)
![MLflow](https://img.shields.io/badge/MLflow-registry-0194E2)
![Prometheus](https://img.shields.io/badge/Prometheus-monitoring-E6522C)
![Docker](https://img.shields.io/badge/docker-compose-2496ED)

Hệ thống MLOps dự đoán khách hàng có rời bỏ dịch vụ (churn) hay không. Repo bao trọn vòng đời của một mô hình học máy khi chạy thật: huấn luyện, kiểm định, đưa lên production, phục vụ qua API, giám sát chất lượng và quay lại phiên bản cũ khi cần.

Đồ án môn NT132.R11, Nhóm 17. Phạm vi: **MLOps Level 1** theo Google (huấn luyện liên tục, chưa có CI/CD).

[Kết quả kiểm thử Docker, bảng đánh giá từng công đoạn và ảnh Grafana, Prometheus](docs/kiem-thu-multi-candidate.md)

## Bài toán

Đây là bài toán **phân loại nhị phân**: với mỗi mẫu đầu vào, mô hình dự đoán một trong hai nhãn và kèm xác suất.

| | Phân loại nhị phân | Áp dụng vào churn |
|---|---|---|
| Đầu vào | Vector feature của một mẫu | 9 thông tin khách hàng: tuổi, thâm niên, tần suất sử dụng, số lần gọi hỗ trợ, số ngày trễ thanh toán, gói dịch vụ, loại hợp đồng, tổng chi tiêu, lần tương tác gần nhất |
| Nhãn | 0 hoặc 1 | `Churn`: 1 rời bỏ, 0 ở lại |
| Đầu ra | Xác suất thuộc lớp 1, ngưỡng 0.5 để ra nhãn | `probability` và `prediction` |
| Đánh giá | Accuracy, Precision, Recall, F1, ROC-AUC | Chọn và so sánh mô hình bằng F1, vì dữ liệu lệch lớp (37% rời bỏ, 63% ở lại) |

Trong thực tế, hành vi khách hàng thay đổi theo thời gian nên mô hình kém dần. Vì vậy cần huấn luyện lại, kiểm định và giám sát liên tục.

Pipeline không gắn chặt với churn. Có thể dùng cho bài toán nhị phân khác (gian lận giao dịch, thư rác, vỡ nợ…) bằng cách thay dữ liệu trong `data/`, phần tạo feature trong `churn/training/feature_engineering.py`, quy tắc dữ liệu trong `validate_data.py`, tên cột nhãn và cột ID trong `preprocessing.py`, `compare_models.py`, và schema đầu vào trong `churn/api/main.py`.

## Kiểm tra dữ liệu

Pipeline sắp xếp các cột theo cùng thứ tự ở cả hai tập. Các dòng thiếu giá trị bắt buộc, ngoài miền hợp lệ hoặc trùng nhau sẽ bị loại. Khi xét trùng, pipeline so sánh các đầu vào mô hình và nhãn `Churn`, bỏ qua `CustomerID` và `Gender`.

Pipeline dừng trước khi huấn luyện nếu thiếu cột bắt buộc, sai kiểu số, chỉ có một lớp nhãn, quá 10% dòng bị loại hoặc phép chia 80/20 khiến một tập thiếu lớp. Tập kiểm định riêng không cần chia lại.

## Tính năng

- **Huấn luyện tự động**: thử 4 thuật toán (Logistic Regression, Random Forest, Gradient Boosting, XGBoost), chọn mô hình có F1 cao nhất. Chạy định kỳ, mặc định 30 ngày một lần. Kết quả mỗi lần chạy hiện trên Grafana.
- **Kiểm định trước khi triển khai**: mô hình mới chỉ được đưa ra duyệt khi F1 trên tập kiểm định tăng ít nhất 0.005 và F1 trên 20% tách từ tập huấn luyện giảm không quá 0.02. Lần triển khai đầu, F1 phải hơn cách luôn đoán "rời bỏ" ít nhất 0.05.
- **Người duyệt trước khi triển khai**: mô hình đạt kiểm định chỉ ở trạng thái chờ. Người quản trị xem F1 trên Grafana rồi duyệt hoặc từ chối; duyệt xong API tự nạp mô hình mới.
- **Quản lý phiên bản**: mọi lần huấn luyện được ghi vào MLflow; bản đang chạy có nhãn `production`, bản trước có nhãn `archived`. Nhiều phiên bản có thể cùng chờ duyệt (tag `approval=waiting`).
- **API dự đoán**: FastAPI nhận dữ liệu khách hàng, trả kết quả, và nhận lại kết quả thật để đo độ chính xác.
- **Giám sát drift**: phát hiện 3 dấu hiệu mô hình xuống cấp (xem [Giám sát](#giám-sát)).
- **Cảnh báo**: Prometheus báo khi drift cao hoặc dịch vụ ngừng hoạt động.
- **Rollback**: quay về phiên bản trước bằng một lệnh.

## Cách hoạt động

```mermaid
flowchart LR
  subgraph Training
    S[Scheduler] --> T[Training pipeline] --> R[(MLflow)]
  end
  subgraph Serving & Monitoring
    A[API] --> M[Monitor] --> P[Prometheus] --> G[Grafana]
    A --> P
  end
  R -. chờ duyệt .-> O
  O -- duyệt --> R
  R -- mô hình production --> A
  U((Client)) --> A
  P -. cảnh báo .-> O((Vận hành))
```

1. **Scheduler** chạy pipeline huấn luyện: đọc dữ liệu, tạo feature, huấn luyện, so sánh với mô hình đang chạy.
2. Nếu mô hình mới tốt hơn, nó được đăng ký vào **MLflow** và vào bảng chờ duyệt trên Grafana. Người quản trị chọn một bản để duyệt thì bản đó nhận nhãn `production`, mô hình cũ chuyển sang `archived`, các bản chờ còn lại hết hạn.
3. **API** nạp mô hình `production` và phục vụ dự đoán. Mỗi yêu cầu và kết quả đều được ghi log.
4. **Monitor** đọc log, so sánh với lúc huấn luyện để tính drift, xuất thành metric.
5. **Prometheus** thu thập metric và bật cảnh báo; **Grafana** hiển thị biểu đồ.
6. Khi mô hình mới có vấn đề, gọi rollback để đưa bản `archived` trở lại.

## Giám sát

| Drift | Câu hỏi trả lời | Cách đo | Cần kết quả thật |
|---|---|---|---|
| Data drift | Dữ liệu đầu vào có khác lúc huấn luyện? | Kiểm định Chi-square từng feature; PSI cho biết độ lớn | Không |
| Prediction drift | Kết quả dự đoán có khác lúc huấn luyện? | Độ lệch tỉ lệ dự đoán rời bỏ theo σ, PSI của xác suất | Không |
| Performance drift | Mô hình có còn đoán đúng? | Tỉ lệ đoán sai theo σ, tính từ phản hồi `/feedback` | Có |

Ngưỡng tự tính theo mô hình và số mẫu: từ 2σ là trung bình, từ 3σ là cao. Mức tổng hợp lấy mức cao nhất trong ba loại. Công thức và tài liệu tham khảo ở [docs/kien-truc-he-thong.md](docs/kien-truc-he-thong.md#25-monitor--churnmonitoring--cổng-8001).

Mức rủi ro: `0` thấp, `1` trung bình, `2` cao, `-1` chưa đủ 500 lượt dự đoán. Cảnh báo chỉ để thông báo, việc retrain vẫn chạy theo lịch.

## Công nghệ

| Thành phần | Công nghệ |
|---|---|
| Huấn luyện | scikit-learn, XGBoost, pandas |
| Quản lý mô hình | MLflow Tracking và Model Registry |
| Phục vụ | FastAPI, Uvicorn |
| Lập lịch | APScheduler |
| Giám sát | Prometheus, Grafana |
| Triển khai | Docker Compose |

## Bắt đầu nhanh

Yêu cầu: Docker Desktop, Python 3.12+ (cho script kiểm tra), `make` (không bắt buộc).

```bash
git clone https://github.com/rosen-kreuz/mlops-nt132.r11.git
cd mlops-nt132.r11
make up
make approve VERSION=1  # ví dụ khi Grafana báo CHỜ DUYỆT cho phiên bản 1
make smoke
```

`make up` dựng 6 dịch vụ. Lần đầu, scheduler mất vài phút để huấn luyện mô hình đầu tiên. API trả `503` cho tới khi mô hình này được duyệt. `make smoke` tự đợi mô hình rồi kiểm tra toàn bộ hệ thống.

| Dịch vụ | URL | Ghi chú |
|---|---|---|
| API | http://localhost:8000/docs | Swagger UI để thử `/predict`, `/feedback` |
| Monitor | http://localhost:8001/metrics | Metric drift |
| MLflow | http://localhost:5000 | Lịch sử huấn luyện và phiên bản mô hình |
| Prometheus | http://localhost:9090/alerts | Cảnh báo |
| Grafana | http://localhost:3000 | `admin` / `admin`, dashboard **Churn MLOps** mở sẵn |

## Sử dụng

**Dự đoán**: gửi `POST /predict`, nhận `prediction_id`, `prediction` (0/1) và `probability`.

```json
{
  "Age": 35, "Tenure": 24, "Usage_Frequency": 20, "Support_Calls": 2,
  "Payment_Delay": 0, "Subscription_Type": "Basic", "Contract_Length": "Monthly",
  "Total_Spend": 500, "Last_Interaction": 5
}
```

API nhận tuổi từ 0 đến 120. Các trường số phải hữu hạn và không âm. Dữ liệu ngoài miền trả HTTP 422. Chỉ các dự đoán thành công mới được ghi vào log drift.

**Phản hồi**: khi biết kết quả thật, gửi `POST /feedback` với `{"prediction_id": "...", "actual": 1}` để Monitor tính performance drift.

**Lệnh vận hành**:

| Make | Lệnh tương đương | Mô tả |
|---|---|---|
| `make up` | `docker compose up -d --build` | Dựng hệ thống |
| `make smoke` | `python scripts/smoke_test.py` | Kiểm tra toàn bộ hệ thống |
| `make logs S=scheduler` | `docker compose logs -f scheduler` | Xem log một dịch vụ |
| `make retrain` | `docker compose exec scheduler python -m churn.scheduler.main --once` | Huấn luyện lại ngay |
| `make approve VERSION=N` | `docker compose exec scheduler python -m churn.registry.approve --version N` | Duyệt phiên bản N và nạp lại API, Monitor |
| `make reject VERSION=N` | `docker compose exec scheduler python -m churn.registry.approve --version N --reject` | Từ chối phiên bản N |
| `make rollback` | `docker compose exec scheduler python -m churn.admin` | Quay về phiên bản trước, có xác thực |
| `make traffic` | `python scripts/generate_traffic.py --n 500` | Gửi dữ liệu giả lập để có drift |
| `make test` | `MLFLOW_TRACKING_URI=http://localhost:5000 python -m pytest` | Chạy test |
| `make down` | `docker compose down` | Dừng hệ thống |
| `make clean` | `docker compose down -v` và xoá `artifacts/` | Xoá toàn bộ dữ liệu |

Thay `N` bằng số phiên bản đã kiểm tra trên Grafana. Nếu đang huấn luyện, có người khác đang duyệt hoặc phiên bản đã đổi, hãy xem lại kết quả trước khi chạy lại lệnh. Khi có nhiều bản chờ, so F1 trong bảng rồi chọn một bản. Các bản còn lại hết hạn vì mới chỉ được so với mô hình cũ.

Trước khi duyệt hoặc rollback, hệ thống nạp thử mô hình, bộ chuẩn hóa, metadata và hai tệp baseline. Nếu tệp bị thiếu hoặc không đọc được, các nhãn MLflow được giữ nguyên.

Sau khi duyệt, hệ thống yêu cầu API và Monitor nạp lại dù ghi tag hoặc trạng thái gặp lỗi. Khi rollback, API nạp ngay và Monitor kiểm tra lại khi nhận `/health` hoặc `/metrics`. Bảng **Phiên bản đang phục vụ** cho biết số phiên bản thực sự trong bộ nhớ từng dịch vụ. Mục **Lần huấn luyện gần nhất** có thể ghi hết hạn nếu người quản trị chọn một bản cũ hơn.

Các đường dẫn `/admin/*` yêu cầu Bearer token. Lệnh duyệt và rollback tự dùng khóa ngẫu nhiên tại `artifacts/.admin-token` trên volume chung. Giữ thư mục này riêng tư, kể cả khi sao lưu. MLflow chỉ công bố cổng trên loopback của máy chủ. Nếu cần nạp lại thủ công từ máy chủ, thay 8000 bằng 8001 cho Monitor.

```bash
curl --fail-with-body -X POST -H "Authorization: Bearer $(cat artifacts/.admin-token)" http://localhost:8000/admin/reload-production
```

Token dùng chung phù hợp cho môi trường thực hành. Chỉ cho máy tin cậy truy cập các cổng dịch vụ. Trước khi mở ra mạng ngoài cần có HTTPS, phân quyền người dùng và kiểm soát truy cập MLflow.

`make traffic` và `make test` cần `pip install -r requirements.txt`. Cài lại các gói sau khi cập nhật để Starlette TestClient dùng `httpx2`.

Mặc định, `python scripts/generate_traffic.py --n 500` sinh khách hàng và dùng một mô hình phụ để mô phỏng nhãn. Dùng `python scripts/generate_traffic.py --n 500 --source validation --out artifacts/replay.csv` để gửi dữ liệu có nhãn Churn từ CSV kiểm định. Cả hai đều ghi vào cửa sổ giám sát của phiên bản hiện tại. Chạy trên môi trường thử riêng. Kết quả từ nhãn mô phỏng không chứng minh mô hình giảm chất lượng ngoài thực tế.

Image huấn luyện có Git và không chứa thư mục `.git`. Khi cây làm việc sạch, `make up` truyền mã commit đầy đủ vào lúc build. Mở một lượt chạy trên MLflow và kiểm tra thẻ `mlflow.source.git.commit`. Nếu dùng Docker Compose trực tiếp với mã nguồn đã xác minh, có thể đặt biến `CHURN_GIT_COMMIT` trước khi build. Nếu thiếu mã hợp lệ, pipeline vẫn chạy và không tự gán mã cho bản Docker.

## Cấu hình

| Biến (`.env`) | Mặc định | Ý nghĩa |
|---|---|---|
| `RETRAIN_INTERVAL_MINUTES` | `43200` (30 ngày) | Chu kỳ huấn luyện lại. Khi demo đặt `5` rồi chạy `docker compose up -d scheduler` |

`.env` được tạo từ `.env.example` khi chạy `make up`.

## Chạy không dùng Docker

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m churn.training.pipeline
python -m churn.registry.approve --version 1  # thay 1 bằng số phiên bản vừa xem
uvicorn churn.api.main:app --port 8000
uvicorn churn.monitoring.main:app --port 8001
python -m pytest
```

Khi chạy cục bộ, đọc số phiên bản và F1 trong `artifacts/training_status.json`. Nếu API và Monitor chưa khởi động, lệnh duyệt có thể báo lỗi nạp lại sau khi đã đổi `production`. Hai dịch vụ sẽ đọc phiên bản mới khi khởi động.

## Cấu trúc

```text
churn/
├── api/            API dự đoán
├── monitoring/     Tính 3 loại drift, xuất metric
├── training/       Pipeline: đọc dữ liệu, tạo feature, huấn luyện, so sánh
├── registry/       Đăng ký, duyệt, promote, rollback trên MLflow
├── scheduler/      Huấn luyện lại định kỳ
└── config.py       Đường dẫn, tên mô hình, địa chỉ MLflow
deploy/
├── docker/         Dockerfile cho api, monitor, scheduler
├── grafana/        Datasource và dashboard nạp sẵn
└── prometheus/     Cấu hình thu thập metric và cảnh báo
scripts/            smoke_test.py, generate_traffic.py
data/               train_data_new.csv (huấn luyện), valid_data.csv (kiểm định)
tests/              Test API, metric, mô hình
docs/               Tài liệu kiến trúc
```

Khi chạy, hệ thống tạo `artifacts/` chứa mô hình theo phiên bản (`versions/vN/`) và log dự đoán.

## Hạn chế

- Cảnh báo drift chỉ để theo dõi. Huấn luyện theo lịch và duyệt thủ công theo thiết kế của nhóm.
- Huấn luyện lại vẫn dùng dữ liệu cố định trong `data/`, chưa dùng log và phản hồi thực tế.

Chi tiết kiến trúc: [docs/kien-truc-he-thong.md](docs/kien-truc-he-thong.md)

## Ghi công

Cấu trúc ban đầu tham khảo từ [arpanneupane75/churn-prediction-mlops](https://github.com/arpanneupane75/churn-prediction-mlops).
