# Kiến trúc hệ thống

## 1. Tổng quan

Hệ thống gồm hai khối chạy bằng Docker Compose:

- **Training** (`train_net`): scheduler chạy pipeline huấn luyện, lưu kết quả vào MLflow.
- **Serving & Monitoring** (`deploy_net`): API phục vụ dự đoán, Monitor tính drift, Prometheus thu thập metric và cảnh báo, Grafana hiển thị.

```mermaid
flowchart LR
  subgraph Training
    S[Scheduler] --> T[Training pipeline] --> R[(MLflow)]
  end
  subgraph Serving & Monitoring
    A[API] --> M[Monitor] --> P[Prometheus] --> G[Grafana]
    A --> P
  end
  R -- mô hình production --> A
  U((Client)) --> A
  P -. cảnh báo drift .-> O((Vận hành))
```

Vòng đời mô hình:

1. **Huấn luyện**: scheduler chạy pipeline định kỳ (mặc định 30 ngày).
2. **Kiểm định**: mô hình mới chỉ được chọn khi tốt hơn mô hình đang chạy.
3. **Triển khai**: mô hình được đăng ký vào MLflow và gắn nhãn `production`, API nạp lại.
4. **Phục vụ**: client gọi `/predict`, sau đó gửi kết quả thật qua `/feedback`.
5. **Giám sát**: Monitor tính drift, Prometheus cảnh báo khi drift cao.
6. **Rollback**: quay về phiên bản trước khi mô hình mới có vấn đề.

## 2. Chi tiết

### 2.1. Dữ liệu

| File | Số dòng | Vai trò |
|---|---|---|
| `data/train_data_new.csv` | ~440k | Huấn luyện |
| `data/valid_data.csv` | ~64k | So sánh mô hình mới với mô hình production |

Cột `Gender` bị loại khỏi feature vì không liên quan tới hành vi rời bỏ.

### 2.2. Training pipeline · `churn/training/`

| Bước | File | Nội dung |
|---|---|---|
| Load | `load_data.py` | Đọc hai file dữ liệu |
| Validate data | `validate_data.py` | Chuẩn hóa thứ tự cột. Loại dòng thiếu giá trị, ngoài miền hoặc trùng đầu vào và nhãn (bỏ qua `CustomerID`, `Gender`). Dừng khi thiếu cột, sai kiểu số, chỉ có một lớp, quá 10% dòng lỗi hoặc không đủ mẫu để chia tập huấn luyện |
| Feature engineering | `feature_engineering.py` | Mã hoá cột phân loại, tạo 6 feature mới |
| Preprocessing | `preprocessing.py` | Chia train/test 80/20, kiểm tra cả hai tập đều có đủ hai lớp trước khi chuẩn hoá bằng `StandardScaler` |
| Train | `train.py` | Logistic Regression, Random Forest, Gradient Boosting, XGBoost; chọn F1 cao nhất |
| Validate model | `compare_models.py` | Retrain: F1 trên `valid_data.csv` tăng ≥ 0.005 và F1 trên tập test 20% giảm ≤ 0.02. Lần đầu (MLflow xác nhận chưa có `production`): F1 hơn mốc luôn đoán rời bỏ ≥ 0.05. Không kết nối được MLflow thì dừng deploy |
| Register | `registry/register.py` | Đăng ký phiên bản mới vào MLflow |
| Save | `save_artifacts.py` | Lưu mô hình và baseline vào `artifacts/versions/vN/` |
| Promote | `registry/promote.py` | Gắn `production` cho bản mới, `archived` cho bản cũ |

Feature mới: `Avg_Spend_Per_Month`, `Support_Calls_Per_Month`, `Engagement_Score`, `Tenure_Group_Num`, `High_Support_Risk`, `High_Payment_Risk`, cùng hai cột mã hoá `Subscription_Type_Num`, `Contract_Length_Num`.

### 2.3. MLflow

| Alias | Ý nghĩa |
|---|---|
| `candidate` | Vừa đăng ký, chờ promote |
| `production` | Đang phục vụ |
| `archived` | Bản production trước, dùng để rollback |

Mỗi phiên bản có thư mục `artifacts/versions/vN/` gồm: mô hình, scaler, `metadata.json` (metrics, danh sách feature), `baseline.json` (phân bố feature lúc huấn luyện), `prediction_baseline.json` (phân bố xác suất dự đoán).

### 2.4. API · `churn/api/` · cổng 8000

| Endpoint | Chức năng |
|---|---|
| `POST /predict` | Trả `prediction_id`, `prediction`, `probability` |
| `POST /feedback` | Nhận kết quả thật cho một `prediction_id` |
| `GET /health` | Phiên bản đang chạy, `503` khi chưa có mô hình |
| `GET /metrics` | Số request, lỗi, độ trễ |
| `POST /admin/reload-production` | Nạp lại mô hình `production` |
| `POST /admin/rollback_and_load` | Rollback và nạp lại; `409` khi không có bản cũ, `503` khi không kết nối được MLflow |

Mỗi request được ghi vào `artifacts/` (`production_logs.csv`, `prediction_logs.csv`, `feedback_logs.csv`) để Monitor đọc.

### 2.5. Monitor · `churn/monitoring/` · cổng 8001

Tính trên 500 log gần nhất của phiên bản đang chạy (cần tối thiểu 100).

| Drift | Đo gì | Cách tính | Ngưỡng trung bình / cao |
|---|---|---|---|
| Data | Dữ liệu đầu vào thay đổi | PSI từng feature, có trọng số | 0.10 / 0.25 |
| Prediction | Kết quả dự đoán thay đổi | PSI xác suất, độ lệch tỉ lệ dự đoán rời bỏ | 0.10 / 0.25; 0.03 / 0.05 |
| Performance | Độ chính xác giảm | F1 từ feedback so với lúc huấn luyện | giảm 0.03 / 0.05 |

**Điểm drift tổng hợp** (`overall_drift_score`):

1. Đưa mỗi loại về thang 0–1 bằng cách chia cho ngưỡng cao rồi chặn ở 1. Prediction lấy giá trị lớn hơn giữa PSI và độ lệch tỉ lệ.
2. Cộng có trọng số: data 0.4, prediction 0.3, performance 0.3. Loại chưa đủ dữ liệu bị bỏ ra, trọng số còn lại được chia lại cho tổng bằng 1.
3. Ngưỡng 0.4 / 0.7.

Mức rủi ro `drift_risk_level{drift_type}` (`data`, `prediction_psi`, `prediction_shift`, `performance`, `overall`): `-1` chưa đủ dữ liệu, `0` thấp, `1` trung bình, `2` cao.

### 2.6. Prometheus · `deploy/prometheus/` · cổng 9090

Thu thập metric mỗi 5 giây. Cảnh báo chỉ để thông báo, không tự kích hoạt retrain.

| Alert | Điều kiện |
|---|---|
| `DataDriftHigh`, `PredictionDriftHigh` | Rủi ro mức 2 trong 2 phút |
| `ModelPerformanceDrop` | Rủi ro performance mức 2 trong 2 phút |
| `OverallDriftHigh` | Điểm drift tổng hợp ≥ 0.7 trong 2 phút |
| `ApiDown`, `MonitorDown` | Không kết nối được trong 1 phút |

### 2.7. Grafana · `deploy/grafana/` · cổng 3000

Datasource Prometheus và dashboard **Churn MLOps** được nạp tự động khi khởi động.

| Nhóm | Panel |
|---|---|
| Tổng quan | Điểm drift tổng hợp, mức rủi ro, request/giây, độ trễ p95, tỉ lệ lỗi, số mẫu có feedback |
| Drift | Mức rủi ro theo loại drift, điểm tổng hợp và data drift, prediction drift, PSI và trọng số từng feature |
| Hiệu năng | Accuracy, Precision, Recall, F1, ROC-AUC; F1 giảm so với lúc huấn luyện |
| Dịch vụ | Request, lỗi, feedback; độ trễ p50 và p95 |

### 2.8. Scheduler · `churn/scheduler/`

Chạy pipeline ngay khi khởi động, sau đó lặp theo `RETRAIN_INTERVAL_MINUTES` (mặc định 43200 phút, tức 30 ngày). Sau mỗi lần chạy, gọi API và Monitor nạp lại mô hình.

### 2.9. Docker Compose

| Service | Cổng | Mạng |
|---|---|---|
| `mlflow` | 5000 | train_net, deploy_net |
| `scheduler` | – | train_net, deploy_net |
| `api` | 8000 | deploy_net |
| `monitor` | 8001 | deploy_net |
| `prometheus` | 9090 | deploy_net |
| `grafana` | 3000 | deploy_net |

## 3. Chưa làm

- Retrain tự động khi có cảnh báo drift.
- Huấn luyện lại trên log và feedback thực tế.
