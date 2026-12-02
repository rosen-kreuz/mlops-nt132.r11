# Kiến trúc hệ thống MLOps · Dự đoán khách hàng rời bỏ (Churn)

Tài liệu mô tả hệ thống theo code trên nhánh `dotcom-code` và hai sơ đồ kiến trúc của nhóm (sơ đồ Docker Compose và sơ đồ luồng chi tiết).
Mục tiêu của dự án là **MLOps Level 1 theo Google**: tự động hoá pipeline huấn luyện (continuous training), có kiểm định model, registry và giám sát model khi chạy thật. CI/CD (Level 2) chưa nằm trong phạm vi.

- **Phần 1:** Luồng hoạt động tổng thể
- **Phần 2:** Chi tiết từng thành phần

---

## Phần 1. Luồng hoạt động tổng thể

Hệ thống gồm hai khối, chạy chung bằng Docker Compose:

| Khối | Thành phần | Mạng Docker |
|---|---|---|
| **Training pipeline** | Training job (do `scheduler` chạy), MLflow Tracking · Registry | `train_net` |
| **Serving & monitoring** | `churn-api`, `churn-monitor`, Prometheus, Grafana | `deploy_net` |

MLflow và scheduler nằm ở cả hai mạng, vì API và monitor cần đọc model production từ MLflow, còn scheduler cần gọi API để nạp lại model.

```mermaid
flowchart LR
  subgraph train_net[Training pipeline · train_net]
    direction LR
    L[Load] --> V[Validate data] --> FE[Feature engineering] --> P[Preprocessing] --> T[Train] --> VM[Validate model]
    VM -- Pass --> ML[(MLflow<br/>Tracking · Registry)]
  end
  subgraph deploy_net[Serving & monitoring · deploy_net]
    direction LR
    API[churn-api :8000] -- Logs --> MON[churn-monitor :8001]
    MON -- Metrics --> PR[Prometheus :9090]
    API -- API metrics --> PR
    PR -- Metrics --> GF[Grafana :3000]
  end
  U((User)) -- /predict, /feedback --> API
  ML -- Promote → reload --> API
  MON -. Alert: nên retrain .-> L
  S[Scheduler 5 phút] --> L
```

### Vòng đời một model

1. **Huấn luyện.** Scheduler chạy training pipeline mỗi 5 phút, lần đầu chạy ngay khi khởi động. Pipeline nạp dữ liệu, tạo feature, chia train/test, huấn luyện 4 model và chọn model có F1 cao nhất. Mọi lần chạy đều được ghi vào MLflow Tracking.
2. **Kiểm định model.** Model mới được so với model đang chạy production trên tập `valid_data.csv`. Model chỉ được chấp nhận khi F1 tăng ít nhất 0.005, hoặc khi chưa có model nào.
3. **Đăng ký và promote.** Model đạt yêu cầu được đăng ký vào MLflow Model Registry. Artifact được lưu vào `artifacts/versions/vN/`, rồi model được gắn alias `production`; model cũ chuyển sang `archived`.
4. **Nạp lại model.** Scheduler gọi `/admin/reload-production` của API và monitor để hai dịch vụ dùng version mới.
5. **Phục vụ dự đoán.** Người dùng gửi dữ liệu thô của khách hàng vào `/predict`. API tự tạo feature, dự đoán, rồi ghi log đầu vào và kết quả kèm `prediction_id` và version model.
6. **Thu nhận phản hồi.** Khi biết kết quả thật (khách có rời hay không), hệ thống gửi `prediction_id` và `actual` vào `/feedback`.
7. **Giám sát.** Monitor đọc log của version đang chạy và tính 3 loại drift: dữ liệu đầu vào, dự đoán, hiệu năng. Kết quả được xuất thành metric để Prometheus thu thập 5 giây một lần, và Grafana hiển thị.
8. **Cảnh báo.** Khi mức rủi ro drift ở mức cao kéo dài, Prometheus bật alert "nên retrain". Hiện tại **alert chỉ để cảnh báo**, chưa tự kích hoạt retrain; nhóm chưa chốt cơ chế trigger.
9. **Rollback.** Nếu model mới có vấn đề, gọi `/admin/rollback_and_load` để đưa model `archived` trở lại `production`.

---

## Phần 2. Chi tiết từng thành phần

### 2.1. Dữ liệu (`data/`)

| File | Vai trò |
|---|---|
| `train_data_new.csv` | Dữ liệu huấn luyện (~440k dòng) |
| `valid_data.csv` | Tập kiểm định dùng để so model mới với model production (~64k dòng) |

Cột gốc: `CustomerID, Age, Gender, Tenure, Usage Frequency, Support Calls, Payment Delay, Subscription Type, Contract Length, Total Spend, Last Interaction, Churn` (nhãn 0/1).
Cột **Gender bị loại có chủ đích**, vì nhóm đánh giá không liên quan tới hành vi rời bỏ.

### 2.2. Training pipeline (`retraining/`)

Điểm vào: `python -m retraining.retraining_pipeline`. Chạy tay thì pipeline hỏi y/N trước khi promote; scheduler chạy kèm `--auto-promote` để bỏ qua bước hỏi.

| Bước | File / hàm | Nội dung |
|---|---|---|
| Load | `load_data.py` · `load_data()` | Đọc `train_data_new.csv` và `valid_data.csv` |
| Validate data | (chưa làm) | Có trên sơ đồ; dự kiến kiểm tra schema, giá trị null, khoảng giá trị |
| Feature engineering | `feature_engineering.py` | Bỏ dòng thiếu nhãn, bỏ Gender, mã hoá cột phân loại, tạo feature mới (bảng dưới) |
| Preprocessing | `preprocessing.py` | Chia train/test 80/20 có phân tầng (`random_state=42`), chuẩn hoá bằng `StandardScaler` |
| Train | `retrain.py` · `train_models()` | Huấn luyện Logistic Regression, Random Forest, Gradient Boosting, XGBoost; ghi params, metrics và model vào MLflow; chọn model có F1 cao nhất |
| Validate model | `compare_models.py` | Đánh giá model mới và model production trên `valid_data`; deploy khi F1 tăng ≥ 0.005 hoặc khi là lần deploy đầu tiên |
| Registry | `mlflowclient/model_registry.py` | Đăng ký version mới vào Registry, gắn tag metrics, alias `candidate` |
| Save artifact | `save_artifacts.py` | Lưu artifact vào `artifacts/versions/vN/` và log lên MLflow (mục 2.3) |
| Deploy (promote) | `mlflowclient/promote_model.py` | `production` → version mới, `archived` → version cũ, xoá `candidate` |

Sơ đồ chi tiết vẽ thứ tự *Save Artifact → Registry*. Trong code, Registry chạy trước Save Artifact vì thư mục artifact được đặt tên theo số version do Registry cấp.

**Feature sau khi xử lý (15 cột):**

| Nhóm | Feature |
|---|---|
| Giữ nguyên | Age, Tenure, Usage Frequency, Support Calls, Payment Delay, Total Spend, Last Interaction |
| Mã hoá | `Subscription_Type_Num` (Basic 0, Standard 1, Premium 2), `Contract_Length_Num` (Monthly 0, Quarterly 1, Annual 2) |
| Tạo mới | `Avg_Spend_Per_Month` = Total Spend / (Tenure + 1) |
| | `Support_Calls_Per_Month` = Support Calls / (Tenure + 1) |
| | `Engagement_Score` = 0.4·Usage Frequency + 0.3/(Support Calls + 1) + 0.3/(Payment Delay + 1) |
| | `Tenure_Group_Num`: nhóm thâm niên 0–6, 6–12, 12–24, 24–48, 48+ tháng → 0..4 |
| | `High_Support_Risk` = Support Calls > 5, `High_Payment_Risk` = Payment Delay > 10 |

### 2.3. MLflow · Tracking và Registry

- Chạy thành service `mlflow` trong compose (cổng 5000). Backend là SQLite, artifact do chính MLflow server lưu và phục vụ.
- Từ MLflow 3.5, server chỉ nhận request có Host header nằm trong danh sách cho phép, nên compose khai báo `--allowed-hosts "mlflow:*,localhost:*,127.0.0.1:*"` để các container gọi được bằng tên `mlflow`.
- Mọi thành phần lấy địa chỉ MLflow từ biến môi trường `MLFLOW_TRACKING_URI`. Nếu không đặt biến này, code dùng file `mlflow.db` ở thư mục gốc (khi chạy ngoài Docker).
- **Tracking:** mỗi model trong mỗi lần train là một run (experiment `Customer Churn`), lưu params, metrics và model.
- **Registry:** model `Churn_Prediction_Model`, quản lý version bằng 3 alias:

| Alias | Ý nghĩa |
|---|---|
| `candidate` | Version vừa đăng ký, đang chờ promote |
| `production` | Version API và monitor đang dùng |
| `archived` | Version production trước đó, dùng khi rollback |

**Artifact mỗi version** (`artifacts/versions/vN/`):

| File | Nội dung |
|---|---|
| `churn_model.pkl`, `scaler.pkl` | Model và scaler |
| `metadata.json` | Tên model, version, thời điểm tạo, danh sách feature, metrics (accuracy, precision, recall, F1, ROC-AUC) |
| `baseline.json` | Thống kê từng feature trên tập train: mean, std, min, max, phân bố PSI (10 khoảng theo phân vị, hoặc theo giá trị nếu ≤ 10 giá trị khác nhau), trọng số feature (lấy từ độ quan trọng của model) |
| `prediction_baseline.json` | Phân bố xác suất dự đoán trên tập test, tỉ lệ dự đoán "rời", xác suất trung bình |

### 2.4. Serving · `churn-api` (`app.py`, cổng 8000)

| Endpoint | Chức năng |
|---|---|
| `GET /health` | Trạng thái và version model; trả 503 khi chưa có model |
| `POST /predict` | Nhận dữ liệu thô của khách hàng, trả `prediction_id`, `prediction` (0/1), `probability` |
| `POST /feedback` | Nhận `prediction_id` và `actual` (0/1) cho một dự đoán đã có |
| `GET /metrics` | Metric cho Prometheus |
| `POST /admin/reload-production` | Nạp lại model đang gắn alias `production` |
| `POST /admin/rollback_and_load` | Rollback về version `archived` rồi nạp lại; trả 409 nếu chưa có version cũ |

**Luồng của `/predict`:** kiểm tra đầu vào (Pydantic) → tạo feature (dùng chung hàm với pipeline) → ghi `production_logs.csv` (kèm version) → chuẩn hoá → dự đoán → ghi `prediction_logs.csv` → trả kết quả.

Đầu vào gồm `Age, Tenure, Usage_Frequency, Support_Calls, Payment_Delay, Subscription_Type, Contract_Length, Total_Spend, Last_Interaction`.

**Metric:** `prediction_requests_total`, `prediction_errors_total`, `prediction_latency_seconds`, `feedback_received_total`.

**Log** (trong `artifacts/`, dùng chung với monitor qua volume):

| File | Nội dung |
|---|---|
| `production_logs.csv` | Feature đầu vào của từng request + version |
| `prediction_logs.csv` | `prediction_id`, dự đoán, xác suất, version |
| `feedback_logs.csv` | `prediction_id`, nhãn thật |

### 2.5. Giám sát · `churn-monitor` (`app_monitor.py`, `drift_detector.py`, cổng 8001)

Mỗi lần Prometheus gọi `/metrics`, monitor:
1. Kiểm tra alias `production` có đổi không, nếu có thì tự nạp lại baseline của version mới.
2. Lấy **500 dòng log gần nhất của version đang chạy** (cần ít nhất 100 dòng) và tính 3 loại drift.

| Loại drift | Cách tính | Ngưỡng (cảnh báo / nghiêm trọng) | Metric |
|---|---|---|---|
| **Data drift** (đầu vào) | PSI từng feature so với `baseline.json`; điểm tổng = tổng PSI × trọng số feature | PSI 0.10 / 0.25 | `psi_<feature>`, `drift_risk_<feature>`, `weight_<feature>`, `overall_data_drift` |
| **Prediction drift** (đầu ra) | PSI của xác suất dự đoán; độ lệch tỉ lệ dự đoán "rời" so với lúc train | PSI 0.10 / 0.25; độ lệch 0.03 / 0.05 | `prediction_drift_psi`, `prediction_positive_rate`, `prediction_positive_rate_shift` |
| **Performance drift** (độ đúng) | Ghép dự đoán với feedback, tính lại accuracy, precision, recall, F1, ROC-AUC, so với metrics lúc train | F1 giảm 0.03 / 0.05 | `model_performance{metric}`, `model_performance_drop{metric}`, `model_f1_drop`, `model_labeled_samples` |

Mức rủi ro tổng hợp nằm ở `drift_risk_level{drift_type}`: `-1` chưa đủ dữ liệu, `0` thấp, `1` trung bình, `2` cao. Khi chưa đủ dữ liệu, các metric giá trị được đặt `NaN` thay vì `0`, để không bị hiểu nhầm là "không có drift".

Data drift và prediction drift có ngay, không cần nhãn thật, nên dùng để **cảnh báo sớm**. Performance drift cần feedback nên đến chậm hơn, nhưng là thước đo **xác nhận** model đã kém đi.

### 2.6. Prometheus và alert (`prometheus.yml`, `alert_rules.yml`, cổng 9090)

- Thu thập metric 5 giây một lần từ `churn-api:8000` (job `fastapi`) và `monitor:8001` (job `drift-monitor`).
- Alert rule (xem tại `localhost:9090/alerts`). Alert **chỉ để cảnh báo**, không tự kích hoạt retrain:

| Alert | Điều kiện | Mức |
|---|---|---|
| `DataDriftHigh` | `drift_risk_level{drift_type="data"} >= 2` trong 2 phút | warning |
| `PredictionDriftHigh` | rủi ro prediction PSI hoặc độ lệch tỉ lệ ≥ 2 trong 2 phút | warning |
| `ModelPerformanceDrop` | `drift_risk_level{drift_type="performance"} >= 2` trong 2 phút | critical |
| `MonitorDown`, `ApiDown` | Prometheus không gọi được dịch vụ trong 1 phút | critical |

### 2.7. Grafana (cổng 3000)

Đọc dữ liệu từ Prometheus để vẽ dashboard: số request, độ trễ, lỗi, PSI từng feature, mức rủi ro drift, hiệu năng model theo feedback. Datasource và dashboard hiện **dựng tay**, chưa có file cấu hình sẵn trong repo.

### 2.8. Scheduler (`scheduler.py`)

- Dùng APScheduler, chạy training pipeline **mỗi 5 phút** (lần đầu chạy ngay khi container khởi động, không chạy chồng hai lần).
- Chạy pipeline với `--auto-promote`, sau đó gọi `/admin/reload-production` của API và monitor.
- Trên sơ đồ, đây là khối "Training job · trainer". Cơ chế trigger theo drift (mũi tên "Retrain trigger") **chưa chốt**; hiện retrain theo lịch, còn drift chỉ sinh alert.

### 2.9. Rollback (`mlflowclient/rollback_model.py`)

- `rollback()`: đổi chỗ alias, `production` ← version `archived`, `archived` ← version production hiện tại.
- Chỉ giữ được **một** bản `archived`, nên rollback hai lần liên tiếp sẽ quay lại version ban đầu.
- Gọi qua `POST /admin/rollback_and_load` (hoặc `make rollback`). Monitor tự nhận version mới ở lần thu thập metric kế tiếp.

### 2.10. Docker Compose

| Service | Container | Cổng | Mạng | Volume |
|---|---|---|---|---|
| `mlflow` | `mlflow` | 5000 | train_net, deploy_net | `mlflow-data` |
| `scheduler` | `churn-scheduler` | – | train_net, deploy_net | `./artifacts`, `./data` |
| `api` | `churn-api` | 8000 | deploy_net | `./artifacts` |
| `monitor` | `churn-monitor` | 8001 | deploy_net | `./artifacts` |
| `prometheus` | `prometheus` | 9090 | deploy_net | `prometheus.yml`, `alert_rules.yml` |
| `grafana` | `grafana` | 3000 | deploy_net | `grafana-storage` |

Khi khởi động, API và monitor có thể chưa có model. Scheduler sẽ train model đầu tiên ngay lập tức, promote, rồi gọi hai dịch vụ nạp model.
`depends_on` chỉ đợi container khởi động chứ không đợi MLflow sẵn sàng. Vì vậy lần chạy đầu của scheduler có thể lỗi nếu MLflow lên chậm; khi đó scheduler tự chạy lại ở lượt 5 phút kế tiếp.

### 2.11. Công cụ giả lập traffic (`generator.py`)

Sinh khách hàng mới nằm trong khoảng giá trị đã học (không trùng dữ liệu train/test), gọi `/predict`, rồi gửi `/feedback` với nhãn giả lập. Dùng để tạo đủ log cho monitor tính drift khi demo:

```powershell
python generator.py --train data/train_data_new.csv --test data/valid_data.csv --n 500
```

---

## Phụ lục. Khác biệt giữa sơ đồ và code hiện tại

| Trên sơ đồ | Hiện trạng |
|---|---|
| Bước **Validate data** | Chưa làm |
| **Retrain trigger** từ monitor | Chỉ có alert; retrain vẫn chạy theo lịch 5 phút |
| Thứ tự Save Artifact → Registry | Trong code là Registry → Save Artifact |
| Grafana dashboard | Dựng tay, chưa cấu hình sẵn trong repo |
| Retrain dùng dữ liệu mới | Pipeline vẫn train trên file CSV cố định, chưa dùng log và feedback |
