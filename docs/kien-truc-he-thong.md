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
  R -. chờ duyệt .-> O
  O -- duyệt --> R
  R -- mô hình production --> A
  U((Client)) --> A
  P -. cảnh báo drift .-> O((Vận hành))
```

Vòng đời mô hình:

1. **Huấn luyện**: scheduler chạy pipeline định kỳ (mặc định 30 ngày).
2. **Kiểm định**: mô hình mới chỉ được chọn khi tốt hơn mô hình đang chạy.
3. **Duyệt và triển khai**: mô hình đạt kiểm định vào danh sách chờ duyệt, có thể có nhiều phiên bản cùng chờ. Người quản trị duyệt một bản thì bản đó nhận nhãn `production`, API nạp lại, các bản còn lại hết hạn.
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
| Chờ duyệt | `registry/register.py` | Gắn tag `approval=waiting` sau khi lưu xong, pipeline dừng tại đây |
| Approve | `registry/approve.py` | Duyệt đúng phiên bản bằng `make approve VERSION=N` để đổi production và nạp lại API, Monitor. `make reject VERSION=N` loại phiên bản N khỏi danh sách chờ |
| Promote | `registry/promote.py` | Gắn `production` cho bản mới, `archived` cho bản cũ |

Feature mới: `Avg_Spend_Per_Month`, `Support_Calls_Per_Month`, `Engagement_Score`, `Tenure_Group_Num`, `High_Support_Risk`, `High_Payment_Risk`, cùng hai cột mã hoá `Subscription_Type_Num`, `Contract_Length_Num`.

### 2.3. MLflow

| Alias | Ý nghĩa |
|---|---|
| `production` | Đang phục vụ |
| `archived` | Bản production trước, dùng để rollback |

Một alias chỉ trỏ tới một phiên bản, nên trạng thái duyệt được lưu bằng tag `approval` trên từng phiên bản:

| `approval` | Ý nghĩa |
|---|---|
| `waiting` | Đạt kiểm định, chờ người quản trị duyệt |
| `approved` | Đã duyệt |
| `rejected` | Đã từ chối |
| `expired` | Hết hạn vì duyệt bản khác hoặc rollback |

Tag `compared_with` ghi phiên bản production đã dùng để kiểm định (`none` nếu là lần đầu). Phiên bản chờ chỉ có hiệu lực khi production hiện tại vẫn là phiên bản đó. Duyệt và rollback dùng cùng khóa với huấn luyện. Khi rollback, các bản chờ so với production cũ hết hạn. Trước khi khôi phục một phiên bản, hệ thống loại các bản chờ còn sót từ lần chạy trước của phiên bản đó để tránh việc chúng xuất hiện lại.

F1 của các phiên bản chờ chỉ so được với nhau khi dùng cùng `valid_data.csv`. Nếu thay tệp này, cần huấn luyện lại trước khi duyệt.

Mỗi phiên bản có thư mục `artifacts/versions/vN/` gồm: mô hình, scaler, `metadata.json` (metrics, danh sách feature), `baseline.json` (phân bố feature lúc huấn luyện), `prediction_baseline.json` (phân bố xác suất dự đoán).

Các lệnh huấn luyện, duyệt và từ chối dùng chung khóa `artifacts/training_status.lock`. Người quản trị lấy N từ bảng chờ duyệt trên Grafana. Lệnh duyệt kiểm tra N có trong danh sách chờ trên MLflow hay không. Khi đổi `production` thành công, lỗi ghi tag hoặc tệp trạng thái được báo riêng. Hệ thống vẫn yêu cầu cả hai dịch vụ nạp lại và kiểm tra phiên bản trả về.

Trước khi đổi nhãn, thao tác duyệt hoặc rollback nạp thử các tệp của phiên bản đích bằng cùng hàm mà API và Monitor sử dụng. Hàm này kiểm tra số phiên bản, thứ tự đặc trưng của scaler, số đầu vào của mô hình và sự hiện diện của baseline. Nếu tệp thiếu, không đọc được hoặc không khớp, hệ thống giữ nguyên các nhãn.

### 2.4. API · `churn/api/` · cổng 8000

| Endpoint | Chức năng |
|---|---|
| `POST /predict` | Trả `prediction_id`, `prediction`, `probability` |
| `POST /feedback` | Nhận kết quả thật cho một `prediction_id` |
| `GET /health` | Phiên bản đang chạy, `503` khi chưa có mô hình |
| `GET /metrics` | Số request, lỗi, độ trễ |
| `POST /admin/reload-production` | Cần Bearer token. Nạp lại mô hình `production` |
| `POST /admin/rollback_and_load` | Cần Bearer token. Trả `409` khi đang huấn luyện, đang duyệt, thiếu bản cũ hoặc không nạp được bản cũ. Trả `503` khi mất kết nối MLflow |

API và Monitor dùng chung khóa tệp khi ghi và đọc CSV. Mỗi tiến trình API giữ tập mã dự đoán trong RAM, đọc lần đầu từ CSV rồi chỉ đọc phần mới khi kiểm tra feedback. Có thể dựng lại tập mã sau khi khởi động lại. Chi phí RAM tăng theo số mã và Monitor vẫn đọc toàn bộ log trước khi lấy cửa sổ 500 mẫu. Khóa chống ghi xen kẽ, chưa bảo đảm hai tệp cùng được cập nhật nếu tiến trình bị dừng đột ngột.

Các đầu vào số phải hữu hạn, không âm và tuổi tối đa là 120. API trả 422 khi vi phạm các điều kiện đó. Sau khi dự đoán thành công, API ghi đầu vào và kết quả theo cùng phiên bản vào `production_logs.csv` và `prediction_logs.csv`. Phản hồi hợp lệ được ghi vào `feedback_logs.csv`.

### 2.5. Monitor · `churn/monitoring/` · cổng 8001

Tính trên 500 log gần nhất của phiên bản đang chạy, chưa đủ 500 thì chưa kết luận.

| Drift | Đo gì | Cách tính | Ngưỡng trung bình / cao |
|---|---|---|---|
| Data | Dữ liệu đầu vào thay đổi | Chi-square cho các nhóm đủ mẫu, kiểm định nhị thức chính xác cho nhóm hiếm | p < 0.05/K / p < 0.0027/K, K là số feature |
| Prediction | Kết quả dự đoán thay đổi | Độ lệch tỉ lệ dự đoán rời bỏ; PSI xác suất | 2σ / 3σ; 0.10 / 0.25 |
| Performance | Độ chính xác giảm | Tỉ lệ đoán sai từ feedback so với lúc huấn luyện | tăng 2σ / 3σ |

Cách tính ngưỡng:

- **σ** = √(p × (1 − p) / n), với p là tỉ lệ lúc huấn luyện và n là số mẫu. Ví dụ p = 0.399, n = 500 thì σ = 0.022, mức cao là lệch từ 0.066 trở lên [1]. Hai mức 2σ và 3σ theo DDM [2]; DDM so với mức lỗi thấp nhất từng ghi nhận, ở đây so với mức lỗi lúc huấn luyện.
- **0.05 và 0.0027** là mức ý nghĩa tương ứng với 2σ và 3σ, chia cho số feature theo Bonferroni để kiểm tra nhiều feature không làm tăng báo nhầm [3].
- **PSI** với ngưỡng 0.10 / 0.25 theo Lewis [4]. Với data drift, PSI chỉ cho biết độ lớn, không quyết định mức rủi ro.
- **Mức tổng hợp** (`overall`) lấy mức cao nhất trong các loại: một loại báo drift là đủ [5].

Khi một nhóm chưa xuất hiện trong dữ liệu huấn luyện, xác suất kỳ vọng của nhóm đó bằng 0. Hệ thống bỏ qua tối đa 4 mẫu lẻ thuộc các nhóm mới rồi chuẩn hóa lại số lượng kỳ vọng trên phần còn lại. Từ 5 mẫu mới trong 500 lượt, hệ thống báo rủi ro cao với p-value bằng 0. Đây là quy tắc vận hành của dự án để tránh gộp nhóm mới vào nhóm cũ và bỏ sót thay đổi.

Nhóm hiếm có số mẫu kỳ vọng lớn hơn 0 nhưng dưới 5. Monitor kiểm định nhị thức hai phía cho từng nhóm hiếm, rồi kiểm định Chi-square trên phần còn lại khi còn ít nhất hai nhóm và có quan sát. Khi có nhiều phép thử trong một đặc trưng, Monitor nhân p-value nhỏ nhất với số phép thử và chặn ở 1, sau đó áp dụng ngưỡng Bonferroni cho K đặc trưng. Cách này phát hiện cả trường hợp một nhóm tăng từ 1 lên 475 trong 500 mẫu.

Khi đủ 500 phản hồi nhưng tất cả cùng một nhãn, Monitor vẫn tính tỉ lệ đoán sai và rủi ro hiệu năng. ROC-AUC và mức giảm ROC-AUC được xuất dưới dạng `NaN`.

Chi-square nhạy với cả feature ít quan trọng, nên cần xem thêm PSI và trọng số (`weight_*`) trước khi quyết định retrain.

Mức rủi ro `drift_risk_level{drift_type}` (`data`, `prediction_psi`, `prediction_shift`, `performance`, `overall`): `-1` chưa đủ dữ liệu, `0` thấp, `1` trung bình, `2` cao.

### 2.6. Prometheus · `deploy/prometheus/` · cổng 9090

Thu thập metric mỗi 5 giây. Cảnh báo chỉ để thông báo, không tự kích hoạt retrain.

| Alert | Điều kiện |
|---|---|
| `DataDriftHigh`, `PredictionDriftHigh` | Rủi ro mức 2 trong 2 phút |
| `ModelPerformanceDrop` | Rủi ro performance mức 2 trong 2 phút |
| `ApiDown`, `MonitorDown` | Không kết nối được trong 1 phút |

### 2.7. Grafana · `deploy/grafana/` · cổng 3000

Datasource Prometheus và dashboard **Churn MLOps** được nạp tự động khi khởi động.

| Nhóm | Panel |
|---|---|
| Huấn luyện và duyệt mô hình | Kết quả lần huấn luyện gần nhất, phiên bản chờ duyệt, F1 mô hình cũ và mới, lý do đạt hoặc không đạt |
| Tổng quan | Số feature bị drift, mức rủi ro, request/giây, độ trễ p95, tỉ lệ lỗi, số mẫu có feedback |
| Drift | Mức rủi ro theo loại drift, độ lệch theo σ, prediction drift, PSI, trọng số và mức rủi ro từng feature |
| Hiệu năng | Accuracy, Precision, Recall, F1, ROC-AUC; tỉ lệ đoán sai so với lúc huấn luyện |
| Dịch vụ | Request, lỗi, feedback; độ trễ p50 và p95 |

### 2.8. Scheduler · `churn/scheduler/`

Chạy pipeline ngay khi khởi động, sau đó lặp theo `RETRAIN_INTERVAL_MINUTES` (mặc định 43200 phút, tức 30 ngày). Mỗi lần chạy, pipeline ghi kết quả vào `artifacts/training_status.json` (đang chạy, chờ duyệt, giữ mô hình cũ, lỗi); Monitor đọc file này và xuất thành metric `training_*` cho Grafana.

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

## 4. Tài liệu tham khảo

1. NIST/SEMATECH, *e-Handbook of Statistical Methods*, mục 7.3.3. [Link](https://www.itl.nist.gov/div898/handbook/prc/section3/prc33.htm)
2. J. Gama, P. Medas, G. Castillo, P. Rodrigues, "Learning with Drift Detection", *SBIA*, 286–295, 2004.
3. S. Rabanser, S. Günnemann, Z. Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", *NeurIPS*, 2019. [arXiv](https://arxiv.org/abs/1810.11953)
4. E. M. Lewis, *An Introduction to Credit Scoring*, 1994, dẫn lại theo J. du Pisanie et al., 2023. [arXiv](https://arxiv.org/abs/2303.01227)
5. J. Lu et al., "Learning under Concept Drift: A Review", *IEEE TKDE*, 31(12), 2346–2363, 2018. [arXiv](https://arxiv.org/abs/2004.05785)
6. C. Huyen, "Data Distribution Shifts and Monitoring", Stanford CS 329S, 2022. [Link](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html)
