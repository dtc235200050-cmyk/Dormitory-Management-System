# KẾ HOẠCH TRIỂN KHAI DỰ ÁN HỌC MÁY
## Đề tài: Dự đoán điểm thi cuối kỳ của học sinh trung học phổ thông dựa trên dữ liệu học tập

---

### I. TỔNG QUAN ĐỀ TÀI VÀ MỤC TIÊU DỰ ÁN
Dựa trên phân tích chi tiết tệp báo cáo `Học Máy nhóm 7.docx`:
- **Đơn vị & Môn học**: Trường Đại học Công nghệ Thông tin và Truyền thông – Đại học Thái Nguyên, Học phần Học máy (GVHD: Thầy Nguyễn Tuấn Anh).
- **Bộ dữ liệu**: UCI Student Performance (`student-mat.csv`) gồm **395 bản ghi**, **33 thuộc tính** (32 thuộc tính đầu vào và 1 biến mục tiêu `G3`).
- **Biến mục tiêu**: Điểm thi cuối kỳ môn Toán ($G3 \in [0, 20]$) $\rightarrow$ Bài toán **Hồi quy có giám sát (Supervised Regression)**.
- **2 Kịch bản thực nghiệm cốt lõi**:
  1. **Kịch bản 1 (Có G1, G2)**: Dự đoán $G3$ sử dụng toàn bộ 32 đặc trưng, bao gồm cả điểm giai đoạn 1 ($G1$) và giai đoạn 2 ($G2$). (Mô phỏng bài toán dự báo trước kỳ thi cuối kỳ).
  2. **Kịch bản 2 (Không có G1, G2)**: Dự đoán $G3$ chỉ sử dụng 30 đặc trưng nền tảng (nhân khẩu học, điều kiện gia đình, học tập, sinh hoạt, vắng học), loại bỏ hoàn toàn $G1$ và $G2$. (Mô phỏng bài toán cảnh báo sớm nguy cơ học tập ngay từ đầu/giữa kỳ).
- **Các mô hình cần thử nghiệm và so sánh**:
  - Mô hình cơ sở: `DummyRegressor(strategy='mean')`
  - 4 thuật toán hồi quy chính: `Linear Regression`, `Decision Tree Regressor`, `Random Forest Regressor`, `Gradient Boosting Regressor`.
- **Chỉ số đánh giá chính**:
  - **MAE (Mean Absolute Error)**: Tiêu chí chính, cùng đơn vị điểm với $G3$.
  - **RMSE, MSE, $R^2$**: Đánh giá sai số bình phương và mức độ giải thích biến thiên dữ liệu.
- **Mục tiêu đầu ra của chương trình**:
  1. Mã nguồn thực nghiệm hoàn chỉnh, tái lập 100% kết quả (`random_state=42`, K-Fold=5, tỷ lệ train/test 80/20).
  2. Tự động tính toán và điền toàn bộ số liệu vào tất cả các bảng trống `[Điền]` trong Báo cáo (Bảng 3.2, 3.3, 3.6, 3.7, 3.9, 3.10, 3.11, 3.12, 3.13, 3.14).
  3. Xuất toàn bộ 8 hình ảnh biểu đồ học máy chất lượng cao (Hình 3.1 đến Hình 3.8).
  4. Ứng dụng Web Demo trực quan, thân thiện (Streamlit) cho phép giáo viên/học sinh nhập dữ liệu và nhận kết quả dự đoán cùng lời khuyên học tập (cung cấp ảnh chụp màn hình cho Hình 3.9 & 3.10).

---

### II. KIẾN TRÚC HỆ THỐNG VÀ CẤU TRÚC MÃ NGUỒN

Dự án được cấu trúc dạng module chuẩn:

```
hoc-may/
│
├── data/
│   └── student-mat.csv                 # Dữ liệu gốc từ UCI
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Đọc, kiểm tra tính toàn vẹn và phân chia dữ liệu
│   ├── preprocessor.py                 # Scikit-learn Pipeline & ColumnTransformer
│   ├── models.py                       # Khởi tạo mô hình và không gian siêu tham số
│   ├── evaluate.py                     # Đánh giá 5-fold CV, tính MAE, RMSE, MSE, R2
│   ├── visualizer.py                   # Xuất các biểu đồ chuẩn (Hình 3.1 - 3.8)
│   └── tuner.py                        # Tối ưu siêu tham số & Ablation study
│
├── models_saved/
│   ├── best_pipeline_with_g1g2.joblib   # Pipeline kịch bản 1 đã huấn luyện
│   └── best_pipeline_no_g1g2.joblib     # Pipeline kịch bản 2 đã huấn luyện
│
├── outputs/
│   ├── figures/                        # Lưu các file ảnh PNG từ Hình 3.1 đến 3.8
│   │   ├── hinh_3_1_histogram_g3.png
│   │   ├── hinh_3_2_correlation_heatmap.png
│   │   ├── hinh_3_3_scatter_g1_g2_g3.png
│   │   ├── hinh_3_4_mae_comparison.png
│   │   ├── hinh_3_5_actual_vs_predicted.png
│   │   ├── hinh_3_6_residual_distribution.png
│   │   ├── hinh_3_7_learning_curve.png
│   │   └── hinh_3_8_ablation_mae.png
│   ├── tables/                         # Lưu toàn bộ số liệu điền vào báo cáo
│   │   └── report_tables_summary.json (và .md)
│   └── demo_screenshots/              # Ảnh chụp màn hình Demo (Hình 3.9 & 3.10)
│
├── app.py                              # Ứng dụng Web Demo (Streamlit)
├── run_experiments.py                  # Script chạy toàn bộ thực nghiệm tự động
├── update_report.py                    # Script tự động điền số liệu & chèn ảnh vào docx
├── KE_HOACH_DU_AN.md                   # Kế hoạch chi tiết của dự án
└── requirements.txt
```

---

### III. KẾ HOẠCH TRIỂN KHAI TỪNG GIAI ĐOẠN

```mermaid
flowchart TD
    A["Giai đoạn 1: Khám phá & Tiền xử lý (EDA)"] --> B["Giai đoạn 2: Huấn luyện Baseline & 4 Mô hình (5-Fold CV)"]
    B --> C["Giai đoạn 3: Phân tích Sai số & Cải tiến (Ablation, Tuning)"]
    C --> D["Giai đoạn 4: Đánh giá Test Set & Xuất Artifacts"]
    D --> E["Giai đoạn 5: Xây dựng Ứng dụng Web Demo"]
    E --> F["Giai đoạn 6: Hoàn thiện Báo cáo Word & Bàn giao"]
```

#### Giai đoạn 1: Khảo sát, Làm sạch & Phân tích dữ liệu (EDA)
- **Công việc**:
  1. Nạp dữ liệu `student-mat.csv` (phân cách bằng dấu `;`).
  2. Tính toán các đại lượng thống kê mô tả: Min, Mean, Median, Std, Max của `G1, G2, G3, studytime, absences, failures` để điền vào **Bảng 3.2**.
  3. Kiểm tra tính toàn vẹn: Missing values (0 mẫu), Duplicates (0 mẫu), Outliers và kiểu dữ liệu để hoàn thiện **Bảng 3.3**.
  4. Trực quan hóa và xuất file ảnh:
     - **Hình 3.1**: Histogram phân bố điểm $G3$ kèm đường KDE.
     - **Hình 3.2**: Heatmap ma trận tương quan Pearson giữa các thuộc tính số và $G3$.
     - **Hình 3.3**: Biểu đồ phân tán (Scatter plot) giữa $G1, G2$ và $G3$.

#### Giai đoạn 2: Xây dựng Pipeline & Huấn luyện mô hình (5-Fold CV)
- **Công việc**:
  1. Phân chia Train/Test: Tỷ lệ 80/20 (316 mẫu train, 79 mẫu test) với `random_state=42` (**Bảng 3.4**).
  2. Xây dựng Scikit-learn `Pipeline` tích hợp `ColumnTransformer`:
     - Biến phân loại (Categorical): `OneHotEncoder(handle_unknown='ignore')`.
     - Biến định lượng (Numerical): `StandardScaler()` (hoặc passthrough đối với mô hình dạng cây).
     - Đảm bảo độc lập tuyệt đối giữa các fold để chống rò rỉ dữ liệu (Data Leakage).
  3. Huấn luyện và kiểm định chéo 5-fold trên 316 mẫu train cho 5 mô hình:
     - `DummyRegressor(strategy='mean')`
     - `LinearRegression()`
     - `DecisionTreeRegressor(random_state=42)`
     - `RandomForestRegressor(random_state=42)`
     - `GradientBoostingRegressor(random_state=42)`
  4. Thực hiện song song trên cả 2 kịch bản:
     - **Kịch bản 1 (Có G1, G2)**: Tính MAE, RMSE, $R^2$ (TB ± ĐLC) để điền vào **Bảng 3.6**.
     - **Kịch bản 2 (Không có G1, G2)**: Tính MAE, RMSE, $R^2$ (TB ± ĐLC) để điền vào **Bảng 3.7**.
  5. Vẽ và xuất **Hình 3.4**: Biểu đồ so sánh MAE giữa 5 mô hình trong 2 kịch bản.

#### Giai đoạn 3: Phân tích Sai số & Cải tiến mô hình
- **Công việc**:
  1. **Phân tích sai số (Residual Analysis)**:
     - **Hình 3.5**: Scatter plot giữa $G3$ thực tế và $G3$ dự đoán trên tập train/CV kèm đường chéo tham chiếu $y = \hat{y}$.
     - **Hình 3.6**: Phân phối phần dư $e_i = y_i - \hat{y}_i$.
     - Nhận diện các điểm ngoại lai (Outliers) hoặc các nhóm học sinh bị lệch điểm lớn (ví dụ nhóm điểm 0).
  2. **Vẽ Learning Curve (Hình 3.7)**: Đánh giá hiện tượng Overfitting / Underfitting của mô hình khi số mẫu huấn luyện tăng dần.
  3. **Thực nghiệm Cải tiến Đặc trưng (Feature Engineering)**:
     - Tạo thuộc tính biến thiên điểm $\Delta G = G2 - G1$.
     - Đánh giá hiệu quả trước và sau khi bổ sung $\Delta G$ qua 5-Fold CV để điền vào **Bảng 3.9**.
  4. **Thử nghiệm các cấu hình thay thế**: Đánh giá tác động của độ sâu cây, số estimators (**Bảng 3.10**).
  5. **Tối ưu siêu tham số bằng `GridSearchCV`** (5-Fold CV):
     - Decision Tree: `max_depth: [3, 5, 10, 15, None]`, `min_samples_leaf: [1, 2, 4, 8]`.
     - Random Forest: `n_estimators: [100, 200, 300]`, `max_depth: [5, 10, 20, None]`, `min_samples_leaf: [1, 2, 4]`.
     - Gradient Boosting: `n_estimators: [100, 200, 300]`, `learning_rate: [0.01, 0.05, 0.1]`, `max_depth: [2, 3, 4]`.
     - Điền cấu hình tối ưu vào **Bảng 3.11**.
  6. **Phân tích Bóc tách (Ablation Study)**: Tổng hợp bảng so sánh từng bước cải tiến (**Bảng 3.12**) và vẽ **Hình 3.8**.

#### Giai đoạn 4: Đánh giá Mô hình Cuối & Lưu trữ Pipeline
- **Công việc**:
  1. Lựa chọn mô hình tối ưu nhất cho từng kịch bản (tiêu chí: MAE thấp nhất, độ ổn định cao, khả năng giải thích tốt).
  2. Huấn luyện lại mô hình tối ưu trên toàn bộ 316 mẫu train.
  3. Đánh giá kiểm thử khách quan lần duy nhất trên 79 mẫu của **Tập kiểm tra (Test Set)**:
     - Tính MAE, MSE, RMSE, $R^2$ để điền vào **Bảng 3.13**.
     - Hoàn thiện tổng hợp các tiêu chí lựa chọn cho **Bảng 3.14**.
  4. Lưu toàn bộ Pipeline (Preprocess + Model) ra file `.joblib` vào thư mục `models_saved/`.

#### Giai đoạn 5: Xây dựng Ứng dụng Web Demo tương tác (Streamlit)
- **Tính năng của ứng dụng**:
  1. **Lựa chọn kịch bản**:
     - *Kịch bản 1: Đã có điểm kiểm tra G1 & G2* (Độ chính xác cao, dự báo sát ngày thi).
     - *Kịch bản 2: Dự đoán sớm (Chưa có G1 & G2)* (Cảnh báo sớm học sinh có nguy cơ).
  2. **Giao diện nhập liệu thông minh (chia nhóm trực quan)**:
     - Thông tin cá nhân & trường học (Giới tính, tuổi, trường, khu vực sinh sống, tình trạng gia đình).
     - Môi trường & Hỗ trợ gia đình (Học vấn & nghề nghiệp cha mẹ, hỗ trợ từ gia đình/nhà trường).
     - Thói quen học tập & sinh hoạt (Thời gian tự học hàng tuần, số môn nợ/trượt trước đây, số buổi vắng, thời gian rảnh, thói quen tụ tập, sức khỏe).
     - Điểm quá trình G1, G2 (ở Kịch bản 1).
  3. **Kết quả dự đoán trực quan**:
     - Hiển thị điểm số $G3$ dự đoán trên thanh thang điểm 0 - 20 kèm khoảng tin cậy.
     - Phân loại học lực: Xuất sắc ($\ge 16$), Giỏi ($14 - <16$), Khá ($12 - <14$), Trung bình ($10 - <12$), Cần phụ đạo/Nguy cơ ($<10$).
     - Gợi ý hành động can thiệp (Actionable Insights) dựa trên các thuộc tính của học sinh (ví dụ: cần tăng thời gian tự học, hạn chế vắng học, tham gia lớp phụ đạo `paid` hoặc `schoolsup`).
  4. **Dự đoán hàng loạt (Batch Prediction)**: Cho phép tải file CSV danh sách học sinh và xuất file Excel/CSV kết quả dự đoán.
  5. **Chụp ảnh màn hình giao diện (Hình 3.9) và kết quả dự đoán (Hình 3.10)** sẵn sàng để chèn vào báo cáo.

#### Giai đoạn 6: Tự động cập nhật Báo cáo Word (`Học Máy nhóm 7.docx`)
- **Công việc**:
  1. Viết script `update_report.py` sử dụng thư viện `python-docx` để đọc và tìm tất cả các vị trí `[Điền]` và `[Chèn ảnh...]`.
  2. Điền chính xác các con số thực nghiệm vào tất cả các bảng (Bảng 3.2, 3.3, 3.6, 3.7, 3.9, 3.10, 3.11, 3.12, 3.13, 3.14).
  3. Chèn 10 hình ảnh chất lượng cao vào đúng vị trí hình (Hình 3.1 đến Hình 3.10).
  4. Điền các đoạn văn nhận xét định lượng tương ứng theo đúng văn phong học thuật đã đề ra trong báo cáo.
