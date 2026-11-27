"""
Script chạy toàn bộ quy trình thực nghiệm dự án:
1. EDA & Trực quan hóa dữ liệu (Hình 3.1, 3.2, 3.3)
2. Huấn luyện 5-fold CV 5 mô hình cho 2 kịch bản (Bảng 3.6, 3.7 & Hình 3.4)
3. Phân tích sai số, Tuning siêu tham số & Ablation study (Bảng 3.9, 3.10, 3.11, 3.12 & Hình 3.5, 3.6, 3.7, 3.8)
4. Đánh giá Test Set & Lưu Pipeline (Bảng 3.13, 3.14)
5. Cập nhật Báo cáo Word (Học Máy nhóm 7_HoanThien.docx)
"""

from src.eda_runner import run_eda
from src.experiment_runner import run_base_experiments
from src.tuner import run_tuning_and_ablation
from src.final_evaluator import evaluate_and_save_final_models
from src.update_docx import update_report_docx

def main():
    print("==========================================================")
    print(" CHẠY TOÀN BỘ QUY TRÌNH HỌC MÁY - DỰ ĐOÁN ĐIỂM THI G3")
    print("==========================================================\n")
    
    print("[BƯỚC 1] Khảo sát & Khám phá dữ liệu (EDA)...")
    run_eda()
    
    print("\n[BƯỚC 2] Huấn luyện 5 mô hình với 5-Fold Cross Validation...")
    run_base_experiments()
    
    print("\n[BƯỚC 3] Tối ưu siêu tham số & Phân tích bóc tách (Ablation)...")
    run_tuning_and_ablation()
    
    print("\n[BƯỚC 4] Đánh giá trên tập kiểm tra Test Set & Đóng gói mô hình...")
    evaluate_and_save_final_models()
    
    print("\n[BƯỚC 5] Cập nhật số liệu & hình ảnh vào Báo cáo Word...")
    update_report_docx()
    
    print("\n==========================================================")
    print(" ĐÃ HOÀN TẤT TOÀN BỘ DỰ ÁN HỌC MÁY THÀNH CÔNG!")
    print("==========================================================")

if __name__ == "__main__":
    main()
