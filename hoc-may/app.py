import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import random

# Cấu hình Web App với layout dạng ứng dụng phần mềm (Dashboard App Shell)
st.set_page_config(
    page_title="EduPredict · Hệ thống Quản trị & Dự báo Học lực",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# GIAO DIỆN SƯ PHẠM THÂN THIỆN (EDUCATIONAL APP)
# Tone màu: Xanh dương sư phạm (Educational Blue), xám dịu (Slate), trắng sạch sẽ.
# Đã loại bỏ hoàn toàn các vạch đỏ mặc định và các khối CSS lỗi.
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f172a;
    background-color: #f8fafc;
}
#MainMenu, footer, header { visibility: hidden; }

/* Workspace căn lề ứng dụng chuẩn Dashboard */
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1300px !important;
}

/* ── SIDEBAR LUÔN HIỂN THỊ CỐ ĐỊNH (KHÔNG BAO GIỜ BỊ ẨN) ── */
button[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: none !important;
    visibility: hidden !important;
}
section[data-testid="stSidebar"],
section[data-testid="stSidebar"][aria-expanded="false"] {
    margin-left: 0 !important;
    transform: none !important;
    display: block !important;
    visibility: visible !important;
    min-width: 280px !important;
    max-width: 280px !important;
    width: 280px !important;
    background-color: #f8fafc !important;
    border-right: 1px solid #e2e8f0 !important;
    overflow-x: hidden !important;
}
div[data-testid="stSidebarUserContent"] {
    padding: 1.2rem 1rem !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    overflow-x: hidden !important;
}
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid #e2e8f0;
    margin-bottom: 1.2rem;
}
.sidebar-logo {
    width: 38px;
    height: 38px;
    background: #2563eb;
    color: white;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.15rem;
    box-shadow: 0 2px 4px rgba(37,99,235,0.2);
}
.sidebar-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.1;
}
.sidebar-desc {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 0.15rem;
}
.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 1.2rem 0 0.45rem 0.2rem;
}

/* Sidebar Radio Menu as clean Navigation Items */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.25rem !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"],
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 8px !important;
    padding: 0.55rem 0.75rem !important;
    margin: 0 0 0.25rem 0 !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    box-sizing: border-box !important;
    border-left: 3px solid transparent !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"] p,
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #475569 !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    margin: 0 !important;
}
/* Hover */
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover,
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #f1f5f9 !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover p,
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {
    color: #0f172a !important;
}
/* Trạng thái được chọn */
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked),
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #eff6ff !important;
    border-left-color: #2563eb !important;
}
section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p,
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #2563eb !important;
    font-weight: 600 !important;
}

/* Sidebar secondary button co giãn vừa khít 100% */
section[data-testid="stSidebar"] div[data-testid="stButton"] {
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.6rem 0.8rem !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03) !important;
    transition: all 0.15s ease !important;
    display: block !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
    background: #f1f5f9 !important;
    border-color: #94a3b8 !important;
    color: #0f172a !important;
}

/* ── TOPBAR WORKSPACE ── */
.app-topbar {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.85rem 1.4rem;
    margin-bottom: 1.2rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.breadcrumb {
    font-size: 0.75rem;
    color: #64748b;
    font-weight: 500;
}
.page-heading {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
}
.status-pill-badge {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.3rem 0.75rem;
    border-radius: 999px;
}

/* ── APPLICATION CARDS & CONTAINERS ── */
div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02) !important;
    margin-bottom: 0.8rem !important;
}
div[data-testid="stForm"] div[data-testid="stVerticalBlock"] {
    gap: 0.85rem !important;
}
.card-header-title {
    font-size: 1rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── PHIẾU ĐIỂM HỌC TẬP (Report card) ── */
.score-card-pass {
    background: #f0fdf4;
    border: 1.5px solid #86efac;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.8rem;
}
.score-card-fail {
    background: #fff1f2;
    border: 1.5px solid #fecdd3;
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.8rem;
}
.score-number {
    font-size: 2.8rem;
    font-weight: 800;
    line-height: 1;
    margin: 0.2rem 0;
}
.c-pass { color: #15803d; }
.c-fail { color: #b91c1c; }

.badge-tag {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
}
.b-pass { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.b-fail { background: #ffe4e6; color: #9f1239; border: 1px solid #fda4af; }

/* ── APP METRIC BOXES ── */
.metric-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.6rem 0.8rem;
    text-align: center;
}
.m-title { font-size: 0.68rem; color: #64748b; font-weight: 600; text-transform: uppercase; }
.m-value { font-size: 1.1rem; font-weight: 700; color: #0f172a; margin-top: 0.1rem; }

/* ── ADVICE CALLOUT ── */
.callout-advice {
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    border-radius: 0 8px 8px 0;
    padding: 0.75rem 1rem;
    margin-top: 0.8rem;
    font-size: 0.8rem;
    color: #1e3a8a;
    line-height: 1.45;
}

/* ── ACTION BUTTONS ── */
div[data-testid="stButton"] > button, div[data-testid="stFormSubmitButton"] > button {
    background: #2563eb !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.6rem 1.2rem !important;
    width: 100% !important;
    box-shadow: 0 1px 3px rgba(37,99,235,0.25) !important;
    transition: all 0.15s ease !important;
}
div[data-testid="stButton"] > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    background: #1d4ed8 !important;
}

/* Inputs styling */
.stSlider label, .stSelectbox label, .stNumberInput label, .stRadio label {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #334155 !important;
}
div[role="radiogroup"] label {
    font-size: 0.82rem !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TẢI MÔ HÌNH HỌC MÁY
# ─────────────────────────────────────────────
@st.cache_resource
def load_all_assets():
    pipe_with = joblib.load("models_saved/best_pipeline_with_g1g2.joblib") if os.path.exists("models_saved/best_pipeline_with_g1g2.joblib") else None
    pipe_no   = joblib.load("models_saved/best_pipeline_no_g1g2.joblib")   if os.path.exists("models_saved/best_pipeline_no_g1g2.joblib")   else None
    all_with  = joblib.load("models_saved/all_models_with_g1g2.joblib")  if os.path.exists("models_saved/all_models_with_g1g2.joblib")  else {}
    all_no    = joblib.load("models_saved/all_models_no_g1g2.joblib")    if os.path.exists("models_saved/all_models_no_g1g2.joblib")    else {}
    return pipe_with, pipe_no, all_with, all_no

pipe_with, pipe_no, all_with, all_no = load_all_assets()

VI_MAP = {
    'G2': 'Điểm kiểm tra đợt 2 (G2)',
    'G1': 'Điểm kiểm tra đợt 1 (G1)',
    'absences': 'Số buổi vắng học',
    'delta_G': 'Mức tiến bộ (G2 - G1)',
    'failures': 'Số môn từng thi lại',
    'studytime': 'Thời gian tự học ở nhà',
    'higher_yes': 'Có nguyện vọng vào Đại học',
    'higher_no': 'Không có nguyện vọng Đại học',
    'age': 'Độ tuổi học sinh',
    'health': 'Tình trạng sức khỏe',
    'goout': 'Mức độ đi chơi cùng bạn bè',
    'Walc': 'Uống rượu bia cuối tuần',
    'Dalc': 'Uống rượu bia ngày thường',
    'Medu': 'Trình độ học vấn của mẹ',
    'Fedu': 'Trình độ học vấn của cha',
    'freetime': 'Thời gian rảnh rỗi',
    'famrel': 'Quan hệ trong gia đình',
    'paid_yes': 'Có đi học phụ đạo môn Toán',
    'paid_no': 'Không học phụ đạo',
    'schoolsup_yes': 'Nhà trường hỗ trợ học tập',
    'famsup_yes': 'Gia đình hỗ trợ học tập'
}

# ─────────────────────────────────────────────
# SIDEBAR APPLICATION NAVIGATION (MENU ỨNG DỤNG)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-logo">EP</div>
      <div>
        <div class="sidebar-title">EduPredict</div>
        <div class="sidebar-desc">Quản lý & Dự báo Điểm thi</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">CHỨC NĂNG HỆ THỐNG</div>', unsafe_allow_html=True)
    menu = st.radio(
        "Chức năng hệ thống",
        [
            "Dự báo điểm cá nhân",
            "Bảng điểm lớp học",
            "Phân tích độ ảnh hưởng",
            "Đối sánh thuật toán"
        ],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-section-label">KỊCH BẢN DỮ LIỆU</div>', unsafe_allow_html=True)
    scenario_mode = st.radio(
        "Kịch bản dữ liệu",
        [
            "Kịch bản 1: Có điểm giữa kỳ",
            "Kịch bản 2: Dự đoán sớm"
        ],
        index=0,
        label_visibility="collapsed"
    )
    is_s1 = "Kịch bản 1" in scenario_mode

    if (
        st.session_state.get("has_predicted", False)
        and st.session_state.get("predicted_scenario") != is_s1
    ):
        st.session_state["has_predicted"] = False
        st.session_state.pop("predicted_data", None)

    st.markdown('<div class="sidebar-section-label">TIỆN ÍCH</div>', unsafe_allow_html=True)
    if st.button("Nạp hồ sơ học sinh mẫu", use_container_width=True):
        st.session_state['sample_g1'] = round(random.uniform(4.5, 9.0), 1)
        st.session_state['sample_g2'] = round(random.uniform(5.0, 9.5), 1)
        st.session_state['sample_abs'] = random.randint(0, 12)
        st.session_state['sample_fail'] = random.choice([0, 0, 0, 1])
        st.session_state['sample_study'] = random.randint(1, 4)
        st.session_state['has_predicted'] = False
        st.rerun()

    st.markdown("""
    <div style="font-size:0.72rem; color:#94a3b8; margin-top:2.5rem; line-height:1.5; border-top:1px solid #e2e8f0; padding-top:1rem;">
      <strong>Chuẩn thang điểm: 10</strong><br>
      Mô hình tối ưu: Random Forest
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# WORKSPACE TOPBAR (Thanh thông tin phần mềm)
# ─────────────────────────────────────────────
page_titles = {
    "Dự báo điểm cá nhân": ("Quản lý hồ sơ > Dự báo cá nhân", "Dự báo điểm thi môn Toán"),
    "Bảng điểm lớp học": ("Quản lý lớp học > Bảng điểm", "Dự báo danh sách lớp học"),
    "Phân tích độ ảnh hưởng": ("Phân tích dữ liệu > Độ quan trọng", "Các yếu tố ảnh hưởng kết quả học tập"),
    "Đối sánh thuật toán": ("Thực nghiệm học thuật > Đánh giá mô hình", "Đối sánh các thuật toán hồi quy")
}

crumb, heading = page_titles[menu]
st.markdown(f"""
<div class="app-topbar">
  <div>
    <div class="breadcrumb">{crumb}</div>
    <h2 class="page-heading">{heading}</h2>
  </div>
  <div>
    <span class="status-pill-badge">
      {'Kịch bản 1: Giữa kỳ' if is_s1 else 'Kịch bản 2: Dự đoán sớm'}
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# VIEW 1: HỒ SƠ HỌC SINH & DỰ ĐOÁN
# ==============================================================================
if menu == "Dự báo điểm cá nhân":
    col_form, col_view = st.columns([6, 6], gap="large")

    with col_form:
        with st.form("student_input_form", border=True):
            st.markdown('<div class="card-header-title">Thông tin học sinh</div>', unsafe_allow_html=True)

            if is_s1:
                cg1, cg2 = st.columns(2)
                with cg1:
                    init_g1 = st.session_state.get('sample_g1', 6.0)
                    g1_vn = st.number_input("Điểm G1", min_value=0.0, max_value=10.0, value=float(init_g1), step=0.5, format="%.1f")
                with cg2:
                    init_g2 = st.session_state.get('sample_g2', 6.5)
                    g2_vn = st.number_input("Điểm G2", min_value=0.0, max_value=10.0, value=float(init_g2), step=0.5, format="%.1f")
            else:
                g1_vn = 0.0
                g2_vn = 0.0

            ca, cb = st.columns(2)
            with ca:
                init_abs = st.session_state.get('sample_abs', 4)
                absences = st.number_input("Số buổi vắng", 0, 50, init_abs, step=1)
                init_study = st.session_state.get('sample_study', 2)
                studytime = st.selectbox(
                    "Giờ tự học / tuần",
                    [1, 2, 3, 4],
                    index=init_study-1,
                    format_func=lambda x: ["Dưới 2 giờ", "2 – 5 giờ", "5 – 10 giờ", "Trên 10 giờ"][x-1]
                )
            with cb:
                init_fail = st.session_state.get('sample_fail', 0)
                failures = st.selectbox("Số môn từng trượt", [0, 1, 2, 3], index=min(init_fail, 3))
                higher = st.selectbox("Nguyện vọng Đại học", ["yes", "no"], format_func=lambda x: "Có" if x=="yes" else "Không")

            with st.expander("Thông tin gia đình & Sinh hoạt (Mở rộng)"):
                c_m1, c_m2 = st.columns(2)
                with c_m1:
                    medu = st.slider("Học vấn của mẹ", 0, 4, 2, help="0: Không học, 4: Đại học")
                    fedu = st.slider("Học vấn của cha", 0, 4, 2, help="0: Không học, 4: Đại học")
                    paid = st.selectbox("Học thêm môn Toán ngoài giờ", ["no", "yes"], format_func=lambda x: "Có" if x=="yes" else "Không")
                with c_m2:
                    goout = st.slider("Tần suất đi chơi", 1, 5, 3)
                    walc = st.slider("Dùng rượu bia cuối tuần", 1, 5, 1)
                    health = st.slider("Sức khỏe hiện tại", 1, 5, 3)

            calc_btn = st.form_submit_button("Dự báo điểm thi G3", use_container_width=True)

    # Ánh xạ ngầm từ Thang 10 sang Thang 20 cho mô hình AI
    base_data = {
        'school': 'GP', 'sex': 'F', 'age': 16, 'address': 'U', 'famsize': 'GT3', 'Pstatus': 'T',
        'Medu': medu, 'Fedu': fedu, 'Mjob': 'other', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother',
        'traveltime': 1, 'studytime': studytime, 'failures': failures,
        'schoolsup': 'no', 'famsup': 'yes', 'paid': paid, 'activities': 'yes',
        'nursery': 'yes', 'higher': higher, 'internet': 'yes', 'romantic': 'no',
        'famrel': 4, 'freetime': 3, 'goout': goout, 'Dalc': 1, 'Walc': walc, 'health': health,
        'absences': absences
    }
    if is_s1:
        base_data['G1'] = g1_vn * 2.0
        base_data['G2'] = g2_vn * 2.0
        active_pipeline = pipe_with
    else:
        active_pipeline = pipe_no

    st.session_state['current_student'] = base_data
    st.session_state['is_s1'] = is_s1

    with col_view:
        with st.container(border=True):
            st.markdown('<div class="card-header-title">Kết quả dự báo</div>', unsafe_allow_html=True)

            if calc_btn:
                st.session_state['has_predicted'] = True
                st.session_state['predicted_data'] = base_data
                st.session_state['predicted_scenario'] = is_s1

            if st.session_state.get('has_predicted', False) and active_pipeline is not None:
                eval_data = st.session_state.get('predicted_data', base_data)
                pred_raw = float(np.clip(active_pipeline.predict(pd.DataFrame([eval_data]))[0], 0, 20))
                pred_vn = round(pred_raw / 2.0, 1)  # Quy đổi về Thang 10
                pct = int(pred_vn / 10.0 * 100)
                is_pass = pred_vn >= 5.0

                if pred_vn >= 9.0:
                    rank_str, card_cls, tag_cls, advice = "Xuất sắc", "score-card-pass", "b-pass", "Học sinh có năng lực rất xuất sắc. Cần duy trì phong độ và thử thách với các bài toán mở rộng."
                elif pred_vn >= 8.0:
                    rank_str, card_cls, tag_cls, advice = "Giỏi", "score-card-pass", "b-pass", "Nền tảng kiến thức vững vàng. Khả năng đạt kết quả cao trong kỳ thi chính thức là rất lớn."
                elif pred_vn >= 6.5:
                    rank_str, card_cls, tag_cls, advice = "Khá", "score-card-pass", "b-pass", "Kết quả ở mức khá. Nếu tăng thêm thời gian tự học hàng tuần, học sinh hoàn toàn có thể vươn lên mức Giỏi."
                elif pred_vn >= 5.0:
                    rank_str, card_cls, tag_cls, advice = "Trung bình", "score-card-pass", "b-pass", "Điểm số vừa đủ đạt chuẩn qua môn (≥ 5.0). Cần theo sát học sinh để tránh bị đuối sức trong giai đoạn ôn thi nước rút."
                else:
                    rank_str, card_cls, tag_cls, advice = "Nguy cơ thi lại", "score-card-fail", "b-fail", "Học sinh đang có nguy cơ không đạt chuẩn đầu ra (< 5.0 điểm). Cần lập ngay kế hoạch phụ đạo và giảm số buổi nghỉ học."

                color_class = "c-pass" if is_pass else "c-fail"

                st.markdown(f"""
                <div class="{card_cls}">
                  <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                    <div>
                      <div style="font-size:0.75rem; font-weight:700; color:#64748b; text-transform:uppercase;">Điểm cuối kỳ (G3) dự kiến</div>
                      <div class="score-number {color_class}">{pred_vn} <span style="font-size:1.2rem; color:#64748b; font-weight:500;">/ 10</span></div>
                      <div style="font-size:0.78rem; color:#64748b;">
                        Điểm đạt chuẩn: ≥ 5.0
                      </div>
                    </div>
                    <div style="text-align:right;">
                      <span class="badge-tag {tag_cls}">{rank_str}</span>
                      <div style="font-size:0.75rem; font-weight:700; margin-top:0.4rem; color:{'#15803d' if is_pass else '#b91c1c'};">
                        {'Đạt chuẩn đầu ra' if is_pass else 'Cần hỗ trợ phụ đạo'}
                      </div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f"""<div class="metric-box"><div class="m-title">Tỉ lệ đạt</div><div class="m-value">{pct}%</div></div>""", unsafe_allow_html=True)
                with m2:
                    st.markdown("""<div class="metric-box"><div class="m-title">Sai số MAE</div><div class="m-value">±0.6</div></div>""", unsafe_allow_html=True)
                with m3:
                    st.markdown("""<div class="metric-box"><div class="m-title">Độ tin cậy R²</div><div class="m-value">80%</div></div>""", unsafe_allow_html=True)

                if is_s1:
                    delta_vn = round((eval_data.get('G2', 13) - eval_data.get('G1', 12)) / 2.0, 1)
                    if delta_vn > 0:
                        st.markdown(f"""<div class="callout-advice" style="border-left-color:#10b981; background:#f0fdf4;"><strong>Xu hướng:</strong> Học sinh có chiều hướng <strong>tiến bộ (+{delta_vn} điểm)</strong> ở đợt 2 so với đợt 1. Thầy cô nên ghi nhận và động viên em tiếp tục phát huy.</div>""", unsafe_allow_html=True)
                    elif delta_vn < 0:
                        st.markdown(f"""<div class="callout-advice" style="border-left-color:#ef4444; background:#fef2f2; color:#991b1b;"><strong>Lưu ý:</strong> Điểm đợt 2 bị <strong>sa sút ({delta_vn} điểm)</strong> so với đợt 1. Cần kiểm tra nguyên nhân để hỗ trợ kịp thời trước kỳ thi cuối kỳ.</div>""", unsafe_allow_html=True)

                st.markdown(f"""<div class="callout-advice"><strong>Khuyến nghị sư phạm:</strong> {advice}</div>""", unsafe_allow_html=True)

                # Mô phỏng can thiệp What-If
                st.markdown("<p style='font-size:0.82rem; font-weight:700; color:#1e293b; margin:1rem 0 0.2rem;'>Mô phỏng cải thiện kết quả học tập</p>", unsafe_allow_html=True)
                eval_abs = int(eval_data.get('absences', 4))
                eval_study = int(eval_data.get('studytime', 2))
                sim_c1, sim_c2 = st.columns(2)
                with sim_c1:
                    if eval_abs > 0:
                        new_absences = st.slider("Giảm số buổi vắng học xuống còn:", 0, eval_abs, 0)
                    else:
                        st.info("Học sinh đi học đầy đủ (0 buổi vắng).")
                        new_absences = 0
                with sim_c2:
                    new_studytime = st.selectbox(
                        "Tăng thời gian tự học lên:",
                        [1, 2, 3, 4],
                        index=min(3, eval_study if eval_study < 4 else 3),
                        format_func=lambda x: ["Dưới 2 giờ / tuần", "2 – 5 giờ / tuần", "5 – 10 giờ / tuần", "Trên 10 giờ / tuần"][x-1]
                    )

                sim_data = eval_data.copy()
                sim_data['absences'] = new_absences
                sim_data['studytime'] = new_studytime
                sim_pred_raw = float(np.clip(active_pipeline.predict(pd.DataFrame([sim_data]))[0], 0, 20))
                sim_pred_vn = round(sim_pred_raw / 2.0, 1)
                diff_vn = round(sim_pred_vn - pred_vn, 1)

                if diff_vn > 0:
                    st.success(f"Dự báo sau cải thiện: Điểm G3 có thể đạt **{sim_pred_vn} / 10** (**+{diff_vn} điểm**). Việc giảm nghỉ học và tăng tự học có tác động tích cực!")
                elif diff_vn == 0:
                    st.info(f"Điểm dự báo ước tính ở mức **{sim_pred_vn} / 10** điểm.")
            else:
                st.markdown("""
                <div style="background:#f8fafc; border:1px dashed #cbd5e1; border-radius:8px; padding:3rem 1.5rem; text-align:center; margin-top:0.5rem;">
                  <div style="font-size:1.8rem; margin-bottom:0.5rem;">📊</div>
                  <div style="font-size:0.95rem; font-weight:700; color:#1e293b;">Chưa có kết quả dự báo</div>
                  <div style="font-size:0.8rem; color:#64748b; margin-top:0.3rem;">
                    Nhập thông tin ở cột bên trái và bấm <strong>"Dự báo điểm thi G3"</strong> để xem kết quả.
                  </div>
                </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# VIEW 2: BẢNG ĐIỂM LỚP HỌC (CSV)
# ==============================================================================
elif menu == "Bảng điểm lớp học":
    with st.container(border=True):
        st.markdown('<div class="card-header-title">Dự báo theo danh sách lớp học</div>', unsafe_allow_html=True)

        cu1, cu2 = st.columns([9, 3])
        with cu1:
            up_file = st.file_uploader("Tải file CSV từ máy tính", type=["csv"], label_visibility="collapsed")
        with cu2:
            use_sample = st.button("Nạp 395 học sinh mẫu", use_container_width=True)

        df_batch = None
        if up_file:
            raw_b = up_file.getvalue()
            sep = ';' if b';' in raw_b[:200] else ','
            df_batch = pd.read_csv(up_file, sep=sep)
        elif use_sample or 'batch_loaded' in st.session_state:
            if os.path.exists("data/student-mat.csv"):
                df_batch = pd.read_csv("data/student-mat.csv", sep=";")
                st.session_state['batch_loaded'] = True

        if df_batch is not None:
            has_g1g2 = ("G1" in df_batch.columns and "G2" in df_batch.columns)
            batch_model = pipe_with if has_g1g2 else pipe_no

            raw_preds = batch_model.predict(df_batch)
            df_batch["Điểm G3 Dự Đoán (Thang 10)"] = np.round(np.clip(raw_preds / 2.0, 0, 10), 1)

            def xep_loai(score):
                if score >= 9.0: return "Xuất sắc"
                elif score >= 8.0: return "Giỏi"
                elif score >= 6.5: return "Khá"
                elif score >= 5.0: return "Trung bình"
                else: return "Nguy cơ thi lại"

            df_batch["Xếp Loại"] = df_batch["Điểm G3 Dự Đoán (Thang 10)"].apply(xep_loai)
            df_batch["Trạng Thái"] = df_batch["Điểm G3 Dự Đoán (Thang 10)"].apply(lambda s: "Đạt chuẩn" if s >= 5.0 else "Cần phụ đạo")

            total_students = len(df_batch)
            avg_score_vn = round(float(df_batch["Điểm G3 Dự Đoán (Thang 10)"].mean()), 1)
            pass_count = int((df_batch["Điểm G3 Dự Đoán (Thang 10)"] >= 5.0).sum())
            fail_count = total_students - pass_count
            pass_rate = round(pass_count / total_students * 100, 1)

            # 4 Thẻ KPI Dashboard
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(f"""<div class="metric-box" style="padding:1rem;"><div class="m-title">Sĩ số lớp học</div><div class="m-value" style="font-size:1.6rem;">{total_students}</div><div style="font-size:0.7rem; color:#64748b;">Học sinh</div></div>""", unsafe_allow_html=True)
            with k2:
                st.markdown(f"""<div class="metric-box" style="padding:1rem;"><div class="m-title">Điểm trung bình (G3)</div><div class="m-value" style="font-size:1.6rem;">{avg_score_vn} <span style="font-size:0.85rem; color:#64748b;">/ 10</span></div><div style="font-size:0.7rem; color:#64748b;">Thang điểm 10</div></div>""", unsafe_allow_html=True)
            with k3:
                st.markdown(f"""<div class="metric-box" style="padding:1rem;"><div class="m-title">Tỉ lệ Đạt chuẩn (≥ 5.0)</div><div class="m-value" style="font-size:1.6rem; color:#15803d;">{pass_rate}%</div><div style="font-size:0.7rem; color:#15803d;">{pass_count} học sinh đạt</div></div>""", unsafe_allow_html=True)
            with k4:
                st.markdown(f"""<div class="metric-box" style="padding:1rem;"><div class="m-title">Cần phụ đạo (< 5.0)</div><div class="m-value" style="font-size:1.6rem; color:#b91c1c;">{fail_count}</div><div style="font-size:0.7rem; color:#b91c1c;">{100-pass_rate:.1f}% cần bồi dưỡng</div></div>""", unsafe_allow_html=True)

            st.markdown("<div style='margin-top:1.2rem;'></div>", unsafe_allow_html=True)
            b_c1, b_c2 = st.columns([6, 6], gap="large")

            with b_c1:
                st.markdown('<div class="card-header-title">Phân bố xếp loại học lực</div>', unsafe_allow_html=True)
                dist = df_batch["Xếp Loại"].value_counts().reindex(["Xuất sắc", "Giỏi", "Khá", "Trung bình", "Nguy cơ thi lại"]).fillna(0)
                dist_df = pd.DataFrame({"Xếp loại": dist.index, "Số lượng": dist.values})
                st.bar_chart(dist_df, x="Xếp loại", y="Số lượng", color="#2563eb", use_container_width=True)

            with b_c2:
                st.markdown(f'<div class="card-header-title" style="color:#b91c1c;">Danh sách {fail_count} học sinh cần phụ đạo (< 5.0 điểm)</div>', unsafe_allow_html=True)
                show_cols = [c for c in ["school", "sex", "age", "studytime", "absences", "failures", "G1", "G2", "Điểm G3 Dự Đoán (Thang 10)", "Xếp Loại"] if c in df_batch.columns]
                st.dataframe(df_batch[df_batch["Điểm G3 Dự Đoán (Thang 10)"] < 5.0][show_cols].head(15), use_container_width=True, hide_index=True)

            st.markdown('<div class="card-header-title" style="margin-top:1rem;">Bảng điểm tổng hợp</div>', unsafe_allow_html=True)
            st.dataframe(df_batch[show_cols].head(30), use_container_width=True, hide_index=True)

            csv_bytes = df_batch.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Tải bảng điểm kết quả (.CSV)",
                csv_bytes,
                "ket_qua_du_bao_lop_hoc_thang10.csv",
                "text/csv",
                use_container_width=True
            )

# ==============================================================================
# VIEW 3: PHÂN TÍCH CÁC YẾU TỐ
# ==============================================================================
elif menu == "Phân tích độ ảnh hưởng":
    with st.container(border=True):
        st.markdown('<div class="card-header-title">Độ quan trọng của các yếu tố (Feature Importance)</div>', unsafe_allow_html=True)

        rf_pipe = pipe_with if is_s1 else pipe_no
        if rf_pipe:
            try:
                rf_model = rf_pipe.named_steps['model']
                prep_step = rf_pipe.named_steps['prep']

                if is_s1:
                    col_trans = prep_step.named_steps['column_transform']
                    raw_names = col_trans.get_feature_names_out()
                else:
                    raw_names = prep_step.get_feature_names_out()

                clean_names = [f.replace('num__', '').replace('cat__', '') for f in raw_names]
                importances = rf_model.feature_importances_ * 100

                fi_df = pd.DataFrame({
                    'Mã dữ liệu': clean_names,
                    'Mức độ ảnh hưởng (%)': np.round(importances, 2)
                })
                fi_df['Tên yếu tố'] = fi_df['Mã dữ liệu'].map(lambda x: VI_MAP.get(x, x))
                fi_top = fi_df.sort_values('Mức độ ảnh hưởng (%)', ascending=False).head(10).reset_index(drop=True)

                x_c1, x_c2 = st.columns([7, 5], gap="large")
                with x_c1:
                    st.markdown('<div class="card-header-title">Top 10 yếu tố tác động lớn nhất (%)</div>', unsafe_allow_html=True)
                    st.bar_chart(fi_top, x="Tên yếu tố", y="Mức độ ảnh hưởng (%)", color="#2563eb", horizontal=True, use_container_width=True)

                with x_c2:
                    st.markdown('<div class="card-header-title">Bảng thông số chi tiết</div>', unsafe_allow_html=True)
                    st.dataframe(fi_top[['Tên yếu tố', 'Mã dữ liệu', 'Mức độ ảnh hưởng (%)']], use_container_width=True, hide_index=True)

                    if is_s1:
                        st.markdown("""
                        <div class="callout-advice">
                          <strong>Ghi chú:</strong> Điểm thi đợt 2 (G2) chiếm gần <strong>80%</strong> tỷ trọng quyết định, kế tiếp là số buổi vắng học và mức tiến bộ (G2 - G1). Kết quả giữa kỳ phản ánh trực tiếp năng lực thực tế của học sinh.
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="callout-advice">
                          <strong>Ghi chú:</strong> Khi chưa có điểm thi giữa kỳ, 2 yếu tố cảnh báo sớm mạnh nhất là <strong>Số buổi vắng học</strong> (~21%) và <strong>Lịch sử từng thi lại môn học</strong> (~16%).
                        </div>
                        """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Lỗi: {e}")

# ==============================================================================
# VIEW 4: ĐỐI SÁNH CÁC THUẬT TOÁN
# ==============================================================================
elif menu == "Đối sánh thuật toán":
    with st.container(border=True):
        st.markdown('<div class="card-header-title">So sánh các thuật toán hồi quy</div>', unsafe_allow_html=True)

        student_data = st.session_state.get('current_student', {
            'school': 'GP', 'sex': 'F', 'age': 16, 'address': 'U', 'famsize': 'GT3', 'Pstatus': 'T',
            'Medu': 2, 'Fedu': 2, 'Mjob': 'other', 'Fjob': 'other', 'reason': 'course', 'guardian': 'mother',
            'traveltime': 1, 'studytime': 2, 'failures': 0,
            'schoolsup': 'no', 'famsup': 'yes', 'paid': 'no', 'activities': 'yes',
            'nursery': 'yes', 'higher': 'yes', 'internet': 'yes', 'romantic': 'no',
            'famrel': 4, 'freetime': 3, 'goout': 3, 'Dalc': 1, 'Walc': 1, 'health': 3,
            'absences': 4, 'G1': 12, 'G2': 13
        })
        is_s1_curr = st.session_state.get('is_s1', is_s1)
        models_pool = all_with if is_s1_curr else all_no

        if models_pool:
            preds_dict_vn = {}
            for m_name, m_pipe in models_pool.items():
                val_raw = float(np.clip(m_pipe.predict(pd.DataFrame([student_data]))[0], 0, 20))
                preds_dict_vn[m_name] = round(val_raw / 2.0, 1)

            benchmark_info = {
                "Linear Regression": {"MAE_CV": "0.70", "R2_CV": "0.80", "UuDiem": "Mô hình tuyến tính cơ sở"},
                "Decision Tree Regressor": {"MAE_CV": "0.55", "R2_CV": "0.80", "UuDiem": "Dạng cây, dễ bị quá khớp"},
                "Random Forest Regressor": {"MAE_CV": "0.48", "R2_CV": "0.89", "UuDiem": "Tối ưu nhất (Ensemble 200 cây) ⭐"},
                "Gradient Boosting Regressor": {"MAE_CV": "0.52", "R2_CV": "0.88", "UuDiem": "Mô hình tăng cường (Boosting)"}
            }

            m_c1, m_c2 = st.columns([6, 6], gap="large")
            with m_c1:
                st.markdown('<div class="card-header-title">Bảng so sánh 4 mô hình</div>', unsafe_allow_html=True)
                compare_rows = []
                for m_name, pred_val in preds_dict_vn.items():
                    info = benchmark_info.get(m_name, {})
                    compare_rows.append({
                        "Thuật toán": m_name,
                        "Điểm dự đoán (Thang 10)": pred_val,
                        "Sai số MAE": f"±{info.get('MAE_CV', '—')}",
                        "Độ tin cậy R²": info.get("R2_CV", "—"),
                        "Đánh giá": info.get("UuDiem", "—")
                    })
                st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)

                st.markdown("""
                <div class="callout-advice" style="margin-top:1rem;">
                  <strong>Đánh giá:</strong> Random Forest đạt sai số MAE thấp nhất (<strong>0.48 điểm</strong> trên thang 10) nhờ tổng hợp 200 cây quyết định, bao quát tốt phi tuyến và hạn chế quá khớp.
                </div>
                """, unsafe_allow_html=True)

            with m_c2:
                st.markdown('<div class="card-header-title">Biểu đồ so sánh điểm dự đoán</div>', unsafe_allow_html=True)
                chart_df = pd.DataFrame({
                    "Thuật toán": list(preds_dict_vn.keys()),
                    "Điểm G3 (Thang 10)": list(preds_dict_vn.values())
                })
                st.bar_chart(chart_df, x="Thuật toán", y="Điểm G3 (Thang 10)", color="#2563eb", use_container_width=True)
