import streamlit as st
import pandas as pd
import joblib
import os

# 1. Cấu hình trang
st.set_page_config(
    page_title="AI Diabetes Predictor",
    page_icon="🏥",
    layout="wide"
)

# 2. Hàm load model (dùng cache để tăng tốc)
@st.cache_resource
def load_trained_model():
    model_path = 'models/diabetes_model.pkl'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_trained_model()

# 3. Giao diện chính
st.title("🏥 Hệ thống Dự đoán Nguy cơ Tiểu đường")
st.markdown("---")

if model is None:
    st.error("❌ Không tìm thấy model! Vui lòng chạy `python main.py` trước để huấn luyện mô hình.")
else:
    # Chia bố cục làm 2 cột
    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.subheader("📋 Thông tin bệnh nhân")
        
        gender = st.selectbox("Giới tính", ["Female", "Male", "Other"])
        age = st.slider("Tuổi", 0, 100, 30)
        
        # Nhóm các chỉ số bệnh lý
        st.write("**Tiền sử bệnh lý:**")
        c1, c2 = st.columns(2)
        with c1:
            hypertension = st.checkbox("Cao huyết áp")
        with c2:
            heart_disease = st.checkbox("Bệnh tim")
            
        smoking = st.selectbox("Tình trạng hút thuốc", 
                              ["never", "No Info", "current", "former", "ever", "not current"])
        
        st.write("**Chỉ số cơ thể:**")
        bmi = st.number_input("Chỉ số BMI (kg/m²)", value=22.0, step=0.1)
        hba1c = st.number_input("Chỉ số HbA1c (%)", value=5.0, step=0.1)
        glucose = st.number_input("Đường huyết (mg/dL)", value=100)

    with right_col:
        st.subheader("📊 Kết quả dự báo")
        st.info("Nhấp vào nút dưới đây để xem phân tích từ AI.")
        
        if st.button("🚀 Phân tích nguy cơ", use_container_width=True):
            # Chuyển đổi dữ liệu input về dạng DataFrame chuẩn pipeline
            input_df = pd.DataFrame([{
                'gender': gender,
                'age': age,
                'hypertension': 1 if hypertension else 0,
                'heart_disease': 1 if heart_disease else 0,
                'smoking_history': smoking,
                'bmi': bmi,
                'HbA1c_level': hba1c,
                'blood_glucose_level': glucose
            }])
            
            # Dự đoán
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]
            
            # Hiển thị kết quả
            if prediction == 1:
                st.error(f"⚠️ CẢNH BÁO: CÓ NGUY CƠ CAO")
                st.warning(f"Xác suất AI dự đoán: **{probability:.2%}**")
            else:
                st.success(f"✅ AN TOÀN: NGUY CƠ THẤP")
                st.metric(label="Xác suất rủi ro", value=f"{probability:.2%}")
            
            st.caption("Lưu ý: Kết quả này chỉ mang tính chất tham khảo dựa trên mô hình Machine Learning.")