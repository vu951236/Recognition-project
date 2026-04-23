import streamlit as st
import cv2
import numpy as np
from face_utils import FaceSystem
from PIL import Image
import os

# ==================================================
# CONFIG
# ==================================================
st.set_page_config(page_title="AI Face Tracker Pro", layout="wide")
st.title("🚀 Hệ thống Truy vết (InsightFace + SAM + Qdrant)")

# ==================================================
# INIT
# ==================================================
if "face_sys" not in st.session_state:
    with st.spinner("Đang khởi tạo hệ thống AI..."):
        st.session_state.face_sys = FaceSystem()

if "result_cache" not in st.session_state:
    st.session_state.result_cache = {}

if "search_results" not in st.session_state:
    st.session_state.search_results = []

if not os.path.exists("data_storage"):
    os.makedirs("data_storage")

# ==================================================
# TABS
# ==================================================
tab1, tab2, tab3 = st.tabs([
    "👤 Đăng ký đối tượng",
    "👨‍👩‍👧‍👦 Quét ảnh hiện trường",
    "🔍 Truy vết & Segment"
])

# ==================================================
# TAB 1 : REGISTER
# ==================================================
with tab1:
    st.header("Đăng ký danh tính")

    name = st.text_input("Tên đối tượng")
    age = st.number_input("Tuổi", 1, 100, 25)

    cam_img = st.camera_input("Chụp ảnh khuôn mặt")

    upload_img = st.file_uploader(
        "Hoặc tải ảnh lên",
        type=["jpg", "jpeg", "png"],
        key="register_upload"
    )

    if st.button("Xác nhận đăng ký"):

        img_cv = None

        if cam_img:
            img = Image.open(cam_img)
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        elif upload_img:
            img = Image.open(upload_img)
            img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        if img_cv is None:
            st.warning("Vui lòng chọn ảnh.")
        else:
            ok = st.session_state.face_sys.register_face(
                img_cv, name, age
            )

            if ok:
                st.success(f"Đăng ký thành công {name}")
            else:
                st.error("Không tìm thấy khuôn mặt.")

# ==================================================
# TAB 2 : CROWD
# ==================================================
with tab2:
    st.header("Xử lý ảnh hiện trường")

    file = st.file_uploader(
        "Tải ảnh đám đông",
        type=["jpg", "jpeg", "png"],
        key="crowd_upload"
    )

    if file:
        save_path = f"data_storage/{file.name}"

        with open(save_path, "wb") as f:
            f.write(file.getbuffer())

        st.image(file, width=700)

        if st.button("Phân tích & Lưu trữ"):
            with st.spinner("Đang xử lý ảnh..."):
                num = st.session_state.face_sys.process_crowd(save_path)

            st.success(f"Đã ghi nhận {num} khuôn mặt")

# ==================================================
# TAB 3 : SEARCH
# ==================================================
with tab3:
    st.header("Truy quét đối tượng")

    res = st.session_state.face_sys.client.scroll(
        collection_name="registered_faces",
        limit=50,
        with_vectors=True
    )[0]

    if res:

        mapping = {
            f"{p.payload['name']} (Tuổi: {p.payload['age']})": p
            for p in res
        }

        target_key = st.selectbox(
            "Chọn mục tiêu",
            list(mapping.keys())
        )

        threshold = st.slider(
            "Độ nhạy",
            0.30,
            0.95,
            0.45
        )

        # ==========================================
        # CHẠY SAM
        # ==========================================
        if st.button("Bắt đầu truy tìm"):

            st.session_state.result_cache = {}
            st.session_state.search_results = []

            target_data = mapping[target_key]

            person_name = target_data.payload["name"]
            person_age = target_data.payload["age"]

            with st.spinner("Đang truy tìm và xử lý ảnh..."):

                matches = st.session_state.face_sys.client.query_points(
                    collection_name="detected_faces",
                    query=list(target_data.vector),
                    limit=15,
                    score_threshold=threshold
                ).points

                for i, m in enumerate(matches):

                    raw_img = cv2.imread(
                        m.payload["original_path"]
                    )

                    bbox = m.payload["bbox"]

                    if st.session_state.face_sys.predictor:

                        rgb_img = cv2.cvtColor(
                            raw_img,
                            cv2.COLOR_BGR2RGB
                        )

                        st.session_state.face_sys.predictor.set_image(
                            rgb_img
                        )

                        masks, _, _ = (
                            st.session_state.face_sys.predictor.predict(
                                box=np.array(bbox),
                                multimask_output=False
                            )
                        )

                        mask = masks[0]

                        overlay = raw_img.copy()
                        overlay[mask] = [0, 255, 0]

                        raw_img = cv2.addWeighted(
                            overlay,
                            0.4,
                            raw_img,
                            0.6,
                            0
                        )

                    cv2.rectangle(
                        raw_img,
                        (bbox[0], bbox[1]),
                        (bbox[2], bbox[3]),
                        (0, 255, 0),
                        3
                    )

                    label = f"{person_name} | Age: {person_age}"

                    cv2.putText(
                        raw_img,
                        label,
                        (bbox[0], bbox[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2
                    )

                    cache_key = f"{m.id}_{i}"

                    st.session_state.result_cache[
                        cache_key
                    ] = raw_img

                    st.session_state.search_results.append({
                        "key": cache_key,
                        "score": m.score,
                        "name": person_name,
                        "age": person_age,
                        "index": i
                    })

            st.success(
                f"Tìm thấy {len(st.session_state.search_results)} kết quả"
            )

        # ==========================================
        # HIỂN THỊ KẾT QUẢ
        # ==========================================
        if st.session_state.search_results:

            for item in st.session_state.search_results:

                with st.expander(
                    f"Kết quả {item['index']+1} | "
                    f"Khớp {item['score']*100:.1f}%"
                ):

                    raw_img = st.session_state.result_cache[
                        item["key"]
                    ]

                    show_img = cv2.cvtColor(
                        raw_img,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(show_img)

                    st.info(
                        f"Tên: {item['name']} | "
                        f"Tuổi: {item['age']} | "
                        f"Khớp: {item['score']*100:.1f}%"
                    )

                    _, buffer = cv2.imencode(
                        ".jpg",
                        raw_img
                    )

                    st.download_button(
                        "📥 Tải ảnh",
                        data=buffer.tobytes(),
                        file_name=f"{item['name']}_{item['index']+1}.jpg",
                        mime="image/jpeg",
                        key=item["key"]
                    )

    else:
        st.warning("Chưa có dữ liệu đăng ký.")

# ==================================================
# FOOTER
# ==================================================
st.markdown("---")
st.caption(
    "AI Face Tracker Pro | InsightFace + SAM + Qdrant + Streamlit"
)