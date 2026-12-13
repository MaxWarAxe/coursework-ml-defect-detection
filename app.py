"""Streamlit-демо.  streamlit run app.py"""
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from infer import predict

st.set_page_config(page_title="Дефекты стального проката", layout="wide")
st.title("Детекция дефектов поверхности стали (NEU-DET)")
st.caption("Классы: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches")

conf = st.sidebar.slider("Порог уверенности", 0.05, 0.95, 0.25, 0.05)
up = st.file_uploader("Загрузите снимок (jpg/png/bmp)", type=["jpg", "jpeg", "png", "bmp"])
if up:
    img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Не удалось прочитать изображение")
    else:
        dets, vis, ms = predict(img, conf)
        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Оригинал", use_container_width=True)
        c2.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption=f"Найдено: {len(dets)} ({ms:.0f} мс)",
                 use_container_width=True)
        if dets:
            st.dataframe(pd.DataFrame(dets), use_container_width=True)
        else:
            st.info("Дефектов не найдено при текущем пороге.")
