import json
from datetime import date, time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Dự đoán thời lượng taxi NYC",
    page_icon="🚕",
)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "regression.joblib")


@st.cache_data
def load_zones():
    zones = pd.read_csv(ROOT / "taxi_zone_lookup.csv")
    return (
        zones[zones["LocationID"].between(1, 263)]
        .sort_values(["Borough", "Zone"])
    )


model = load_model()
zones = load_zones()

metadata = json.loads(
    (ROOT / "metadata.json").read_text(encoding="utf-8")
)

zone_labels = {
    int(row.LocationID): f"{row.Borough} · {row.Zone}"
    for row in zones.itertuples(index=False)
}

st.title("🚕 Dự đoán thời lượng taxi NYC")
st.write("Chọn khu vực và thời điểm đón khách theo giờ New York.")

with st.form("prediction_form"):
    zone = st.selectbox(
        "Khu vực đón khách",
        options=list(zone_labels),
        format_func=zone_labels.get,
    )

    pickup_date = st.date_input(
        "Ngày đón",
        value=date(2024, 4, 29),
    )

    pickup_time = st.time_input(
        "Giờ đón",
        value=time(9, 0),
    )

    submitted = st.form_submit_button("Dự đoán")

if submitted:
    # Python: thứ Hai = 0.
    # Dữ liệu huấn luyện Spark: Chủ Nhật = 1, thứ Hai = 2.
    weekday = (pickup_date.weekday() + 1) % 7 + 1

    features = pd.DataFrame(
        [{
            "zone": int(zone),
            "hour": pickup_time.hour,
            "weekday": weekday,
        }]
    )

    prediction = float(model.predict(features)[0])

    st.metric(
        "Thời lượng dự kiến",
        f"{prediction:.1f} phút",
    )

    st.caption(
        f"{zone_labels[zone]} · "
        f"{pickup_date:%d/%m/%Y} lúc {pickup_time:%H:%M}"
    )

st.caption(
    "Mô hình học từ dữ liệu tháng 4/2024. "
    "Đầu vào dự đoán gồm khu vực đón, giờ và ngày trong tuần."
)

st.caption(
    f"Sai số tuyệt đối trung bình trên "
    f"{metadata['test_sample_rows']:,} chuyến test: "
    f"{metadata['test_ridge_mae_minutes']:.2f} phút."
)