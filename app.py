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


@st.cache_resource
def load_classifier():
    return joblib.load(ROOT / "classification.joblib")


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

    classification = load_classifier()
    probability = float(
        classification["model"].predict_proba(
            features[classification["features"]]
        )[0, 1]
    )

    st.metric(
        "Xác suất chuyến trên 30 phút",
        f"{probability:.1%}",
    )

    if probability >= classification["threshold"]:
        st.warning("Có khả năng chuyến đi kéo dài trên 30 phút.")
    else:
        st.info("Điểm dự đoán dưới ngưỡng cảnh báo.")

    classification_metrics = json.loads(
        (ROOT / "classification_metrics.json").read_text(encoding="utf-8")
    )
    st.caption(
        f"Ngưỡng cảnh báo {classification['threshold']:.0%}. "
        f"Trên tập test, precision đạt {classification_metrics['precision']:.1%} "
        f"và recall đạt {classification_metrics['recall']:.1%}."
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

@st.cache_data
def load_cluster_data():
    profiles = pd.read_csv(ROOT / "cluster_profiles.csv")
    zone_groups = pd.read_csv(ROOT / "zone_clusters.csv")
    metrics = json.loads(
        (ROOT / "cluster_metrics.json").read_text(encoding="utf-8")
    )
    return profiles, zone_groups, metrics


with st.expander("Nhóm khu vực theo nhịp đón khách"):
    profiles, zone_groups, cluster_metrics = load_cluster_data()
    st.write(
        f"{cluster_metrics['train_zones']} khu vực được chia thành "
        f"{cluster_metrics['chosen_k']} cụm theo tỷ trọng chuyến đón "
        "trong sáu khung giờ."
    )
    st.caption(
        f"Silhouette: {cluster_metrics['silhouette']:.3f}. "
        f"Giữ nguyên cụm: {cluster_metrics['same_cluster_rate']:.1%} "
        f"trên {cluster_metrics['matched_zones']} khu vực so sánh được. "
        "Hai giai đoạn có thành phần ngày trong tuần khác nhau."
    )
    share_columns = [c for c in profiles.columns if c.startswith("share_")]
    chart = profiles.set_index("cluster")[share_columns].T * 100
    chart.index = [
        f"{c[6:8]}:00–{c[9:11]}:00" for c in share_columns
    ]
    chart.columns = [f"Cụm {int(c)}" for c in chart.columns]
    st.bar_chart(chart, stack=False)
    st.caption(
        "Trục đứng là tỷ trọng chuyến đón (%), trung bình giữa các khu vực "
        "trong cụm. Dữ liệu tạo cụm từ 01–20/04/2024, kiểm tra từ 21–25/04/2024."
    )
    for row in profiles.itertuples(index=False):
        shares = {c: getattr(row, c) for c in share_columns}
        peak = max(shares, key=shares.get)
        st.write(
            f"Cụm {int(row.cluster)} · {int(row.zone_count)} khu vực · "
            f"Tỷ trọng cao nhất vào {peak[6:8]}:00–{peak[9:11]}:00 "
            f"({shares[peak]:.1%})."
        )
    selected_cluster = st.selectbox(
        "Xem khu vực trong cụm",
        options=sorted(zone_groups["cluster"].unique()),
        format_func=lambda value: f"Cụm {value}",
    )
    selected_zones = zone_groups.loc[
        zone_groups["cluster"] == selected_cluster,
        ["zone", "Borough", "Zone", "trip_count"],
    ].rename(columns={
        "zone": "Mã khu vực", "Borough": "Quận",
        "Zone": "Khu vực", "trip_count": "Số chuyến train",
    })
    st.dataframe(selected_zones, hide_index=True)
