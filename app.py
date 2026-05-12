from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="Earthquake Dashboard",
    page_icon="",
    layout="wide",
)


DATA_PATH = Path(__file__).parent / "data" / "eng_data.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["date"] = df["datetime"].dt.date
    df["month_start"] = df["datetime"].dt.to_period("M").dt.to_timestamp()
    df["felt_label"] = df["felt_in_kg"].map({True: "Felt", False: "Not felt"})
    df["epicenter_label"] = df["epicenter_inside"].map(
        {True: "Inside Kyrgyzstan", False: "Outside Kyrgyzstan"}
    )
    return df.sort_values("datetime")


def format_number(value: float, suffix: str = "") -> str:
    return f"{value:,.1f}{suffix}"


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    min_date = df["datetime"].min().date()
    max_date = df["datetime"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    mpv_range = st.sidebar.slider(
        "Magnitude (MPV)",
        float(df["mpv"].min()),
        float(df["mpv"].max()),
        (float(df["mpv"].min()), float(df["mpv"].max())),
        step=0.1,
    )

    depth_range = st.sidebar.slider(
        "Depth, km",
        float(df["depth"].min()),
        float(df["depth"].max()),
        (float(df["depth"].min()), float(df["depth"].max())),
        step=1.0,
    )

    regions = st.sidebar.multiselect(
        "Region",
        options=sorted(df["region"].unique()),
        default=sorted(df["region"].unique()),
    )

    felt_options = st.sidebar.multiselect(
        "Felt in KG",
        options=["Felt", "Not felt"],
        default=["Felt", "Not felt"],
    )

    epicenter_options = st.sidebar.multiselect(
        "Epicenter",
        options=["Inside Kyrgyzstan", "Outside Kyrgyzstan"],
        default=["Inside Kyrgyzstan", "Outside Kyrgyzstan"],
    )

    if len(date_range) != 2:
        start_date, end_date = min_date, max_date
    else:
        start_date, end_date = date_range

    return df[
        (df["date"] >= start_date)
        & (df["date"] <= end_date)
        & (df["mpv"].between(*mpv_range))
        & (df["depth"].between(*depth_range))
        & (df["region"].isin(regions))
        & (df["felt_label"].isin(felt_options))
        & (df["epicenter_label"].isin(epicenter_options))
    ]


def metric_cards(df: pd.DataFrame) -> None:
    total = len(df)
    avg_mpv = df["mpv"].mean() if total else 0
    max_mpv = df["mpv"].max() if total else 0
    avg_depth = df["depth"].mean() if total else 0
    felt_share = (df["felt_in_kg"].mean() * 100) if total else 0

    cols = st.columns(5)
    cols[0].metric("Events", f"{total:,}")
    cols[1].metric("Avg MPV", format_number(avg_mpv))
    cols[2].metric("Max MPV", format_number(max_mpv))
    cols[3].metric("Avg depth", format_number(avg_depth, " km"))
    cols[4].metric("Felt in KG", format_number(felt_share, "%"))


def render_empty_state() -> None:
    st.warning("No events match the selected filters.")


def main() -> None:
    st.title("Earthquake Activity Dashboard")
    st.caption("Interactive analysis of seismic events by location, magnitude, depth, and time.")

    if not DATA_PATH.exists():
        st.error(f"Data file was not found: {DATA_PATH}")
        st.stop()

    df = load_data(DATA_PATH)
    filtered = apply_filters(df)

    metric_cards(filtered)

    if filtered.empty:
        render_empty_state()
        st.stop()

    st.divider()

    map_fig = px.scatter_mapbox(
        filtered,
        lat="latitude",
        lon="longitude",
        color="mpv",
        size="mpv",
        hover_name="region",
        hover_data={
            "datetime": True,
            "depth": ":.1f",
            "intensity_at_source_i0": ":.1f",
            "energy_class_k": ":.1f",
            "latitude": ":.2f",
            "longitude": ":.2f",
        },
        color_continuous_scale="Turbo",
        zoom=5,
        height=520,
    )
    map_fig.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=20, b=0),
        coloraxis_colorbar_title="MPV",
    )

    st.subheader("Epicenter Map")
    st.plotly_chart(map_fig, use_container_width=True)

    left, right = st.columns(2)

    monthly = (
        filtered.groupby("month_start", as_index=False)
        .agg(events=("mpv", "size"), avg_mpv=("mpv", "mean"), max_mpv=("mpv", "max"))
        .sort_values("month_start")
    )
    monthly_fig = px.line(
        monthly,
        x="month_start",
        y="events",
        markers=True,
        title="Events by Month",
        labels={"month_start": "Month", "events": "Events"},
    )
    monthly_fig.update_layout(margin=dict(l=0, r=0, t=45, b=0))
    left.plotly_chart(monthly_fig, use_container_width=True)

    top_regions = (
        filtered.groupby("region", as_index=False)
        .agg(events=("mpv", "size"), avg_mpv=("mpv", "mean"))
        .sort_values("events", ascending=False)
        .head(10)
    )
    region_fig = px.bar(
        top_regions,
        x="events",
        y="region",
        color="avg_mpv",
        orientation="h",
        title="Top Regions",
        labels={"events": "Events", "region": "Region", "avg_mpv": "Avg MPV"},
        color_continuous_scale="Viridis",
    )
    region_fig.update_layout(margin=dict(l=0, r=0, t=45, b=0), yaxis={"categoryorder": "total ascending"})
    right.plotly_chart(region_fig, use_container_width=True)

    left, right = st.columns(2)

    magnitude_fig = px.histogram(
        filtered,
        x="mpv",
        nbins=18,
        color="felt_label",
        title="Magnitude Distribution",
        labels={"mpv": "MPV", "count": "Events", "felt_label": "Status"},
        barmode="overlay",
    )
    magnitude_fig.update_layout(margin=dict(l=0, r=0, t=45, b=0))
    left.plotly_chart(magnitude_fig, use_container_width=True)

    depth_fig = px.scatter(
        filtered,
        x="depth",
        y="mpv",
        color="region",
        size="energy_class_k",
        hover_data=["datetime", "intensity_at_source_i0"],
        title="Depth vs Magnitude",
        labels={"depth": "Depth, km", "mpv": "MPV", "energy_class_k": "Energy class"},
    )
    depth_fig.update_layout(margin=dict(l=0, r=0, t=45, b=0))
    right.plotly_chart(depth_fig, use_container_width=True)

    st.subheader("Filtered Data")
    table = filtered[
        [
            "datetime",
            "region",
            "latitude",
            "longitude",
            "mpv",
            "depth",
            "felt_in_kg",
            "intensity_at_source_i0",
            "energy_class_k",
            "epicenter_inside",
        ]
    ].sort_values("datetime", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.download_button(
        "Download filtered CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="filtered_earthquakes.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
