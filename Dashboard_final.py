import streamlit as st
import pandas as pd

from streamlit_extras.metric_cards import style_metric_cards

st.markdown("""
    <style>
    * {
        font-family: "Times New Roman", serif !important;
    }
    </style>
""", unsafe_allow_html=True)

# We load the three CSVs for filling the selectors (dynamically)

with st.sidebar:
    st.image("logo.png", caption="")

    st.write("")
    st.write("")
    st.write("")

    st.write("View detailed analysis and insights:")

    # Open the PDF in binary mode
    with open("Whirlpoolstreamlit.pdf", "rb") as f:
        pdf_bytes = f.read()

    # Create the download button
    st.download_button(
        label="Download Whirlpool PDF",
        data=pdf_bytes,
        file_name="Whirlpoolstreamlit.pdf",
        mime="application/pdf"
    )

st.title("Business Sales Forcasting KPI Dashboard")
st.write("Predictive sales dashboard powered by machine learning to support commercial and inventory decisions.")
st.write("RMSE: 3.21, MAE: 1.02")
st.write("KPI's")


def cards(x, y, z, dev_x):
    col1, col2, col3 = st.columns(3)

    col1.metric(label="Total Sell-Out (QTY)", value="4,681,797", delta="+9%")
    col2.metric(label="Total Gross Sales", value="13,333,895,579.64", delta="+2%")
    col3.metric(label="Average Unit Price", value="4601", delta="+3%")

    style_metric_cards()


x = 123  # rf.predict()
cards(x, y=12.45, z=-12, dev_x=1)

# grafica predictiva
import pandas as pd
import streamlit as st
import altair as alt

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="QTY Forecast Dashboard",
    layout="wide",
)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("qty_forecast_full(3).csv")
    df["DATE"] = pd.to_datetime(df["DATE"])
    return df


df = load_data()

# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------

st.sidebar.header("Filters")

# SKU filter
all_skus = sorted(df["SKU"].dropna().unique())
default_skus = all_skus[:3] if len(all_skus) >= 3 else all_skus

selected_skus = st.sidebar.multiselect(
    "Select SKU(s):",
    options=all_skus,
    default=default_skus
)

# TP filter
all_tps = sorted(df["TP"].dropna().unique())
selected_tps = st.sidebar.multiselect(
    "Select Trading Partner(s):",
    options=all_tps,
    default=all_tps
)

# Date range filter
min_date = df["DATE"].min().date()
max_date = df["DATE"].max().date()

start_date, end_date = st.sidebar.date_input(
    "Date range:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

# Show/hide forecast
show_forecast = st.sidebar.checkbox("Show forecast period", value=True)

# ---------------------------------------------------------
# APPLY FILTERS
# ---------------------------------------------------------
mask = (
        df["SKU"].isin(selected_skus)
        & df["TP"].isin(selected_tps)
        & (df["DATE"].dt.date >= start_date)
        & (df["DATE"].dt.date <= end_date)
)

filtered = df.loc[mask].copy()

if not show_forecast:
    filtered = filtered[filtered["DATA_TYPE"] == "historical"]

if filtered.empty:
    st.warning("No data available for this selection.")
    st.stop()

filtered = filtered.sort_values("DATE")

# ---------------------------------------------------------
# PREPARE DATA FOR PLOTTING
# ---------------------------------------------------------
plot_df = filtered[["DATE", "SKU", "TP", "QTY", "QTY_PRED", "DATA_TYPE"]].copy()

# melt: one row per (DATE, Type)
plot_df = plot_df.melt(
    id_vars=["DATE", "SKU", "TP", "DATA_TYPE"],
    value_vars=["QTY", "QTY_PRED"],
    var_name="Series",
    value_name="Quantity"
)

# remove NaNs (e.g., QTY for forecast)
plot_df = plot_df.dropna(subset=["Quantity"])

# ---------------------------------------------------------
# CHART: HISTORICAL (solid) + FORECAST (dashed)
# ---------------------------------------------------------
st.subheader("Real vs Predicted / Forecasted Quantity Over Time")

base = (
    alt.Chart(plot_df)
    .encode(
        x=alt.X("DATE:T", title="Date"),
        y=alt.Y("Quantity:Q", title="Quantity"),
        color=alt.Color("Series:N", title="Series"),  # QTY vs QTY_PRED
        tooltip=[
            "DATE:T",
            "SKU:N",
            "TP:N",
            "Series:N",
            "Quantity:Q",
            "DATA_TYPE:N",
        ],
    )
)

hist_lines = base.transform_filter(
    alt.datum.DATA_TYPE == "historical"
).mark_line(point=True)

forecast_lines = base.transform_filter(
    alt.datum.DATA_TYPE == "forecast"
).mark_line(point=True, strokeDash=[5, 5])

chart = (hist_lines + forecast_lines).properties(
    width=950,
    height=450
)

st.altair_chart(chart, use_container_width=True)

# ---------------------------------------------------------
# QTY PREDICTION FOR A SPECIFIC WEEK
# ---------------------------------------------------------
st.markdown("### Weekly SKU Forecast Breakdown (QTY, Price & Revenue)")

selected_week_for_skus = st.date_input(
    "Select a week to see SKU-by-SKU predictions:",
    value=filtered["DATE"].min().date(),
    min_value=filtered["DATE"].min().date(),
    max_value=filtered["DATE"].max().date(),
    key="sku_week_picker",
)

if st.button("Show SKUs selling that week"):
    sel_date2 = pd.to_datetime(selected_week_for_skus).date()

    week_sku_df = filtered[filtered["DATE"].dt.date == sel_date2].copy()

    if week_sku_df.empty:
        st.info("No SKUs found for that week with the current filters.")
    else:
        week_sku_df_display = week_sku_df[
            ["DATE", "SKU", "TP", "QTY", "QTY_PRED", "PRECIO", "DATA_TYPE"]
        ].sort_values(["SKU", "TP"])

        # Predicted revenue = predicted quantity * unit price
        week_sku_df_display["REVENUE_PRED"] = (
            week_sku_df_display["QTY_PRED"] * week_sku_df_display["PRECIO"]
        )

        # Nicer column names
        week_sku_df_display = week_sku_df_display.rename(columns={
            "QTY_PRED": "QTY_PREDICTED",
            "PRECIO": "UNIT_PRICE",
            "REVENUE_PRED": "REVENUE_PREDICTED"
        })

        total_pred_qty = week_sku_df_display["QTY_PREDICTED"].sum()
        total_pred_revenue = week_sku_df_display["REVENUE_PREDICTED"].sum()

        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                label="Total Predicted Quantity (All SKUs)",
                value=f"{total_pred_qty:,.1f}"
            )
        with col2:
            st.metric(
                label="Total Predicted Revenue (All SKUs)",
                value=f"${total_pred_revenue:,.0f} MXN"
            )

        st.markdown("##### Detailed SKU breakdown for that week:")
        st.dataframe(week_sku_df_display.reset_index(drop=True))


# ---------------------------------------------------------
# TABLE
# ---------------------------------------------------------
st.markdown("### Filtered Dataset")
with st.spinner("Loading sample...", show_time=True):
    st.dataframe(
        filtered.sort_values(["SKU", "TP", "DATE"]).reset_index(drop=True)
    )