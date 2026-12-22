import datetime
from pathlib import Path
import streamlit as st
from model_utils import get_options


def load_css(css_path: str = "style.css"):
    full_path = Path(__file__).parent / css_path
    with open(full_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("### 🏨 Booking AI")
        st.markdown(
            "A smart system for predicting hotel booking cancellations using **Machine Learning**."
        )
        st.divider()
        st.markdown("**📌 Target Classes:**")
        st.markdown("- `0` → **Canceled**")
        st.markdown("- `1` → **Not Canceled**")


def render_header():
    st.markdown(
        '<div class="hero-title">Hotel Booking Cancellation Predictor</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">Enter the booking details below to predict the likelihood of cancellation or confirmation</div>',
        unsafe_allow_html=True,
    )


def render_inputs(encoders) -> tuple[bool, dict]:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.markdown('<div class="section-title"> Guests & Stay Details</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                num_adults = st.number_input("Number of Adults", min_value=0, max_value=10, value=2)
                weekend_nights = st.number_input("Weekend Nights", min_value=0, max_value=14, value=1)
                car_parking = st.selectbox(
                    "Car Parking Space",
                    options=[0, 1],
                    format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                )
            with c2:
                num_children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)
                week_nights = st.number_input("Week Nights", min_value=0, max_value=30, value=2)
                special_requests = st.slider("Special Requests", min_value=0, max_value=5, value=0)

        with st.container(border=True):
            st.markdown('<div class="section-title"> Reservation Date & Lead Time</div>', unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            with d1:
                reservation_date = st.date_input("Date of Reservation", value=datetime.date(2018, 10, 2))
            with d2:
                lead_time = st.number_input("Lead Time (days before arrival)", min_value=0, max_value=500, value=57)

    with col2:
        with st.container(border=True):
            st.markdown('<div class="section-title"> Room, Meal & Pricing</div>', unsafe_allow_html=True)
            meal_options = get_options(encoders, "type of meal", ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"])
            room_options = get_options(encoders, "room type", [f"Room_Type {i}" for i in range(1, 8)])
            segment_options = get_options(encoders, "market segment type", ["Online", "Offline", "Corporate", "Complementary", "Aviation"])

            meal_type = st.selectbox("Type of Meal", options=meal_options)
            room_type = st.selectbox("Room Type", options=room_options)
            market_segment = st.selectbox("Market Segment Type", options=segment_options)
            average_price = st.number_input("Average Price (€)", min_value=0.0, max_value=1000.0, value=99.45, step=1.0)

        with st.container(border=True):
            st.markdown('<div class="section-title">Guest History</div>', unsafe_allow_html=True)
            h1, h2, h3 = st.columns(3)
            with h1:
                repeated = st.selectbox(
                    "Repeated Guest",
                    options=[0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No",
                )
            with h2:
                p_c = st.number_input("Previous Canceled", min_value=0, max_value=20, value=0)
            with h3:
                    p_not_c = st.number_input("Previous Not Canceled", min_value=0, max_value=60, value=0)

    st.write("")
    submitted = st.button("✨ Predict Booking Status")

    input_data = {
        "number of adults": num_adults,
        "number of children": num_children,
        "number of weekend nights": weekend_nights,
        "number of week nights": week_nights,
        "type of meal": meal_type,
        "car parking space": car_parking,
        "room type": room_type,
        "lead time": lead_time,
        "market segment type": market_segment,
        "repeated": repeated,
        "P-C": p_c,
        "P-not-C": p_not_c,
        "average price": average_price,
        "special requests": special_requests,
        "reservation_year": reservation_date.year,
        "reservation_month": reservation_date.month,
        "reservation_dayofweek": reservation_date.weekday(),
    }

    return submitted, input_data


def render_result(pred: int, prob):
    st.write("")
    if pred == 0:
        prob_val = f"{prob[0] * 100:.1f}%" if prob is not None else "N/A"
        st.markdown(
            f"""
            <div class="result-canceled">
                <div class="result-title" style="color:#fca5a5;">
                    Booking Likely Canceled
                </div>
                <div class="prob-text">Cancellation Probability: <b>{prob_val}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        prob_val = f"{prob[1] * 100:.1f}%" if prob is not None else "N/A"
        st.markdown(
            f"""
            <div class="result-safe">
                <div class="result-title" style="color:#6ee7b7;"> 
                Booking Likely Not Canceled
                </div>
                <div class="prob-text">Confirmation Probability: 
                <b>{prob_val}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )