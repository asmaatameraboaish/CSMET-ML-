import streamlit as st
from model_utils import load_artifacts, predict_booking
from ui import load_css, render_header, render_inputs, render_result, render_sidebar


def main():
    st.set_page_config(
        page_title="Booking Cancellation Predictor",
        page_icon="🏨",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_css("style.css")

    try:
        _, encoders, _, _ = load_artifacts()
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        st.stop()

    render_sidebar()
    render_header()

    submitted, input_data = render_inputs(encoders)

    if submitted:
        pred, prob = predict_booking(input_data)
        render_result(pred, prob)


if __name__ == "__main__":
    main()