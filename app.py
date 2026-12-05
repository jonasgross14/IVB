"""IVB-Dashboard für BTCUSDT-Perps.

Start:  streamlit run app.py   (Server: 0.0.0.0:8501, siehe .streamlit/config.toml)
"""
import streamlit as st

from ivb.app_state import page_setup

page_setup("Dashboard")
pages = [
    st.Page("views/heute.py", title="Heute", icon="📈", default=True),
    st.Page("views/statistik.py", title="Statistik", icon="📊", url_path="statistik"),
    st.Page("views/muster.py", title="Muster", icon="🔍", url_path="muster"),
    st.Page("views/backtest.py", title="Backtest", icon="🧪", url_path="backtest"),
    st.Page("views/sessions.py", title="Sessions", icon="🗂️", url_path="sessions"),
    st.Page("views/validierung.py", title="Validierung", icon="✅", url_path="validierung"),
]
st.navigation(pages).run()
