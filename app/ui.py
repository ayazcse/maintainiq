"""Responsive MaintainIQ visual system."""
import plotly.io as pio
import streamlit as st

PAGES = [
        ("Machine monitoring", "pages/1_Machine_Monitoring.py", ":material/memory:"),
    ("Predictive maintenance", "pages/2_Predictive_Maintenance.py", ":material/query_stats:"),
    ("Failure analysis", "pages/3_Failure_Analysis.py", ":material/troubleshoot:"),
    ("Maintenance planning", "pages/4_Maintenance_Planning.py", ":material/calendar_month:"),
    ("AI analyst", "pages/5_AI_Analyst.py", ":material/psychology:"),
    ("Digital twin", "pages/6_Digital_Twin.py", ":material/science:"),
    ("Model monitoring", "pages/7_Model_Monitoring.py", ":material/query_stats:"),
    ("Work orders", "pages/8_Work_Order_Management.py", ":material/build:"),
    ("Maintenance manuals", "pages/9_Maintenance_Manuals.py", ":material/library_books:"),
]
pio.templates["maintainiq_dark"] = pio.templates["plotly_dark"]
pio.templates["maintainiq_dark"].layout.update(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font={"color":"#D8D0E4","family":"Inter,system-ui,sans-serif"},
    colorway=["#A78BFA","#8B5CF6","#C4B5FD","#6D5BD0","#D8B4FE","#F59E0B"],
    xaxis={"gridcolor":"rgba(156,133,190,.13)"},
    yaxis={"gridcolor":"rgba(156,133,190,.13)"},
)
pio.templates.default = "maintainiq_dark"

def render_chrome(active: str) -> None:
    st.markdown("""
    <style>
    :root{color-scheme:dark}
    .stApp,[data-testid="stAppViewContainer"]{background:radial-gradient(ellipse at 7% 0%,rgba(111,70,190,.16),transparent 35%),radial-gradient(ellipse at 94% 10%,rgba(91,64,160,.10),transparent 32%),#09090d;color:#f4f0fb}
    [data-testid="stHeader"]{background:rgba(9,9,13,.86)}
    [data-testid="stSidebar"]{background:#101015;border-right:1px solid #27232f}
    
        [data-testid="stSidebarNav"] { display: none; }
[data-testid="stSidebarNav"]{display:none}
    .block-container{max-width:1580px;padding:1.15rem clamp(1rem,2.4vw,2.2rem) 2.8rem}
    h1,h2,h3{color:#f7f3ff;letter-spacing:-.035em} p,label,.stCaption{color:#aaa2b7}
    [data-testid="stMetric"]{background:linear-gradient(145deg,#191720,#111116);border:1px solid #302a3b;border-radius:16px;padding:16px 18px;min-height:105px;box-shadow:0 8px 24px #0002}
    [data-testid="stMetricLabel"]{color:#aaa2b7;font-size:.78rem}
    [data-testid="stMetricValue"]{color:#fbf9ff;font-weight:760;letter-spacing:-.045em}
    [data-testid="stVerticalBlockBorderWrapper"]{border-color:#302a3b!important;border-radius:16px!important;background:#14121dbb}
    [data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #302a3b;border-radius:12px;overflow:hidden}
    .stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid #564071;background:#241b32;color:#f4edff;font-weight:650}
    .stButton>button:hover,.stDownloadButton>button:hover{border-color:#a98aff;background:#322342;color:#fff}
    .miq-brand{display:flex;justify-content:space-between;align-items:center;gap:16px;padding:16px 20px;margin-bottom:20px;border:1px solid #30273d;border-radius:17px;background:linear-gradient(110deg,#1c1725,#121117 60%,#21172d);box-shadow:0 14px 34px #0004}
    .miq-lock{display:flex;align-items:center;gap:12px;min-width:0}
    .miq-mark{display:grid;place-items:center;width:39px;height:39px;flex:0 0 39px;border-radius:12px;background:linear-gradient(145deg,#b38cff,#7445d4);color:#fff;font-weight:900;box-shadow:0 5px 18px #8b5be64a}
    .miq-name{font-size:1.18rem;font-weight:850;letter-spacing:-.05em;color:#fff}
    .miq-name span{color:#ad8aff}.miq-sub{font-size:.68rem;color:#a69bb5;margin-top:2px;letter-spacing:.09em}
    .miq-status{white-space:nowrap;border:1px solid #54406e;background:#241c30;padding:7px 11px;border-radius:30px;color:#cbb6ff;font-size:.66rem;font-weight:750;letter-spacing:.07em}
    .miq-active,.miq-kicker{color:#b99aff;font-size:.69rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;margin:0 0 8px}
    .miq-hero{font-size:clamp(1.85rem,3.5vw,2.8rem);line-height:1.08;font-weight:850;letter-spacing:-.055em;color:#f7f3ff;margin:.38rem 0 .65rem}
    .miq-copy{color:#aaa2b7;font-size:.93rem;max-width:800px;line-height:1.65}
    .miq-footer{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;border-top:1px solid #2b2633;margin-top:38px;padding:17px 2px 0;color:#82798f;font-size:.7rem}
    .miq-footer a{color:#b99aff;text-decoration:none}
    @media(max-width:760px){.miq-brand{align-items:flex-start;flex-direction:column;padding:14px 15px}.miq-status{white-space:normal}.block-container{padding-top:.8rem}[data-testid="stMetric"]{min-height:92px;padding:12px}}
    @media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition:none!important}}
    </style>""", unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('<div style="padding:7px 4px 14px"><div style="font-size:1.13rem;font-weight:900;color:#fff">MAINTAIN<span style="color:#b494ff">IQ</span></div><div style="font-size:.63rem;color:#93899f;letter-spacing:.1em">INDUSTRIAL INTELLIGENCE</div></div>', unsafe_allow_html=True)
        st.caption("WORKSPACE NAVIGATION")
        for label,page,icon in PAGES:
            st.page_link(page,label=label,icon=icon,width="stretch")
        st.markdown("---")
        st.caption("Nova Manufacturing Group · Demo workspace")
    st.markdown(f'<div class="miq-brand"><div class="miq-lock"><div class="miq-mark">M</div><div><div class="miq-name">Maintain<span>IQ</span></div><div class="miq-sub">PREDICTIVE MAINTENANCE & INDUSTRIAL OPERATIONS</div></div></div><div class="miq-status">● SIMULATED DATA · PORTFOLIO DEMO</div></div><div class="miq-active">{active}</div>', unsafe_allow_html=True)

def render_footer() -> None:
    st.markdown('<div class="miq-footer"><span><b>MaintainIQ</b> · Industrial decision workspace · Synthetic demonstration data</span><span>Python · ML · SHAP · FastAPI · Streamlit</span><span><a href="https://github.com/ayazcse/maintainiq" target="_blank">View source on GitHub ↗</a></span></div>', unsafe_allow_html=True)
