"""Colours, page styling and the shared chart look. Everything is green and white;
amber and red are used only where they carry a meaning (risk band, alert state)."""
import streamlit as st

DARK = "#14532d"
GREEN = "#2e7d32"
MID = "#43a047"
LIGHT = "#a5d6a7"
PALE = "#e8f5e9"
INK = "#12301a"
MUTED = "#5b7061"
GRID = "#e3eee5"

BAND_ORDER = ["low", "medium", "high"]
BAND_COLORS = {"low": "#6dbf7b", "medium": "#e0a31b", "high": "#c0392b"}
BAND_TEXT = {"low": "Low risk", "medium": "Medium risk", "high": "High risk"}

# state -> (label, colour, symbol). The symbol and label mean colour is never the only signal.
STATUS = {
    "ok": ("Healthy", GREEN, "✔"),
    "warn": ("Warning", "#b7791f", "▲"),
    "alert": ("Alert", "#c0392b", "✖"),
    "insufficient_data": ("Not enough data yet", MUTED, "…"),
}
GREENS = [[0, PALE], [0.5, MID], [1, DARK]]          # one-hue scale for magnitude

CSS = f"""
<style>
:root {{ --dark:{DARK}; --green:{GREEN}; --pale:{PALE}; --ink:{INK}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}
h1, h2, h3 {{ color: var(--dark); letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: #f1f8f1; border-right: 1px solid {GRID}; }}
[data-testid="stSidebar"] .brand {{ background: var(--dark); color: #fff; padding: 14px 16px;
    border-radius: 10px; margin-bottom: 12px; }}
[data-testid="stSidebar"] .brand b {{ font-size: 1.05rem; }}
[data-testid="stSidebar"] .brand span {{ font-size: .8rem; opacity: .85; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid {GRID}; border-left: 5px solid var(--green);
    border-radius: 10px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(20,83,45,.06); }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
    background: var(--dark); border: 0; color: #fff; font-weight: 600; }}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
    background: var(--green); }}
.page-head {{ background: linear-gradient(90deg, var(--dark), var(--green)); color: #fff;
    padding: 18px 24px; border-radius: 12px; margin-bottom: 18px; }}
.page-head h2 {{ color: #fff; margin: 0; font-size: 1.5rem; }}
.page-head p {{ margin: 4px 0 0; opacity: .9; }}
.chip {{ display:inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem; color:#fff; }}
.card {{ background:#fff; border:1px solid {GRID}; border-radius:12px; padding:16px 18px; }}
.banner {{ padding: 12px 16px; border-radius: 8px; margin: 6px 0 14px; }}
.risk-number {{ font-size: 3.2rem; font-weight: 700; line-height: 1; color: var(--dark); }}
.login-card {{ background:#fff; border:1px solid {GRID}; border-radius:14px; padding: 28px 30px;
    box-shadow: 0 6px 24px rgba(20,83,45,.10); }}
.small {{ color:{MUTED}; font-size:.85rem; }}
[data-testid="stForm"] {{ border: 1px solid {GRID}; border-radius: 14px; background: #fff; padding: 18px 20px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(f"<div class='page-head'><h2>{title}</h2>{sub}</div>", unsafe_allow_html=True)


def chip(text: str, colour: str) -> str:
    return f"<span class='chip' style='background:{colour}'>{text}</span>"


def band_chip(band: str) -> str:
    return chip(BAND_TEXT.get(band, band), BAND_COLORS.get(band, MUTED))


def banner(text_html: str, colour: str):
    st.markdown(f"<div class='banner' style='border-left:6px solid {colour};background:{colour}14'>"
                f"{text_html}</div>", unsafe_allow_html=True)


def style_fig(fig, height=330, title=None, legend=True):
    """One look for every chart: white, thin gridlines, readable hover."""
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", color=INK, size=13),
        margin=dict(l=8, r=8, t=46 if title else 12, b=8),
        title=dict(text=title, x=0, font=dict(size=15, color=DARK)) if title else None,
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRID, font_size=13),
        legend=dict(orientation="h", y=-0.18, x=0) if legend else None, showlegend=legend,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def show(fig, **kw):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True}, **kw)
