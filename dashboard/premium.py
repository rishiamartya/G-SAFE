import streamlit as st


def refine(theme):

    bg = theme["bg"]
    panel = theme["panel"]
    card = theme["card"]
    text = theme["text"]
    muted = theme["muted"]
    border = theme["border"]
    accent = theme["accent"]

    st.markdown(f"""
    <style>

    .stApp {{
        background: {bg};
        color: {text};
        font-family: -apple-system, BlinkMacSystemFont,
                     "Helvetica Neue", Arial, sans-serif;
    }}

    .block-container {{
        max-width: 1700px;
        padding: 2rem 2.4rem 4rem;
    }}

    [data-testid="stSidebar"] {{
        background: {panel};
        border-right: 1px solid {border};
        min-width: 265px;
    }}

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {{
        color: {text};
    }}

    h1, h2, h3 {{
        color: {text} !important;
        font-weight: 700 !important;
        letter-spacing:0px;
    }}

    [data-testid="stMetric"] {{
        background: {card};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 17px 19px;
        min-height: 115px;
    }}

    [data-testid="stMetricValue"] {{
        color: {text} !important;
        font-weight: 700;
        letter-spacing:0px;
    }}

    [data-testid="stMetricLabel"] p {{
        color: {muted} !important;
        font-weight: 600;
    }}

    div.stButton > button,
    div.stDownloadButton > button {{
        border: 1px solid {border} !important;
        border-radius: 10px !important;
        background: {card} !important;
        color: {text} !important;
        font-weight: 600;
        min-height: 42px;
        transition: background 120ms ease;
    }}

    div.stButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {{
        background: {accent} !important;
        color: white !important;
        border-color: {accent} !important;
    }}

    div.stButton > button[kind="primary"] p,
    button[data-testid="stBaseButton-primary"] p {{
        color: white !important;
    }}

    div.stButton > button:hover {{
        border-color: {accent} !important;
    }}

    [data-testid="stExpander"] {{
        background: {card};
        border-radius: 12px;
    }}

    [data-testid="stChatMessage"] {{
        background: {panel};
        border: 1px solid {border};
        border-radius: 16px;
        padding: 16px;
    }}

    [data-testid="stChatMessage"] p {{
        color: {text};
    }}

    [data-testid="stCaptionContainer"] p {{
        color: {muted} !important;
    }}

    [data-baseweb="tab-list"] {{
        gap: 12px;
        border-bottom: 1px solid {border};
    }}

    [data-baseweb="tab"] {{
        color: {text};
        font-weight: 600;
        padding: 12px;
    }}

    [data-baseweb="tab-highlight"] {{
        background-color: {accent};
    }}

    .fw-brand {{
        font-size: 28px;
        font-weight: 800;
        color: {text};
        letter-spacing:0px;
    }}

    .fw-subtitle {{
        font-size: 10px;
        color: {muted};
        letter-spacing:0px;
        font-weight: 700;
    }}

    .fw-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 0 18px;
        border-bottom: 1px solid {border};
        margin-bottom: 20px;
    }}

    .fw-header-title {{
        font-size: 23px;
        font-weight: 750;
        color: {text};
        letter-spacing:0px;
    }}

    .fw-header-label {{
        font-size: 11px;
        color: {muted};
        letter-spacing:0px;
    }}

    @media(max-width: 768px) {{

        .block-container {{
            padding: 1rem 1rem 3rem;
        }}

        .fw-header-label {{
            display: none;
        }}

    }}

    </style>
    """, unsafe_allow_html=True)


def topbar(*args, **kwargs):
    return None
