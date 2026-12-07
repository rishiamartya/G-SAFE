import streamlit as st

THEMES = {
    "Light": {
        "bg": "#FFFFFF",
        "panel": "#F5F5F7",
        "card": "#FFFFFF",
        "text": "#1D1D1F",
        "muted": "#66666E",
        "border": "#E5E5EA",
        "accent": "#007AFF",
        "grid": "#E5E5EA",
        "map": "open-street-map"
    },
    "Dark": {
        "bg": "#000000",
        "panel": "#111113",
        "card": "#1C1C1E",
        "text": "#F5F5F7",
        "muted": "#B4B4BC",
        "border": "#38383A",
        "accent": "#0A84FF",
        "grid": "#303034",
        "map": "open-street-map"
    }
}


def apply_theme(mode):

    theme = THEMES.get(mode, THEMES["Light"])

    st.markdown(f"""
    <style>
    .stApp {{
        background-color: {theme["bg"]};
        color: {theme["text"]};
    }}
    </style>
    """, unsafe_allow_html=True)

    return theme


def style_chart(fig, theme, height=380):

    fig.update_layout(
        template=(
            "plotly_dark"
            if theme["bg"] == "#000000"
            else "plotly_white"
        ),
        paper_bgcolor=theme["bg"],
        plot_bgcolor=theme["bg"],
        font=dict(
            family="Arial, sans-serif",
            size=14,
            color=theme["text"]
        ),
        title_font=dict(
            size=19,
            color=theme["text"]
        ),
        margin=dict(l=25, r=25, t=55, b=35),
        height=height,
        legend=dict(
            orientation="h",
            y=-0.20,
            font=dict(
                size=13,
                color=theme["text"]
            )
        ),
        hoverlabel=dict(
            bgcolor=theme["card"],
            font_color=theme["text"],
            font_size=13
        )
    )

    fig.update_xaxes(
        gridcolor=theme["grid"],
        tickfont=dict(
            size=13,
            color=theme["text"]
        ),
        title_font=dict(
            size=15,
            color=theme["text"]
        ),
        automargin=True,
        showline=True,
        linecolor=theme["border"]
    )

    fig.update_yaxes(
        gridcolor=theme["grid"],
        tickfont=dict(
            size=13,
            color=theme["text"]
        ),
        title_font=dict(
            size=15,
            color=theme["text"]
        ),
        automargin=True,
        showline=True,
        linecolor=theme["border"]
    )

    return fig
