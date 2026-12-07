import streamlit as st
st.set_page_config(page_title='G-SAFE | Guwahati Smart Adaptation for Flood Emergencies', layout='wide', initial_sidebar_state='expanded', page_icon="🌊")

# GSAFE_LOGO

from dashboard.theme import apply_theme
from dashboard.premium import refine, topbar
from dashboard.components import scientific_notice
from dashboard.modules import overview, live, historical, spatial, ground
from dashboard.modules import assistant
from dashboard.modules import command, assistant
from dashboard.modules import visual
PAGES = {'Overview': ('◉', command), 'Live Surveillance': ('◈', live), 'Monsoon Time Machine': ('◷', historical), 'Spatial Analytics': ('▦', spatial), 'Ground Intelligence': ('◎', ground), 'G-SAFE AI': ('✦', assistant), 'Visual Flood Intelligence': ('◉', visual)}
from dashboard.modules import dispatch as gsafe_dispatch
PAGES["Emergency Dispatch & Monitoring"] = ("✚", gsafe_dispatch)


if 'page' not in st.session_state:
    st.session_state.page = 'Overview'
with st.sidebar:
    st.markdown('\n    <div class="fw-brand">G-SAFE</div>\n    <div class="fw-subtitle">Guwahati Smart Adaptation for Flood Emergencies</div>\n    ', unsafe_allow_html=True)
    st.divider()
    st.caption('WORKSPACE')
    for name, (icon, module) in PAGES.items():
        selected = st.session_state.page == name
        if st.button(f'{icon}  {name}', key=f'nav_{name}', type='primary' if selected else 'secondary', width='stretch'):
            st.session_state.page = name
            st.rerun()
    st.divider()
    mode = st.radio('Appearance', ['Light', 'Dark'], horizontal=True)
    if st.button('↻ Reload project data', width='stretch'):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.caption('GUWAHATI, ASSAM\n\n26.1481° N · 91.7548° E\n\nHistorical archive: 2017–2026\n\nG-SAFE GeoAI Research Platform')
theme = apply_theme(mode)
refine(theme)
topbar()
scientific_notice()
# GSAFE_DIRECT_LEARNING
from dashboard import learning as gs_learning
from dashboard import citywide as gs_citywide

gs_learning.toolbar()
gs_learning.render(st.session_state.page)

PAGES[st.session_state.page][1].render(theme)

if st.session_state.page == "Overview":
    gs_citywide.render(theme)

