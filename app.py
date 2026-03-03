import streamlit as st
import pandas as pd
import pyarrow.parquet as pq
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
from PIL import Image

st.set_page_config(page_title="LILA BLACK - Player Journey Visualizer", layout="wide")
st.title("🎮 LILA BLACK — Player Journey Visualizer")

MAP_CONFIG = {
    "AmbroseValley": {"scale": 900,  "origin_x": -370, "origin_z": -473},
    "GrandRift":     {"scale": 581,  "origin_x": -290, "origin_z": -290},
    "Lockdown":      {"scale": 1000, "origin_x": -500, "origin_z": -500},
}

MINIMAP_FILES = {
    "AmbroseValley": "minimaps/AmbroseValley_Minimap.png",
    "GrandRift":     "minimaps/GrandRift_Minimap.png",
    "Lockdown":      "minimaps/Lockdown_Minimap.jpg",
}

EVENT_COLORS = {
    "Position":      "#00aaff",
    "BotPosition":   "#888888",
    "Kill":          "#ff4444",
    "Killed":        "#ff8800",
    "BotKill":       "#ff44aa",
    "BotKilled":     "#ffaa00",
    "KilledByStorm": "#aa44ff",
    "Loot":          "#44ff88",
}

@st.cache_data
def load_all_data():
    frames = []
    for day_folder in sorted(os.listdir("data")):
        full_path = os.path.join("data", day_folder)
        if not os.path.isdir(full_path):
            continue
        for f in os.listdir(full_path):
            filepath = os.path.join(full_path, f)
            try:
                t = pq.read_table(filepath)
                df = t.to_pandas()
                df['day'] = day_folder
                user_id = f.split("_")[0]
                df['is_bot'] = user_id.isdigit()
                frames.append(df)
            except:
                continue
    combined = pd.concat(frames, ignore_index=True)
    combined['event'] = combined['event'].apply(
        lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
    combined['ts_seconds'] = combined['ts'].astype('int64') / 1e6 / 1000
    return combined

with st.spinner("Loading all data..."):
    df = load_all_data()

st.success(f"✅ Loaded {len(df):,} events from {df['day'].nunique()} days")

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("🔧 Filters")

map_choice = st.sidebar.selectbox("Select Map",
    ["AmbroseValley", "GrandRift", "Lockdown"])

day_choice = st.sidebar.selectbox("Select Day",
    sorted(df['day'].unique()))

player_type = st.sidebar.radio("Player Type",
    ["All", "Humans Only", "Bots Only"])

event_types = st.sidebar.multiselect("Event Types",
    sorted(df['event'].unique()),
    default=["Kill", "Killed", "KilledByStorm", "Loot"])

show_heatmap = st.sidebar.checkbox("Show Heatmap", value=False)

st.sidebar.markdown("---")
st.sidebar.subheader("⏱️ Timeline")
max_time = int(df['ts_seconds'].max())
time_range = st.sidebar.slider(
    "Match Time (seconds)",
    min_value=0,
    max_value=max_time if max_time > 0 else 3600,
    value=(0, 300),
    step=10
)

# ── Filter ────────────────────────────────────────────────────
filtered = df[(df['map_id'] == map_choice) & (df['day'] == day_choice)].copy()

if player_type == "Humans Only":
    filtered = filtered[filtered['is_bot'] == False]
elif player_type == "Bots Only":
    filtered = filtered[filtered['is_bot'] == True]

if event_types:
    filtered = filtered[filtered['event'].isin(event_types)]

filtered = filtered[
    (filtered['ts_seconds'] >= time_range[0]) &
    (filtered['ts_seconds'] <= time_range[1])
]

# ── Coordinate conversion (vectorized) ───────────────────────
if len(filtered) > 0:
    cfg = MAP_CONFIG[map_choice]
    u = (filtered['x'] - cfg["origin_x"]) / cfg["scale"]
    v = (filtered['z'] - cfg["origin_z"]) / cfg["scale"]
    filtered['px'] = u * 1024
    filtered['py'] = (1 - v) * 1024

st.sidebar.markdown(f"**Showing {len(filtered):,} events**")

# ── Map display ───────────────────────────────────────────────
@st.fragment
def render_map(filtered, map_choice, day_choice, show_heatmap):
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader(f"🗺️ {map_choice} — {day_choice}")
        img = Image.open(MINIMAP_FILES[map_choice])

        if show_heatmap and len(filtered) > 0:
            fig = px.density_heatmap(filtered, x='px', y='py',
                nbinsx=60, nbinsy=60,
                title=f"Heatmap — {map_choice}",
                color_continuous_scale="Hot")
            fig.update_layout(width=700, height=700,
                xaxis=dict(range=[0, 1024], showgrid=False),
                yaxis=dict(range=[1024, 0], showgrid=False))
            fig.add_layout_image(
                dict(source=img, x=0, y=0,
                     sizex=1024, sizey=1024,
                     xanchor="left", yanchor="bottom",
                     layer="below", sizing="stretch", opacity=0.5))
            st.plotly_chart(fig, use_container_width=True)

        else:
            fig = go.Figure()
            fig.add_layout_image(
                dict(source=img, x=0, y=1024,
                     sizex=1024, sizey=1024,
                     xanchor="left", yanchor="top",
                     layer="below", sizing="stretch"))

            if len(filtered) > 0:
                for event in filtered['event'].unique():
                    ev_data = filtered[filtered['event'] == event]
                    color = EVENT_COLORS.get(event, "#ffffff")
                    symbol = "circle-open" if ev_data['is_bot'].any() else "circle"
                    fig.add_trace(go.Scatter(
                        x=ev_data['px'], y=ev_data['py'],
                        mode='markers',
                        name=event,
                        marker=dict(color=color, size=6, symbol=symbol),
                        text=ev_data['user_id'],
                        hovertemplate=f"<b>{event}</b><br>x=%{{x:.0f}}, y=%{{y:.0f}}<extra></extra>"
                    ))

            fig.update_layout(
                width=700, height=700,
                xaxis=dict(range=[0, 1024], showgrid=False, zeroline=False),
                yaxis=dict(range=[1024, 0], showgrid=False, zeroline=False),
                plot_bgcolor="black",
                paper_bgcolor="#1a1a2e",
                font_color="white",
                legend=dict(bgcolor="#1a1a2e", font_color="white"))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📊 Stats")
        st.metric("Total Events", f"{len(filtered):,}")
        st.metric("Unique Players", filtered['user_id'].nunique())
        st.metric("Unique Matches", filtered['match_id'].nunique())

        st.markdown("**Events Breakdown**")
        if len(filtered) > 0:
            event_counts = filtered['event'].value_counts()
            for evt, count in event_counts.items():
                color = EVENT_COLORS.get(evt, "#ffffff")
                st.markdown(f"<span style='color:{color}'>■</span> {evt}: **{count}**",
                    unsafe_allow_html=True)

render_map(filtered, map_choice, day_choice, show_heatmap)