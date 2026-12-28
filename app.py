"""Streamlit dashboard: when do people repeat themselves to an AI chatbot?

Reads only the files in outputs/, which analysis.ipynb creates.
Run with: streamlit run app.py
"""

import html
import textwrap
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Repetitive AI Prompts", layout="wide")

# ---------- Look (cards, chips, chat bubbles) ----------
st.markdown(
    """
<style>
.block-container {padding-top: 4rem;}
h1 {font-size: 2.6rem !important; font-weight: 800 !important; margin-bottom: 0 !important;}
.subtitle {color: #6b7280; font-size: 1.15rem; margin-top: -0.3rem;}
.question {background: #fff1f0; border-radius: 16px; padding: 14px 18px; display: flex; gap: 14px; align-items: center;}
.question .icon {background: white; border-radius: 50%; width: 52px; height: 52px; min-width: 52px;
                 display: flex; align-items: center; justify-content: center; font-size: 26px;}
.panel {display: flex; gap: 12px; align-items: center; margin-bottom: 4px;}
.panel .nr {background: #eef0f3; border-radius: 50%; width: 38px; height: 38px; min-width: 38px; display: flex;
            align-items: center; justify-content: center; font-weight: 700; font-size: 1.2rem;}
.panel .title {font-weight: 700; font-size: 1.3rem; line-height: 1.2;}
.panel .sub {color: #6b7280; font-size: 0.85rem;}
.tiles {display: flex; flex-wrap: wrap; gap: 12px;}
.tile {border-radius: 16px; padding: 14px; flex: 1 1 130px;}
.tile .icon {border-radius: 50%; width: 44px; height: 44px; display: flex; align-items: center;
             justify-content: center; font-size: 22px; margin-bottom: 10px;}
.tile .big {font-size: 1.7rem; white-space: nowrap; font-weight: 800; line-height: 1.1;}
.tile .small {font-size: 0.85rem; color: #374151;}
.chips {background: #f3f4ff; border-radius: 16px; padding: 12px 14px; margin-top: 12px;}
.chip {display: inline-block; background: #e5e7f0; border-radius: 8px; padding: 3px 10px; margin: 3px; font-size: 0.8rem;}
.chip.off {text-decoration: line-through; color: #9ca3af;}
.msg {display: flex; gap: 10px; align-items: flex-start; margin-bottom: 8px;}
.avatar {border-radius: 50%; width: 36px; height: 36px; min-width: 36px; display: flex; align-items: center;
         justify-content: center; font-size: 18px;}
.bubble {border-radius: 12px; padding: 8px 12px; font-size: 0.85rem; flex-grow: 1;}
.bubble .turn {float: right; color: #6b7280; font-size: 0.75rem; margin-left: 8px;}
.user .avatar {background: #e8eefc;}   .user .bubble {background: #eef2fb;}
.bot .avatar {background: #10a37f; color: white;}   .bot .bubble {background: #e9f5ee;}
.signal .bubble {border: 2px solid #ef4444;}
.insight {display: flex; gap: 14px; align-items: flex-start; margin-bottom: 14px;}
.insight .icon {background: #d1fae5; border-radius: 50%; width: 48px; height: 48px; min-width: 48px;
                display: flex; align-items: center; justify-content: center; font-size: 22px;}
.insight b {font-size: 1rem;}
.insight span {font-size: 0.9rem; color: #374151;}
</style>
""",
    unsafe_allow_html=True,
)


def panel_title(number, title, sub):
    st.markdown(
        f"<div class='panel'><div class='nr'>{number}</div><div><div class='title'>{title}</div>"
        f"<div class='sub'>{sub}</div></div></div>",
        unsafe_allow_html=True,
    )


def tile(icon, number, text, color, icon_color):
    return (
        f"<div class='tile' style='background:{color}'><div class='icon' style='background:{icon_color}'>{icon}</div>"
        f"<div class='big'>{number}</div><div class='small'>{text}</div></div>"
    )


# ---------- Load the files made by analysis.ipynb ----------
# last_change = time the notebook last wrote the files, so the cache reloads after a new run
OUTPUTS = Path(__file__).parent / "outputs"


@st.cache_data
def load_data(last_change):
    names = ["followups", "conversations", "examples", "phrases", "cleaning_log"]
    return [pd.read_csv(OUTPUTS / f"{name}.csv") for name in names]


followups, conversations, examples, phrases, cleaning_log = load_data((OUTPUTS / "followups.csv").stat().st_mtime)

# ---------- Sidebar with filters ----------
st.sidebar.header("🔎 Filters")
models = st.sidebar.multiselect(
    "Select Model", conversations["model"].unique(), default=conversations["model"].unique()
)
languages = ["All"] + conversations["language"].value_counts().head(8).index.tolist()
language = st.sidebar.selectbox("Select Language", languages)

conv_df = conversations[conversations["model"].isin(models)]
filtered_df = followups[followups["model"].isin(models)]
if language != "All":
    conv_df = conv_df[conv_df["language"] == language]
    filtered_df = filtered_df[filtered_df["language"] == language]

if len(filtered_df) == 0:
    st.warning("No conversations match these filters.")
    st.stop()

later_df = filtered_df[filtered_df["position"] >= 3].copy()  # "asked again" needs at least 2 earlier prompts

# ---------- Header ----------
left, right = st.columns([2, 1])
with left:
    st.title("Repetitive AI Prompts & Lost Context")
    st.markdown(
        "<div class='subtitle'>Exploring when and why users repeat or reformulate their prompts in AI conversations.</div>",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        "<div class='question'><div class='icon'>💡</div><div><b>Research Question</b><br>"
        "When do users repeat or reformulate their prompts, and can this be a sign of lost context "
        "in AI conversations?<br><i>Hypothesis: it happens more in longer conversations.</i></div></div>",
        unsafe_allow_html=True,
    )
st.write("")

col1, col2, col3 = st.columns(3, gap="medium")

# ---------- 1 Dataset ----------
with col1:
    with st.container(border=True):
        panel_title(1, "Dataset", "WildChat by AI2 (train-00000-of-00006.parquet), April–May 2023")
        tiles = (
            tile("💬", f"{len(conv_df):,}", "conversations", "#f3f4ff", "#c7d2fe")
            + tile(
                "👥",
                f"{conv_df['turn'].mean():.2f}",
                f"prompts on average (median {conv_df['turn'].median():.0f})",
                "#ecfdf5",
                "#a7f3d0",
            )
            + tile("📄", f"{conv_df['turn'].max()}", "prompts in the longest one", "#fff1f0", "#fecaca")
        )
        st.markdown(f"<div class='tiles'>{tiles}</div>", unsafe_allow_html=True)
        columns = [
            "conversation_id",
            "turn",
            "conversation",
            "model",
            "language",
            "openai_moderation",
            "detoxify_moderation",
            "toxic",
            "redacted",
            "timestamp",
        ]
        chips = "".join(
            f"<span class='chip{' off' if name == 'conversation_id' else ''}'>{name}</span>" for name in columns
        )
        st.markdown(
            f"<div class='chips'>🗄️ <b>Key columns:</b><br>{chips}<br>"
            f"<small>conversation_id is not loaded (privacy)</small></div>",
            unsafe_allow_html=True,
        )

# ---------- 2 Conversation length ----------
with col2:
    with st.container(border=True):
        panel_title(2, "Conversation Length", "Distribution of the number of turns per conversation.")
        fig = px.histogram(x=conv_df["turn"].clip(upper=50), nbins=50, color_discrete_sequence=["#7ea6f6"])
        fig.update_layout(
            height=330,
            margin=dict(l=10, r=10, t=10, b=10),
            bargap=0.15,
            plot_bgcolor="white",
            xaxis_title="Number of turns (50 = 50 or more)",
            yaxis_title="Number of conversations",
        )
        fig.add_annotation(
            x=30,
            y=0.8,
            yref="paper",
            showarrow=False,
            bgcolor="#eef2fb",
            borderpad=10,
            text=f"{(conv_df['turn'] == 1).mean() * 100:.0f}% ask only once (median "
            f"{conv_df['turn'].median():.0f}),<br>but some have many turns (up to {conv_df['turn'].max()}).",
        )
        st.plotly_chart(fig, width="stretch")

# ---------- 3 Example conversation ----------
with col3:
    with st.container(border=True):
        panel_title(3, "Example Conversation", "A real example where the user repeats or says the chatbot forgot.")
        examples = examples.copy()
        examples["messages"] = examples.groupby("conv")["conv"].transform("size")
        conv_ids = examples.sort_values(["type", "messages", "conv"], ascending=[False, True, True])[
            "conv"
        ].unique()  # "says it" first, short first
        number = st.slider("Example", 1, len(conv_ids), 1, label_visibility="collapsed")
        chat = examples[examples["conv"] == conv_ids[number - 1]]
        bubbles = ""
        for _, message in chat.iterrows():
            text = html.escape(textwrap.shorten(str(message["content"]), 220, placeholder=" …")).replace("$", "&#36;")
            who = "user" if message["role"] == "user" else "bot"
            icon = "👤" if who == "user" else "🤖"
            flag = " signal" if message["signal"] else ""
            bubbles += (
                f"<div class='msg {who}{flag}'><div class='avatar'>{icon}</div><div class='bubble'>"
                f"<span class='turn'>Turn {message['turn_nr']}</span>{text}</div></div>"
            )
        with st.container(height=330, border=False):
            st.markdown(bubbles, unsafe_allow_html=True)
        st.caption(f"Red border = the signal ({chat['type'].iloc[0]}). Texts shortened, emails and links hidden.")

# ---------- 4 Possible context-loss signals ----------
with col1:
    with st.container(border=True):
        panel_title(
            4, "Possible Context-Loss Signals", "English follow-up prompts that contain each phrase (whole dataset)."
        )
        shown = phrases[phrases["prompts"] > 0].sort_values("prompts").copy()
        shown["label"] = shown["phrase"] + shown["in my signal"].map({True: "", False: " *"})
        fig2 = px.bar(
            shown,
            x="prompts",
            y="label",
            orientation="h",
            text="prompts",
            color="label",
            color_discrete_sequence=[
                "#9ca3af",
                "#fbbf24",
                "#fb923c",
                "#5eead4",
                "#93c5fd",
                "#c084fc",
                "#f472b6",
                "#a3e635",
                "#f87171",
                "#60a5fa",
            ],
        )
        fig2.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            plot_bgcolor="white",
            xaxis_title="prompts",
            yaxis_title="",
        )
        st.plotly_chart(fig2, width="stretch")
        st.caption(r"\* Not counted as a signal: people also use these words in normal talk.")
        st.markdown(
            f"**What users do instead:** rewrite the prompt **{filtered_df['rewritten'].sum():,}** · "
            f"send it twice **{filtered_df['sent_twice'].sum():,}** · ask an earlier one again "
            f"**{filtered_df['asked_again'].sum():,}** (with your filters)"
        )

# ---------- 5 Languages + 6 Models ----------
with col2:
    with st.container(border=True):
        panel_title(5, "Languages", f"Most conversations are in {conv_df['language'].value_counts().index[0]}.")
        lang = conv_df["language"].value_counts()
        lang = pd.concat([lang.head(3), pd.Series({"Other": lang.iloc[3:].sum()})]).reset_index()
        lang.columns = ["language", "conversations"]
        fig3 = px.pie(
            lang,
            names="language",
            values="conversations",
            hole=0.6,
            color_discrete_sequence=["#7ea6f6", "#f472b6", "#5eead4", "#fbbf24"],
        )
        fig3.update_traces(textinfo="none", sort=False)
        fig3.update_layout(
            height=230,
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            annotations=[dict(text=f"<b>{len(conv_df):,}</b><br>records", showarrow=False, font_size=16)],
        )
        a, b = st.columns([1.2, 1])
        a.plotly_chart(fig3, width="stretch")
        lang["%"] = lang["conversations"] / lang["conversations"].sum() * 100
        legend = "<br><br>"
        for name, percent, color in zip(lang["language"], lang["%"], ["#7ea6f6", "#f472b6", "#5eead4", "#fbbf24"]):
            legend += (
                f"<div style='display:flex; justify-content:space-between; margin:6px 0'>"
                f"<span><span style='color:{color}; font-size:1.2rem'>●</span> {name}</span><span>{percent:.1f}%</span></div>"
            )
        b.markdown(legend, unsafe_allow_html=True)

    with st.container(border=True):
        panel_title(6, "Models", f"Most conversations are from {conv_df['model'].value_counts().index[0]}.")
        model = conv_df["model"].value_counts(normalize=True).reset_index()
        model["%"] = (model["proportion"] * 100).round(0)
        fig4 = px.bar(
            model,
            x="%",
            y="model",
            orientation="h",
            text=model["%"].astype(int).astype(str) + "%",
            color="model",
            color_discrete_map={"gpt-3.5-turbo": "#a78bfa", "gpt-4": "#93c5fd"},
        )
        fig4.update_layout(
            height=150,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            plot_bgcolor="white",
            yaxis_title="",
            xaxis_title="",
        )
        st.plotly_chart(fig4, width="stretch")

# ---------- 7 Key insights ----------
with col3:
    with st.container(border=True):
        panel_title(7, "Key Insights", "Computed from the data with your filters.")
        third = later_df[later_df["position"] == 3]["asked_again"].mean() * 100
        late = later_df[later_df["position"] > 20]["asked_again"].mean() * 100
        cut = filtered_df[filtered_df["cut_off"]]["repeat"].mean() * 100
        normal = filtered_df[~filtered_df["cut_off"] & ~filtered_df["refusal"]]["repeat"].mean() * 100
        insights = [
            (
                "💬",
                "People repeat, but rarely say so",
                f"{filtered_df['repeat'].mean() * 100:.1f}% of follow-ups repeat or rewrite a prompt, but only "
                f"{filtered_df['phrase'].sum()} say 'you forgot', 'as I said' and so on.",
            ),
            (
                "📈",
                "Repeats by position in the conversation",
                "Not enough long conversations with these filters."
                if pd.isna(late)
                else f"Asking an earlier prompt again: {third:.2f}% at the 3rd prompt and {late:.2f}% from the 21st. "
                f"This is a correlation, not proof.",
            ),
            (
                "🔍",
                "These are signals, not proof",
                f"After a cut-off answer {cut:.1f}% of prompts repeat (vs {normal:.1f}%): the user wants the rest, "
                f"not lost context. Many repeats are 'give me more please'.",
            ),
        ]
        for icon, title, text in insights:
            st.markdown(
                f"<div class='insight'><div class='icon'>{icon}</div><div><b>{title}</b><br>"
                f"<span>{text}</span></div></div>",
                unsafe_allow_html=True,
            )

# ---------- Hypothesis ----------
st.divider()
st.subheader("📈 Hypothesis test: more repeats in longer conversations?")
col7, col8 = st.columns(2)

with col7:
    later_df["position_group"] = pd.cut(
        later_df["position"], [2, 3, 5, 10, 20, 1000], labels=["3rd", "4th-5th", "6th-10th", "11th-20th", "21st+"]
    )
    by_position = later_df.groupby("position_group", observed=True)["asked_again"].mean().reset_index()
    by_position["% asked again"] = by_position["asked_again"] * 100
    fig5 = px.bar(by_position, x="position_group", y="% asked again", color_discrete_sequence=["#a78bfa"])
    fig5.update_layout(xaxis_title="which prompt in the conversation", plot_bgcolor="white")
    st.plotly_chart(fig5, width="stretch")
    st.caption("Measured per prompt, because long conversations simply have more chances to repeat.")

with col8:
    later_df["context"] = pd.cut(
        later_df["chars_before"],
        [-1, 2000, 4000, 8000, 16000, 1000000000],
        labels=["<2k", "2-4k", "4-8k", "8-16k", "16k+"],
    )
    by_context = later_df.groupby(["model", "context"], observed=True)["repeat"].mean().reset_index()
    by_context["% repeats"] = by_context["repeat"] * 100
    fig6 = px.line(
        by_context,
        x="context",
        y="% repeats",
        color="model",
        markers=True,
        color_discrete_map={"gpt-3.5-turbo": "#a78bfa", "gpt-4": "#93c5fd"},
    )
    fig6.update_layout(
        xaxis_title="characters already in the conversation", yaxis_rangemode="tozero", plot_bgcolor="white"
    )
    st.plotly_chart(fig6, width="stretch")
    st.caption(
        "With all data, GPT-3.5 rises from 4.9% to about 6.8%. GPT-4 first dips and then rises to 10.1%. "
        "This is a correlation: long chats are also different tasks."
    )

# ---------- Details ----------
with st.expander("What did the chatbot answer right before a repeat?"):
    before = pd.DataFrame(
        {
            "answer before": ["cut off (stopped mid-way)", "refusal ('I cannot…')", "other answers"],
            "% repeats after it": [cut, filtered_df[filtered_df["refusal"]]["repeat"].mean() * 100, normal],
        }
    )
    st.plotly_chart(px.bar(before, x="% repeats after it", y="answer before", orientation="h"), width="stretch")

with st.expander("Cleaning log and limits"):
    st.dataframe(cleaning_log, hide_index=True)
    st.markdown("""
**What this data does NOT let you conclude**
- That a repeat means lost context: many repeats are "give me more please".
- That long conversations *cause* lost context: correlation only.
- That one model is better: different people with different tasks.
- Anything about all chatbot users today: one month in 2023, tech users, toxic chats removed, 1 of 6 shards.
""")
    st.download_button("Download as CSV", filtered_df.to_csv(index=False), "followups_filtered.csv")
