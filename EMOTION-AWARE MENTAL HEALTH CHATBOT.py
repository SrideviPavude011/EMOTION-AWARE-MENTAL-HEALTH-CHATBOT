import streamlit as st
from transformers import pipeline
import re
import emoji
from datetime import datetime

# ------------------------------
# APP SETUP
# ------------------------------
st.set_page_config(page_title="AI Mental Health Chatbot", page_icon="🧠", layout="centered")

st.title("🧠 Sentiment & Emotion-Aware Chatbot (Mental Health Support Prototype)")
st.markdown("""
This is a **prototype AI chatbot** that uses **sentiment** and **emotion** detection
to generate empathetic responses for mental health conversations.

⚠️ **Disclaimer:** This tool is for educational use only and **not a substitute for therapy or professional care**.
If you’re in crisis, please contact local emergency services immediately.
""")

# ------------------------------
# LOAD MODELS
# ------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    sentiment_model = pipeline("sentiment-analysis")
    emotion_model = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        return_all_scores=True
    )
    return sentiment_model, emotion_model

with st.spinner("Loading AI models... please wait ⏳"):
    sentiment_pipe, emotion_pipe = load_models()

# ------------------------------
# HELPER FUNCTIONS
# ------------------------------
CRISIS_KEYWORDS = [
    r"\bkill myself\b", r"\bsuicid(e|al)\b", r"\bwant to die\b",
    r"\bend my life\b", r"\bdon’t want to live\b", r"\bself[- ]harm\b"
]
CRISIS_REGEX = re.compile("|".join(CRISIS_KEYWORDS), flags=re.IGNORECASE)

EMPATHETIC_TEMPLATES = {
    "sadness": "I’m sorry you’re feeling sad. Would you like to talk more about what’s making you feel this way?",
    "joy": "That’s wonderful! I’m glad something made you happy. Would you like to share more?",
    "anger": "I can sense your frustration. It’s okay to feel angry — what triggered it?",
    "fear": "It seems like you’re feeling anxious. Do you want to tell me what’s worrying you?",
    "surprise": "That sounds unexpected! Tell me more about what happened.",
    "neutral": "Thanks for sharing your thoughts. Would you like to talk more about it?"
}

def detect_crisis(text):
    return bool(CRISIS_REGEX.search(text))

def analyze_text(text):
    clean_text = emoji.replace_emoji(text, replace="").strip()
    sentiment = sentiment_pipe(clean_text)[0]
    emotion_scores = emotion_pipe(clean_text)
    if isinstance(emotion_scores, list) and isinstance(emotion_scores[0], list):
        scores_list = emotion_scores[0]
    else:
        scores_list = emotion_scores
    emotions = {e['label'].lower(): e['score'] for e in scores_list}
    dominant = max(emotions.items(), key=lambda x: x[1])[0] if emotions else "neutral"
    return sentiment, emotions, dominant

def generate_response(user_input, sentiment, emotions, dominant):
    if detect_crisis(user_input):
        return (
            "I'm really concerned by what you said. If you are in **immediate danger**, please contact your **local emergency services** or a trusted person nearby.\n\n"
            "If you're in India, you can reach the **National Helpline** or **Snehi (91-22-2772-6771)** for help.\n\n"
            "You are not alone — help is available ❤️"
        )
    template = EMPATHETIC_TEMPLATES.get(dominant, EMPATHETIC_TEMPLATES["neutral"])
    sent_label = sentiment["label"].lower()
    sent_note = " That sounds positive!" if "pos" in sent_label else (
        " I can sense some negativity in your tone." if "neg" in sent_label else "")
    return f"{template}{sent_note}\n\nWould you like me to share a calming tip or breathing exercise?"

# ------------------------------
# CHAT INTERFACE
# ------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_text = st.text_input("You:", placeholder="Type what’s on your mind...", key="user_input")

if st.button("Send") and user_text.strip():
    timestamp = datetime.now().strftime("%H:%M:%S")
    sentiment, emotions, dominant = analyze_text(user_text)
    reply = generate_response(user_text, sentiment, emotions, dominant)
    st.session_state.chat_history.append({
        "time": timestamp,
        "user": user_text,
        "sentiment": sentiment,
        "emotions": emotions,
        "dominant": dominant,
        "reply": reply
    })

# ------------------------------
# DISPLAY CHAT HISTORY
# ------------------------------
for msg in reversed(st.session_state.chat_history):
    st.markdown(f"🕒 *{msg['time']}*")
    st.markdown(f"**You:** {msg['user']}")
    st.markdown(
        f"**Analysis →** Sentiment: `{msg['sentiment']['label']}` "
        f"({msg['sentiment']['score']:.2f}) | Dominant Emotion: `{msg['dominant']}`"
    )
    top_emotions = ", ".join(
        f"{k}: {v:.2f}" for k, v in sorted(msg["emotions"].items(), key=lambda x: -x[1])[:3]
    )
    st.markdown(f"**Emotion Scores:** {top_emotions}")
    st.markdown(f"**Bot:** {msg['reply']}")
    st.markdown("---")
