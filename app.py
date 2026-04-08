import streamlit as st
import plotly.graph_objects as go
from datetime import datetime
from utils import (
    load_model, enhanced_predict_news, scrape_article, 
    get_url_credibility, detect_source_from_text, highlight_suspicious_phrases,
    SOURCE_DATABASE
)

st.set_page_config(page_title="Fake News Detector Pro", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { 
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); 
    }
    
    .feature-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0;
        display: flex;
        align-items: flex-start;
        gap: 12px;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(99, 102, 241, 0.4);
        transform: translateX(5px);
    }
    
    .feature-icon {
        font-size: 24px;
        line-height: 1;
    }
    
    .feature-title {
        color: white;
        font-weight: 600;
        font-size: 0.95rem;
        display: block;
        margin-bottom: 4px;
    }
    
    .feature-desc {
        color: #94a3b8;
        font-size: 0.8rem;
        line-height: 1.4;
    }
    
    .card {
        background: rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        margin-bottom: 1rem;
        border-left: 4px solid;
    }
    .card-fake { border-left-color: #ef4444; background: rgba(239, 68, 68, 0.1); }
    .card-real { border-left-color: #22c55e; background: rgba(34, 197, 94, 0.1); }
    .card-verified { border-left-color: #3b82f6; background: rgba(59, 130, 246, 0.15); }
    .card-uncertain { border-left-color: #eab308; background: rgba(234, 179, 8, 0.1); }
    
    .metric-box {
        background: rgba(0,0,0,0.2);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return load_model()

try:
    tokenizer, model = get_model()
except:
    tokenizer, model = None, None

st.markdown("<h1 style='text-align: center; color: white;'>🛡️ Fake News Detector Pro</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8;'>Advanced AI + Live Source Verification</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<h2 style='color: white; font-size: 1.2rem;'>🎛️ Analysis Controls</h2>", unsafe_allow_html=True)
    
    mode = st.radio("Input:", ["📝 Paste Text", "🌐 Analyze URL", "📋 Demo"], label_visibility="collapsed")
    
    st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin: 25px 0;'>", unsafe_allow_html=True)
    
    st.markdown("<h3 style='color: white; font-size: 1rem; margin-bottom: 15px;'>✨ Analysis Features</h3>", unsafe_allow_html=True)
    
    features = [
        ("🤖", "DistilBERT AI", "Deep learning analysis"),
        ("🔍", "Live Verification", "Checks BBC, Reuters, AP in real-time"),
        ("😊", "Sentiment Analysis", "Emotional tone detection"),
        ("🎭", "Propaganda Detection", "Manipulation techniques"),
        ("📖", "Readability Score", "Text complexity analysis"),
        ("⚖️", "Bias Detection", "Political/emotional bias"),
        ("🌐", "Source Check", "Domain credibility analysis")
    ]
    
    for icon, title, desc in features:
        st.markdown(f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div>
                <span class="feature-title">{title}</span>
                <span class="feature-desc">{desc}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin: 25px 0;'>", unsafe_allow_html=True)
    st.caption("© 2024 Fake News Detector Pro")

col1, col2 = st.columns([2, 1])

with col1:
    user_text, url = "", ""
    source_label, source_score = "Unknown", 50
    
    if mode == "📝 Paste Text":
        user_text = st.text_area("Paste article:", height=250)
        if user_text:
            source_label, source_score = detect_source_from_text(user_text)
            if source_score >= 80:
                st.success(f"📰 Detected: {source_label} ({source_score}/100)")
            
    elif mode == "🌐 Analyze URL":
        url = st.text_input("Enter URL:", placeholder="https://www.bbc.com/news/...")
        if url:
            source_label, source_score, is_verified = get_url_credibility(url)
            if is_verified:
                st.success(f"✅ Verified: {source_label} ({source_score}/100)")
            else:
                st.info(f"ℹ️ Source: {source_label} ({source_score}/100)")
    else:
        demos = {
            "BBC Kenya - Weight Loss": "In Kenya, where being overweight was once perceived as a sign of wealth and success, a drive to shed the pounds is now taking hold... (BBC)",
            "Reuters - Markets": "Oil prices climbed on Tuesday amid escalating tensions in the Middle East. Brent crude rose 2% to $74 per barrel, Reuters reports.",
            "Fake: Miracle Cure": "SHOCKING: Doctors hate him! Local man discovers miracle cure! Big Pharma is hiding this!!!"
        }
        choice = st.selectbox("Select:", list(demos.keys()))
        user_text = demos[choice]
        if "BBC" in choice:
            source_label, source_score = "BBC", 90
        elif "Reuters" in choice:
            source_label, source_score = "Reuters", 92

    analyze_btn = st.button("🔍 Analyze Content", type="primary", use_container_width=True)

with col2:
    st.markdown("""
    <div style="background: rgba(255,255,255,0.05); padding: 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.1);">
        <h3 style="color: white; margin-top: 0;">How It Works</h3>
        <ol style="color: #94a3b8; padding-left: 20px;">
            <li><strong style="color: white;">URL Check</strong> - Domain verification</li>
            <li><strong style="color: white;">Live Search</strong> - Google News check</li>
            <li><strong style="color: white;">AI Analysis</strong> - DistilBERT model</li>
            <li><strong style="color: white;">Override</strong> - BBC/Reuters = Auto Real</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

if analyze_btn:
    if not tokenizer:
        st.error("❌ Model not found")
    elif not user_text and not url:
        st.warning("⚠️ Enter text or URL")
    else:
        try:
            with st.spinner("🔍 Analyzing..."):
                if url and not user_text:
                    user_text = scrape_article(url)
                
                result = enhanced_predict_news(user_text, tokenizer, model, url if url else None)
            
            is_verified = result.get('source_override', False)
            method = result.get('verification_method', 'ai_only')
            
            if is_verified:
                final_label, card_class, badge = "Real (Verified)", "card-verified", "✅ VERIFIED"
            elif result["label"] == "Real":
                final_label, card_class, badge = "Real News", "card-real", "✓ REAL"
            else:
                final_label, card_class, badge = "Potentially Fake", "card-fake", "⚠️ FAKE"
            
            st.markdown("---")
            st.markdown(f"""
            <div class='card {card_class}'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <h2 style='color: white; margin: 0;'>{badge}</h2>
                    <span style='background: {"#3b82f6" if is_verified else "#22c55e" if result["label"]=="Real" else "#ef4444"}; color: white; padding: 6px 16px; border-radius: 20px; font-weight: bold;'>
                        {result['confidence']*100:.0f}%
                    </span>
                </div>
                <p style='color: #94a3b8; margin-top: 10px;'>Method: {method.replace('_', ' ').title()}</p>
            </div>
            """, unsafe_allow_html=True)
            
            if result.get('override_reason'):
                st.info(f"**{result['override_reason']}**")
            
            cols = st.columns(4)
            metrics = [("Source Score", f"{result['source_score']}/100"), ("Online Matches", len(result.get('online_matches', []))), ("Emotional Words", result['sentiment']['emotional_words']), ("Suspicious", f"{result['suspicious_score']}/100")]
            for col, (label, val) in zip(cols, metrics):
                col.markdown(f"<div class='metric-box'><div style='color: #94a3b8; font-size: 0.8rem;'>{label}</div><div style='color: white; font-size: 1.2rem; font-weight: bold;'>{val}</div></div>", unsafe_allow_html=True)
            
            if result.get('online_matches'):
                st.markdown("### 🔗 Live Matches")
                for match in result['online_matches'][:3]:
                    st.markdown(f"<div style='background: rgba(16, 185, 129, 0.1); padding: 10px; border-radius: 8px; margin: 5px 0; border-left: 3px solid #10b981;'><strong style='color: #10b981;'>{match['source']}</strong><br/><span style='color: white;'>{match['title'][:80]}...</span></div>", unsafe_allow_html=True)
            
            tab1, tab2, tab3 = st.tabs(["📊 Stats", "📖 Text", "📄 Report"])
            with tab1:
                fig = go.Figure(go.Indicator(mode="gauge+number", value=result['confidence']*100, title={'text': "Confidence"}, gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#10b981" if result['label']=="Real" else "#ef4444"}}))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=250)
                st.plotly_chart(fig, use_container_width=True)
            with tab2:
                st.markdown(f"<div style='background: rgba(0,0,0,0.3); padding: 15px; border-radius: 8px;'>{highlight_suspicious_phrases(user_text[:1500])}</div>", unsafe_allow_html=True)
            with tab3:
                st.download_button("Download Report", f"Result: {final_label}\nSource: {result['source_label']}\nVerified: {result['live_verified']}", file_name="report.txt")

        except Exception as e:
            st.error(f"Error: {e}")