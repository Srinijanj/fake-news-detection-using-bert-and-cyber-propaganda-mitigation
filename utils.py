import re
import requests
import numpy as np
from bs4 import BeautifulSoup
from newspaper import Article
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
import torch
from typing import Dict, List, Tuple, Optional
from cachetools import cached, TTLCache
from textblob import TextBlob
import spacy
import warnings

warnings.filterwarnings("ignore")

cache = TTLCache(maxsize=100, ttl=3600)

try:
    nlp = spacy.load("en_core_web_sm")
except:
    import spacy.cli
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

LABEL_MAP = {0: "Real", 1: "Fake"}

SUSPICIOUS_WORDS = {
    "shocking": 0.95, "secret": 0.9, "exposed": 0.9, "miracle": 0.98,
    "scandal": 0.92, "urgent": 0.85, "banned": 0.88, "conspiracy": 0.99,
    "100%": 0.97, "guaranteed": 0.96, "breaking": 0.8, "must read": 0.7,
    "unbelievable": 0.95, "viral": 0.6, "warning": 0.75, "cure": 0.9,
    "instant": 0.85, "free": 0.7, "limited time": 0.8, "act now": 0.85
}

SOURCE_DATABASE = {
    "reuters.com": {"credibility": 92, "bias": "neutral", "type": "news"},
    "apnews.com": {"credibility": 94, "bias": "neutral", "type": "news"},
    "bbc.com": {"credibility": 90, "bias": "left-center", "type": "news"},
    "bbci.co.uk": {"credibility": 90, "bias": "left-center", "type": "news"},
    "nytimes.com": {"credibility": 88, "bias": "left", "type": "news"},
    "theguardian.com": {"credibility": 87, "bias": "left", "type": "news"},
    "npr.org": {"credibility": 89, "bias": "left-center", "type": "news"},
    "wsj.com": {"credibility": 88, "bias": "right-center", "type": "news"},
    "cnn.com": {"credibility": 78, "bias": "left", "type": "news"},
    "aljazeera.com": {"credibility": 85, "bias": "left", "type": "news"},
    "france24.com": {"credibility": 85, "bias": "neutral", "type": "news"},
    "dw.com": {"credibility": 85, "bias": "neutral", "type": "news"},
    "washingtonpost.com": {"credibility": 85, "bias": "left", "type": "news"},
    "bloomberg.com": {"credibility": 88, "bias": "neutral", "type": "news"},
    "ft.com": {"credibility": 87, "bias": "neutral", "type": "news"},
    "sciencemag.org": {"credibility": 97, "bias": "neutral", "type": "scientific"},
    "nature.com": {"credibility": 98, "bias": "neutral", "type": "scientific"},
    "naturalnews.com": {"credibility": 15, "bias": "right", "type": "conspiracy"},
    "infowars.com": {"credibility": 10, "bias": "right", "type": "conspiracy"},
    "breitbart.com": {"credibility": 25, "bias": "right", "type": "biased"},
    "dailymail.co.uk": {"credibility": 40, "bias": "right", "type": "tabloid"},
    "theonion.com": {"credibility": 5, "bias": "neutral", "type": "satire"},
    "twitter.com": {"credibility": 50, "bias": "varies", "type": "social"},
    "facebook.com": {"credibility": 45, "bias": "varies", "type": "social"},
    "reddit.com": {"credibility": 60, "bias": "varies", "type": "social"},
}

def verify_news_online(text: str, top_n: int = 5) -> Dict:
    search_query = text[:150].replace(' ', '+')
    trusted_domains = [
        'bbc.com', 'reuters.com', 'apnews.com', 'theguardian.com', 
        'npr.org', 'cnn.com', 'aljazeera.com', 'france24.com',
        'dw.com', 'washingtonpost.com', 'nytimes.com', 'wsj.com',
        'bloomberg.com', 'ft.com'
    ]
    
    matches = []
    verified = False
    verification_score = 0
    
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        search_url = f"https://news.google.com/rss/search?q={search_query}"
        
        response = requests.get(search_url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.content, 'xml')
        
        items = soup.find_all('item')[:top_n]
        
        for item in items:
            title = item.title.text if item.title else ""
            link = item.link.text if item.link else ""
            source = item.source.text if item.source else "Unknown"
            
            is_trusted = any(domain in link.lower() for domain in trusted_domains)
            
            if is_trusted:
                text_words = set(text.lower().split()[:50])
                title_words = set(title.lower().split())
                similarity = len(text_words & title_words) / max(len(text_words), 1)
                
                if similarity > 0.3:
                    matches.append({
                        'title': title,
                        'source': source,
                        'url': link,
                        'similarity': similarity,
                        'is_trusted': True
                    })
                    verification_score += 20
        
        if len(matches) >= 2:
            verified = True
            verification_score = min(95, 70 + len(matches) * 5)
        elif len(matches) == 1:
            verification_score = 60
            
    except Exception as e:
        print(f"Live verification error: {e}")
        verification_score = 0
    
    return {
        'is_verified_online': verified,
        'verification_score': verification_score,
        'matches_found': len(matches),
        'sources': matches,
        'status': 'verified' if verified else 'not_found' if verification_score == 0 else 'partial'
    }

def check_source_in_text(text: str) -> Dict:
    text_lower = text.lower()
    
    source_patterns = {
        'bbc': {'name': 'BBC News', 'score': 90, 'keywords': ['bbc', 'bbc.com', 'bbci.co.uk']},
        'reuters': {'name': 'Reuters', 'score': 92, 'keywords': ['reuters', 'reuters.com']},
        'ap': {'name': 'Associated Press', 'score': 94, 'keywords': ['ap news', 'associated press', '(ap)']},
        'guardian': {'name': 'The Guardian', 'score': 87, 'keywords': ['the guardian', 'guardian.com']},
        'nytimes': {'name': 'NY Times', 'score': 88, 'keywords': ['nytimes', 'new york times']},
        'npr': {'name': 'NPR', 'score': 89, 'keywords': ['npr', 'npr.org']},
        'cnn': {'name': 'CNN', 'score': 78, 'keywords': ['cnn', 'cnn.com']},
        'aljazeera': {'name': 'Al Jazeera', 'score': 85, 'keywords': ['al jazeera', 'aljazeera.com']},
        'washingtonpost': {'name': 'Washington Post', 'score': 85, 'keywords': ['washington post', 'washingtonpost.com']},
        'bloomberg': {'name': 'Bloomberg', 'score': 88, 'keywords': ['bloomberg', 'bloomberg.com']}
    }
    
    detected_sources = []
    
    for source_id, data in source_patterns.items():
        for keyword in data['keywords']:
            if keyword in text_lower:
                detected_sources.append({
                    'id': source_id,
                    'name': data['name'],
                    'score': data['score'],
                    'matched_keyword': keyword
                })
                break
    
    if detected_sources:
        best = max(detected_sources, key=lambda x: x['score'])
        return {
            'detected': True,
            'source_name': best['name'],
            'credibility_score': best['score'],
            'is_reliable': best['score'] >= 85,
            'all_sources': detected_sources
        }
    
    return {'detected': False, 'source_name': 'Unknown', 'credibility_score': 50, 'is_reliable': False}

def extract_domain(url: str) -> str:
    try:
        domain = url.split("//")[-1].split("/")[0].replace("www.", "").lower()
        parts = domain.split('.')
        if len(parts) > 2:
            main_domain = '.'.join(parts[-2:])
        else:
            main_domain = domain
        return main_domain
    except:
        return ""

def detect_source_from_text(text: str) -> Tuple[str, int]:
    if not text:
        return "Unknown", 50
        
    text_lower = text.lower()[:500]
    
    source_keywords = {
        "bbc": ("BBC", 90), "reuters": ("Reuters", 92),
        "ap)": ("Associated Press", 94), "ap news": ("Associated Press", 94),
        "associated press": ("Associated Press", 94),
        "the guardian": ("The Guardian", 87), "nytimes": ("NY Times", 88),
        "new york times": ("NY Times", 88), "npr": ("NPR", 89),
        "wall street journal": ("WSJ", 88), "wsj": ("WSJ", 88),
        "cnn": ("CNN", 78), "al jazeera": ("Al Jazeera", 85),
        "france 24": ("France 24", 85), "washington post": ("Washington Post", 85),
        "bloomberg": ("Bloomberg", 88)
    }
    
    for keyword, (label, score) in source_keywords.items():
        if keyword in text_lower:
            return label, score
    
    return "Unknown", 50

def get_url_credibility(url: str) -> Tuple[str, int, bool]:
    try:
        if not url:
            return "Unknown", 50, False
            
        domain = extract_domain(url)
        
        if domain in SOURCE_DATABASE:
            info = SOURCE_DATABASE[domain]
            score = int(info.get("credibility", 50))
            label = str(info.get("type", "Unknown")).capitalize()
            is_verified = score >= 85
            return label, score, is_verified

        if domain.endswith((".gov", ".edu", ".mil")):
            return "Government", 90, True
        elif domain.endswith(".org"):
            return "Organization", 70, False
        elif domain.endswith(".com"):
            return "Commercial", 60, False
            
        return "Unknown", 50, False

    except Exception as e:
        print(f"Error: {e}")
        return "Unknown", 50, False

@cached(cache)
def load_model(model_dir: str = "model/checkpoint-250"):
    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        model.eval()
        return tokenizer, model
    except Exception as e:
        print(f"Error: {e}")
        return None, None

@cached(cache)
def predict_news(text: str, tokenizer, model) -> Dict:
    if not text or not text.strip():
        raise ValueError("Empty text")
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    
    pred_idx = int(np.argmax(probs))
    return {
        "label": LABEL_MAP[pred_idx],
        "confidence": float(probs[pred_idx]),
        "prob_fake": float(probs[1]),
        "prob_real": float(probs[0])
    }

@cached(cache)
def scrape_article(url: str) -> str:
    try:
        article = Article(url)
        article.download()
        article.parse()
        if article.text and len(article.text) > 100:
            return article.text

        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        
        for elem in soup(["script", "style", "nav", "footer"]):
            elem.decompose()
        
        text = " ".join([p.get_text(strip=True) for p in soup.find_all("p")])
        return text if len(text) > 100 else ""
    except Exception as e:
        print(f"Scrape error: {e}")
        return ""

def analyze_sentiment(text: str) -> Dict:
    blob = TextBlob(text)
    emotional_words = ["shocking", "outrage", "fear", "anger", "hate", "love", "terrible", "amazing", "killed", "strikes", "urgent", "breaking"]
    emotional_count = sum(1 for w in emotional_words if w in text.lower())
    
    return {
        "polarity": blob.sentiment.polarity,
        "subjectivity": blob.sentiment.subjectivity,
        "emotional_words": emotional_count,
        "exclamations": text.count('!'),
        "sentiment_label": "positive" if blob.sentiment.polarity > 0.1 else "negative" if blob.sentiment.polarity < -0.1 else "neutral"
    }

def detect_propaganda_techniques(text: str) -> List[Dict]:
    techniques = []
    text_lower = text.lower()
    
    loaded = ["miracle", "disaster", "outrage", "shocking", "terrible", "amazing"]
    if any(w in text_lower for w in loaded):
        techniques.append({"name": "Loaded Language", "description": "Emotionally charged words", "examples": []})
    
    exaggeration = ["all", "every", "none", "never", "always", "100%", "guaranteed"]
    if any(w in text_lower for w in exaggeration):
        techniques.append({"name": "Exaggeration", "description": "Absolute terms rarely true", "examples": []})
    
    authority = ["experts say", "scientists confirm", "doctors reveal", "studies show"]
    if any(w in text_lower for w in authority):
        techniques.append({"name": "Appeal to Authority", "description": "Vague expert claims", "examples": []})
    
    urgency = ["act now", "limited time", "urgent", "before it's too late"]
    if any(w in text_lower for w in urgency):
        techniques.append({"name": "False Urgency", "description": "Creates artificial time pressure", "examples": []})
    
    return techniques

def analyze_readability(text: str) -> Dict:
    sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
    words = text.split()
    
    if not sentences or not words:
        return {"flesch_reading_ease": 0, "grade": 0, "level": "Unknown", "words": 0, "sentences": 0}
    
    word_count = len(words)
    sent_count = len(sentences)
    avg_words = word_count / sent_count
    avg_char = sum(len(w) for w in words) / word_count
    
    flesch = 206.835 - (1.015 * avg_words) - (84.6 * avg_char)
    
    if flesch >= 90:
        level = "Very Easy (5th grade)"
    elif flesch >= 80:
        level = "Easy (6th grade)"
    elif flesch >= 70:
        level = "Fairly Easy (7th grade)"
    elif flesch >= 60:
        level = "Standard (8th-9th grade)"
    elif flesch >= 50:
        level = "Fairly Difficult (10th-12th)"
    elif flesch >= 30:
        level = "Difficult (College)"
    else:
        level = "Very Difficult (Graduate)"
    
    return {
        "flesch_reading_ease": max(0, min(100, flesch)),
        "flesch_kincaid_grade": max(0, (0.39 * avg_words) + (11.8 * avg_char) - 15.59),
        "words": word_count,
        "sentences": sent_count,
        "avg_words_per_sentence": avg_words,
        "readability_level": level
    }

def analyze_network_patterns(text: str) -> Dict:
    viral = ["share this", "spread the word", "must read", "go viral", 
             "act now", "limited time", "before it's too late",
             "you won't believe", "shocking", "unbelievable", "breaking",
             "urgent", "warning", "alert"]
    
    count = sum(1 for v in viral if v in text.lower())
    
    patterns = []
    if "share this" in text.lower() or "spread" in text.lower():
        patterns.append({"type": "sharing_language", "description": "Encourages distribution"})
    if "act now" in text.lower() or "limited time" in text.lower():
        patterns.append({"type": "false_urgency", "description": "Artificial deadline pressure"})
    if "you won't believe" in text.lower() or "shocking" in text.lower():
        patterns.append({"type": "clickbait", "description": "Sensationalist language"})
    
    return {
        "is_viral_style": count > 2,
        "network_risk": min(count * 8, 100),
        "patterns": patterns,
        "viral_indicators": count
    }

def detect_bias(text: str) -> Dict:
    bias_indicators = {
        "political_left": ["liberal", "progressive", "socialist", "left-wing", "democrat"],
        "political_right": ["conservative", "right-wing", "republican", "libertarian"],
        "emotional": ["hate", "love", "terrible", "amazing", "outrage", "disgusting"],
        "sensationalist": ["shocking", "unbelievable", "incredible", "mind-blowing"]
    }
    
    found_bias = {}
    total_count = 0
    
    for bias_type, words in bias_indicators.items():
        count = sum(1 for word in words if word in text.lower())
        if count > 0:
            found_bias[bias_type] = count
            total_count += count
    
    return {
        "has_bias": len(found_bias) > 0,
        "bias_types": found_bias,
        "bias_score": min(total_count * 10, 100),
        "bias_level": "High" if total_count > 5 else "Medium" if total_count > 2 else "Low" if total_count > 0 else "None"
    }

def calculate_suspicious_score(basic_result, sentiment, propaganda, readability, network, bias) -> float:
    score = 0
    
    if basic_result["label"] == "Fake":
        score += 25
    
    if sentiment.get("sentiment_label") == "negative":
        score += 5
    
    emotional = sentiment.get("emotional_words", 0)
    if emotional > 3:
        score += min((emotional - 3) * 3, 15)
    
    score += min(sentiment.get("exclamations", 0) * 5, 15)
    score += min(len(propaganda) * 8, 25)
    score += min(network.get("viral_indicators", 0) * 3, 15)
    score += min(bias.get("bias_score", 0) * 0.2, 10)
    
    return min(max(score, 0), 100)

def highlight_suspicious_phrases(text: str) -> str:
    highlighted = text
    for phrase in sorted(SUSPICIOUS_WORDS.keys(), key=len, reverse=True):
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        highlighted = pattern.sub(
            lambda m: f"<mark style='background:#ef4444;color:white;padding:2px 6px;border-radius:4px;font-weight:bold;'>{m.group(0)}</mark>",
            highlighted
        )
    return highlighted

def enhanced_predict_news(text: str, tokenizer, model, url: str = None) -> Dict:
    if not text or not text.strip():
        raise ValueError("Input text is empty.")

    source_label = "Unknown"
    source_score = 50
    is_verified_source = False
    
    if url:
        source_label, source_score, is_verified_source = get_url_credibility(url)
    
    text_source_check = check_source_in_text(text)
    if not url and text_source_check['detected']:
        source_label = text_source_check['source_name']
        source_score = text_source_check['credibility_score']
        is_verified_source = text_source_check['is_reliable']
    
    live_verification = verify_news_online(text)
    
    basic_result = predict_news(text, tokenizer, model)
    
    final_label = basic_result["label"]
    final_confidence = basic_result["confidence"]
    override_reason = None
    verification_method = "ai_only"
    
    if is_verified_source and source_score >= 85:
        final_label = "Real"
        final_confidence = max(0.92, basic_result["confidence"])
        override_reason = f"Verified Source: {source_label} ({source_score}/100)"
        verification_method = "url_verified"
    
    elif live_verification['is_verified_online'] and live_verification['verification_score'] >= 70:
        final_label = "Real"
        final_confidence = live_verification['verification_score'] / 100
        override_reason = f"Live Verified: Found in {live_verification['matches_found']} trusted sources"
        verification_method = "live_verified"
    
    elif text_source_check['is_reliable'] and basic_result["confidence"] < 0.75:
        final_label = "Real"
        final_confidence = text_source_check['credibility_score'] / 100
        override_reason = f"Source Mentioned: {text_source_check['source_name']}"
        verification_method = "text_source"
    
    sentiment = analyze_sentiment(text)
    propaganda = detect_propaganda_techniques(text)
    readability = analyze_readability(text)
    network = analyze_network_patterns(text)
    bias = detect_bias(text)
    
    suspicious = calculate_suspicious_score(basic_result, sentiment, propaganda, readability, network, bias)
    
    if is_verified_source or live_verification['is_verified_online']:
        suspicious = min(suspicious, 20)

    return {
        "label": final_label,
        "confidence": final_confidence,
        "ai_label": basic_result["label"],
        "ai_confidence": basic_result["confidence"],
        "probabilities": {"real": basic_result["prob_real"], "fake": basic_result["prob_fake"]},
        "source_label": source_label,
        "source_score": source_score,
        "is_verified_source": is_verified_source,
        "live_verified": live_verification['is_verified_online'],
        "verification_score": live_verification['verification_score'],
        "online_matches": live_verification['sources'],
        "verification_method": verification_method,
        "source_override": is_verified_source or live_verification['is_verified_online'],
        "override_reason": override_reason,
        "sentiment": sentiment,
        "propaganda_techniques": propaganda,
        "readability": readability,
        "network_analysis": network,
        "bias_analysis": bias,
        "suspicious_score": suspicious,
    }

class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)