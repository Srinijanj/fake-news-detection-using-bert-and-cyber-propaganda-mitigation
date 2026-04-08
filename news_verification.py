import requests
from bs4 import BeautifulSoup

NEWS_SOURCES = [
    "https://news.google.com/search?q=",
    "https://www.bbc.com/search?q=",
    "https://www.reuters.com/site-search/?query=",
]

def search_news_sources(query):
    results = []

    for source in NEWS_SOURCES:
        try:
            url = source + query.replace(" ", "+")
            response = requests.get(url, timeout=10)

            soup = BeautifulSoup(response.text, "html.parser")

            links = soup.find_all("a")

            for link in links[:5]:
                text = link.get_text().strip()

                if len(text) > 30:
                    results.append({
                        "title": text,
                        "source": source.split("/")[2],
                    })

        except Exception:
            continue

    return results


def verify_news(query):
    articles = search_news_sources(query)

    if len(articles) > 3:
        return {
            "verified": True,
            "matches": articles[:5]
        }
    else:
        return {
            "verified": False,
            "matches": articles
        }