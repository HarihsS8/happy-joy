import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
import nltk

# Setup
nltk.download('vader_lexicon', quiet=True)

class NLPToolkit:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_md")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vader = SentimentIntensityAnalyzer()

    def analyze(self, text):
        doc = self.nlp(text)
        entities = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        
        scores = self.vader.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            label = "POSITIVE"
        elif compound <= -0.05:
            label = "NEGATIVE"
        else:
            label = "NEUTRAL"

        return {
            "text": text,
            "entities": entities,
            "sentiment": {"label": label, "score": compound},
            "embedding_snippet": self.embedder.encode(text)[:5] # Showing first 5 dimensions
        }

# --- EXAMPLES ---
processor = NLPToolkit()

examples = [
]

for ex in examples:
    res = processor.analyze(ex)
    print(f"\nTEXT: {res['text']}")
    print(f"  - Sentiment: {res['sentiment']['label']} ({res['sentiment']['score']})")
    print(f"  - Entities:  {res['entities']}")
    print(f"  - Vector:    {res['embedding_snippet']}...")