import pandas as pd
import json
import re
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data (run once)
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('averaged_perceptron_tagger')

# ============================================================================
# STEP 1: DATA LOADING AND PARSING
# ============================================================================

def parse_transcript_json(transcript_text):
    """
    Parse the transcript and extract clean text
    Handles both JSON format and plain text format
    """
    if pd.isna(transcript_text) or transcript_text == '':
        return ''
    
    # Convert to string if not already
    transcript_text = str(transcript_text)
    
    try:
        # Try to parse as JSON first
        transcript_items = json.loads(transcript_text)
        
        # If it's a list of dictionaries with 'text' field
        if isinstance(transcript_items, list):
            full_text = []
            for item in transcript_items:
                if isinstance(item, dict) and 'text' in item:
                    text = item['text'].strip()
                    full_text.append(text)
            
            if full_text:
                return ' '.join(full_text)
        
        # If JSON parsing worked but structure is different, return as is
        return transcript_text
    
    except (json.JSONDecodeError, TypeError):
        # Not JSON, it's already plain text - return as is
        return transcript_text

# Load your data
# df = pd.read_csv('fifa_transcripts.csv')  # or from SQL
# Example: assuming you have columns: call_id, market, transcript, call_date

# Parse all transcripts
# df['clean_text'] = df['transcript'].apply(parse_transcript_json)

# ============================================================================
# STEP 2: TEXT CLEANING AND PREPROCESSING
# ============================================================================

def clean_text(text):
    """
    Additional text cleaning - removes filler words and normalizes text
    """
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text)
    
    # Clean up excessive filler words
    text = re.sub(r'\b(um|uh|like|you know|i mean)\b', '', text, flags=re.IGNORECASE)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Convert to lowercase for analysis
    text = text.lower()
    
    # Remove special characters but keep important punctuation
    text = re.sub(r'[^\w\s\.\,\?\!\-\']', '', text)
    
    return text

def extract_fifa_context(text, window=100):
    """
    Extract sentences/context around FIFA mentions
    """
    sentences = sent_tokenize(text)
    fifa_contexts = []
    
    for i, sent in enumerate(sentences):
        if 'fifa' in sent.lower() or 'world cup' in sent.lower():
            # Get surrounding context (previous and next sentence)
            start = max(0, i-1)
            end = min(len(sentences), i+2)
            context = ' '.join(sentences[start:end])
            fifa_contexts.append(context)
    
    return ' '.join(fifa_contexts)

# ============================================================================
# STEP 3: KEYWORD AND THEME EXTRACTION
# ============================================================================

def extract_themes(df_column):
    """
    Extract key themes using TF-IDF
    """
    # Define custom stopwords
    stop_words = set(stopwords.words('english'))
    custom_stops = {'um', 'uh', 'like', 'yeah', 'okay', 'actually', 'basically'}
    stop_words.update(custom_stops)
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(
        max_features=50,
        ngram_range=(1, 3),  # Unigrams to trigrams
        stop_words=list(stop_words),
        min_df=2
    )
    
    tfidf_matrix = tfidf.fit_transform(df_column)
    feature_names = tfidf.get_feature_names_out()
    
    return feature_names, tfidf_matrix

def find_keyword_contexts(text, keywords, context_window=50):
    """
    Find contexts around specific keywords
    """
    results = []
    words = text.split()
    
    for keyword in keywords:
        pattern = re.compile(r'\b' + re.escape(keyword) + r'\b', re.IGNORECASE)
        for match in pattern.finditer(text):
            start = max(0, match.start() - context_window)
            end = min(len(text), match.end() + context_window)
            context = text[start:end].strip()
            results.append({
                'keyword': keyword,
                'context': context
            })
    
    return results

# Define keywords for your themes
THEME_KEYWORDS = {
    'availability': ['availability', 'inventory', 'sold out', 'rooms available', 'capacity', 'supply'],
    'rates': ['rate', 'price', 'pricing', 'cost', 'charge', 'fee', 'expensive', 'cheap'],
    'demand': ['demand', 'booking', 'occupancy', 'sell', 'forecasting', 'projection'],
    'strategy': ['strategy', 'plan', 'approach', 'prepare', 'ready', 'tactic'],
    'objections': ['concern', 'worried', 'issue', 'problem', 'challenge', 'difficult', 'objection'],
    'competition': ['competitor', 'competing', 'booking.com', 'airbnb', 'other sites']
}

def categorize_mentions(text):
    """
    Categorize text by themes
    """
    theme_scores = {}
    text_lower = text.lower()
    
    for theme, keywords in THEME_KEYWORDS.items():
        count = sum(text_lower.count(keyword) for keyword in keywords)
        theme_scores[theme] = count
    
    return theme_scores

# ============================================================================
# STEP 4: SENTIMENT ANALYSIS
# ============================================================================

def analyze_sentiment(text):
    """
    Perform sentiment analysis using TextBlob
    """
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity  # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1
    
    # Categorize sentiment
    if polarity > 0.1:
        sentiment = 'positive'
    elif polarity < -0.1:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'
    
    return {
        'polarity': polarity,
        'subjectivity': subjectivity,
        'sentiment': sentiment
    }

# ============================================================================
# STEP 5: TOPIC MODELING (LDA)
# ============================================================================

def perform_topic_modeling(texts, n_topics=5):
    """
    Perform LDA topic modeling
    """
    # Prepare data
    stop_words = set(stopwords.words('english'))
    
    vectorizer = CountVectorizer(
        max_features=1000,
        stop_words=list(stop_words),
        min_df=2,
        max_df=0.8
    )
    
    doc_term_matrix = vectorizer.fit_transform(texts)
    
    # LDA Model
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20
    )
    
    lda.fit(doc_term_matrix)
    
    # Get top words for each topic
    feature_names = vectorizer.get_feature_names_out()
    topics = []
    
    for topic_idx, topic in enumerate(lda.components_):
        top_words_idx = topic.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_words_idx]
        topics.append({
            'topic_id': topic_idx,
            'top_words': top_words
        })
    
    return topics, lda, vectorizer

# ============================================================================
# STEP 6: ANALYSIS PIPELINE
# ============================================================================

def analyze_transcripts(df):
    """
    Main analysis pipeline
    """
    results = []
    
    for idx, row in df.iterrows():
        # Get clean text
        text = row['clean_text']
        
        # Extract FIFA-specific context
        fifa_context = extract_fifa_context(text)
        
        # Categorize by themes
        themes = categorize_mentions(fifa_context)
        
        # Sentiment analysis
        sentiment = analyze_sentiment(fifa_context)
        
        # Find keyword contexts for detailed analysis
        keyword_contexts = find_keyword_contexts(
            fifa_context, 
            ['availability', 'rate', 'demand', 'strategy', 'concern']
        )
        
        results.append({
            'call_id': row.get('call_id', idx),
            'market': row.get('market', 'unknown'),
            'fifa_text': fifa_context[:500],  # First 500 chars for reference
            **themes,
            **sentiment,
            'keyword_mentions': len(keyword_contexts)
        })
    
    return pd.DataFrame(results)

# ============================================================================
# STEP 7: VISUALIZATION
# ============================================================================

def visualize_insights(results_df):
    """
    Create visualizations
    """
    # Theme distribution
    theme_cols = ['availability', 'rates', 'demand', 'strategy', 'objections', 'competition']
    theme_totals = results_df[theme_cols].sum().sort_values(ascending=False)
    
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    theme_totals.plot(kind='bar', color='skyblue')
    plt.title('Theme Mentions Across All Calls')
    plt.xlabel('Theme')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45)
    
    # Sentiment distribution
    plt.subplot(1, 2, 2)
    sentiment_counts = results_df['sentiment'].value_counts()
    plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('Overall Sentiment Distribution')
    
    plt.tight_layout()
    plt.show()
    
    # Market-level analysis
    if 'market' in results_df.columns:
        market_themes = results_df.groupby('market')[theme_cols].sum()
        
        plt.figure(figsize=(12, 6))
        market_themes.plot(kind='bar', stacked=True)
        plt.title('Theme Distribution by Market')
        plt.xlabel('Market')
        plt.ylabel('Frequency')
        plt.legend(title='Theme', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()

# ============================================================================
# STEP 8: EXTRACT ACTIONABLE INSIGHTS
# ============================================================================

def extract_objections(df):
    """
    Extract specific objection quotes
    """
    objection_keywords = ['concern', 'worried', 'issue', 'problem', 'challenge', 'difficult', 
                          'cannot', "can't", "won't", 'unsure']
    
    objections = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        contexts = find_keyword_contexts(text, objection_keywords, context_window=100)
        
        for ctx in contexts:
            objections.append({
                'call_id': row.get('call_id', idx),
                'market': row.get('market', 'unknown'),
                'objection_text': ctx['context'],
                'keyword': ctx['keyword']
            })
    
    return pd.DataFrame(objections)

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

"""
# Load your data
df = pd.read_csv('your_fifa_data.csv')

# CORRECTED APPROACH - Simple two-step cleaning:
# Step 1: Parse/extract text (handles JSON if present, otherwise keeps as is)
df['parsed_text'] = df['transcript'].apply(parse_transcript_json)

# Step 2: Clean the text (remove fillers, normalize)
df['clean_text'] = df['parsed_text'].apply(clean_text)

# Check if it worked
print(df['clean_text'].head())
print(f"\nAverage text length: {df['clean_text'].str.len().mean():.0f} characters")

# Run analysis
results_df = analyze_transcripts(df)

# Topic modeling
topics, lda_model, vectorizer = perform_topic_modeling(df['clean_text'].tolist(), n_topics=5)
print("Discovered Topics:")
for topic in topics:
    print(f"Topic {topic['topic_id']}: {', '.join(topic['top_words'][:5])}")

# Extract objections
objections_df = extract_objections(df)
print(f"\nFound {len(objections_df)} objection mentions")

# Visualize
visualize_insights(results_df)

# Export results
results_df.to_csv('fifa_analysis_results.csv', index=False)
objections_df.to_csv('partner_objections.csv', index=False)

# Summary statistics
print("\n=== SUMMARY ===")
print(f"Total calls analyzed: {len(results_df)}")
print(f"\nTheme frequencies:")
theme_cols = ['availability', 'rates', 'demand', 'strategy', 'objections', 'competition']
print(results_df[theme_cols].sum().sort_values(ascending=False))
print(f"\nSentiment breakdown:")
print(results_df['sentiment'].value_counts())
"""