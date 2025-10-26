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
    Extract sentences/context around FIFA or World Cup mentions
    """
    sentences = sent_tokenize(text)
    fifa_contexts = []
    
    for i, sent in enumerate(sentences):
        sent_lower = sent.lower()
        # Search for both FIFA and World Cup
        if 'fifa' in sent_lower or 'world cup' in sent_lower or 'worldcup' in sent_lower:
            # Get surrounding context (previous and next sentence for better context)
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

# Define keywords for your themes - UPDATED for availability incentive focus
THEME_KEYWORDS = {
    'availability': ['availability', 'inventory', 'sold out', 'rooms available', 'capacity', 'supply', 'open', 'close', 'closing'],
    'availability_incentive': ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal', 'promotion'],
    'rates': ['rate', 'price', 'pricing', 'cost', 'charge', 'fee', 'expensive', 'cheap', 'premium'],
    'demand': ['demand', 'booking', 'occupancy', 'sell', 'forecasting', 'projection', 'expect'],
    'strategy': ['strategy', 'plan', 'approach', 'prepare', 'ready', 'tactic', 'planning'],
    'objections': ['concern', 'worried', 'issue', 'problem', 'challenge', 'difficult', 'objection', 'hesitant', 'unsure', 'not sure', 'dont want', "don't want", 'cant', "can't", 'wont', "won't", 'reluctant', 'pushback'],
    'reasoning': ['because', 'reason', 'why', 'since', 'due to', 'as', 'so that', 'in order to'],
    'competition': ['competitor', 'competing', 'booking.com', 'airbnb', 'other sites', 'other channels']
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
    Main analysis pipeline - UPDATED for availability incentive focus
    """
    results = []
    
    for idx, row in df.iterrows():
        # Get clean text
        text = row['clean_text']
        
        # Extract FIFA/World Cup-specific context
        fifa_context = extract_fifa_context(text)
        
        if not fifa_context:  # Skip if no FIFA/World Cup mentions
            continue
        
        # Categorize by themes
        themes = categorize_mentions(fifa_context)
        
        # Sentiment analysis on FIFA/World Cup context
        sentiment = analyze_sentiment(fifa_context)
        
        # Check for specific key topics
        has_incentive_mention = any(word in fifa_context for word in ['incentive', 'discount', 'compensation', 'exclusive', 'offer'])
        has_objection = themes.get('objections', 0) > 0
        has_rate_strategy = themes.get('rates', 0) > 0
        has_avail_strategy = themes.get('availability', 0) > 0
        
        results.append({
            'call_id': row.get('call_id', idx),
            'market': row.get('market', 'unknown'),
            'fifa_text_sample': fifa_context[:300],  # First 300 chars for reference
            **themes,
            **sentiment,
            'has_incentive_mention': has_incentive_mention,
            'has_objection': has_objection,
            'has_rate_strategy': has_rate_strategy,
            'has_avail_strategy': has_avail_strategy,
            'fifa_context_length': len(fifa_context)
        })
    
    return pd.DataFrame(results)

# ============================================================================
# STEP 7: VISUALIZATION
# ============================================================================

def visualize_insights(results_df):
    """
    Create visualizations - UPDATED for availability incentive analysis
    """
    # Theme distribution
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 'strategy', 'objections', 'reasoning', 'competition']
    theme_totals = results_df[theme_cols].sum().sort_values(ascending=False)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Theme mentions
    theme_totals.plot(kind='bar', color='skyblue', ax=axes[0, 0])
    axes[0, 0].set_title('Theme Mentions Across All Calls', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Theme')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Sentiment distribution
    sentiment_counts = results_df['sentiment'].value_counts()
    axes[0, 1].pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%', startangle=90, colors=['#90EE90', '#FFB6C1', '#87CEEB'])
    axes[0, 1].set_title('Overall Sentiment Distribution', fontsize=14, fontweight='bold')
    
    # Plot 3: Key flags distribution
    flag_data = {
        'Incentive Mentioned': results_df['has_incentive_mention'].sum(),
        'Has Objections': results_df['has_objection'].sum(),
        'Rate Strategy': results_df['has_rate_strategy'].sum(),
        'Avail Strategy': results_df['has_avail_strategy'].sum()
    }
    axes[1, 0].bar(flag_data.keys(), flag_data.values(), color=['#FFA07A', '#F08080', '#20B2AA', '#87CEEB'])
    axes[1, 0].set_title('Key Discussion Points', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Calls')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Plot 4: Market comparison (if market column exists)
    if 'market' in results_df.columns and results_df['market'].nunique() > 1:
        market_objections = results_df.groupby('market')['objections'].sum().sort_values(ascending=False).head(10)
        market_objections.plot(kind='barh', color='coral', ax=axes[1, 1])
        axes[1, 1].set_title('Top 10 Markets by Objection Count', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Objection Mentions')
    else:
        axes[1, 1].text(0.5, 0.5, 'Market data not available', ha='center', va='center', fontsize=12)
        axes[1, 1].set_title('Market Analysis', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Additional: Market-level theme analysis
    if 'market' in results_df.columns and results_df['market'].nunique() > 1:
        market_themes = results_df.groupby('market')[theme_cols].sum()
        top_markets = market_themes.sum(axis=1).sort_values(ascending=False).head(10).index
        
        plt.figure(figsize=(14, 8))
        market_themes.loc[top_markets].plot(kind='bar', stacked=True, colormap='tab10')
        plt.title('Theme Distribution by Top 10 Markets', fontsize=14, fontweight='bold')
        plt.xlabel('Market')
        plt.ylabel('Frequency')
        plt.legend(title='Theme', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

# ============================================================================
# STEP 8: EXTRACT ACTIONABLE INSIGHTS
# ============================================================================

def extract_objections(df):
    """
    Extract specific objection and pushback quotes related to availability incentive
    """
    objection_keywords = ['concern', 'worried', 'issue', 'problem', 'challenge', 'difficult', 
                          'cannot', "can't", "won't", 'unsure', 'hesitant', 'reluctant', 
                          'pushback', 'not interested', 'dont want', "don't want", 
                          'not sure', 'disagree', 'no']
    
    objections = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Only look at FIFA/World Cup related context
        fifa_context = extract_fifa_context(text, window=150)
        
        if not fifa_context:
            continue
        
        contexts = find_keyword_contexts(fifa_context, objection_keywords, context_window=150)
        
        for ctx in contexts:
            objections.append({
                'call_id': row.get('call_id', idx),
                'market': row.get('market', 'unknown'),
                'objection_text': ctx['context'],
                'keyword': ctx['keyword']
            })
    
    return pd.DataFrame(objections)


def extract_rate_and_availability_strategy(df):
    """
    Extract specific mentions of rate and availability strategies with reasoning
    """
    strategy_data = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Get FIFA/World Cup context
        fifa_context = extract_fifa_context(text, window=200)
        
        if not fifa_context:
            continue
        
        # Look for rate strategy
        rate_keywords = ['rate', 'price', 'pricing']
        rate_contexts = find_keyword_contexts(fifa_context, rate_keywords, context_window=150)
        
        # Look for availability strategy
        avail_keywords = ['availability', 'inventory', 'rooms', 'capacity', 'close', 'open']
        avail_contexts = find_keyword_contexts(fifa_context, avail_keywords, context_window=150)
        
        # Look for reasoning
        reasoning_keywords = ['because', 'reason', 'since', 'due to', 'so that']
        reasoning_contexts = find_keyword_contexts(fifa_context, reasoning_keywords, context_window=150)
        
        if rate_contexts or avail_contexts:
            strategy_data.append({
                'call_id': row.get('call_id', idx),
                'market': row.get('market', 'unknown'),
                'rate_mentions': len(rate_contexts),
                'availability_mentions': len(avail_contexts),
                'reasoning_mentions': len(reasoning_contexts),
                'sample_rate_context': rate_contexts[0]['context'] if rate_contexts else '',
                'sample_avail_context': avail_contexts[0]['context'] if avail_contexts else '',
                'sample_reasoning': reasoning_contexts[0]['context'] if reasoning_contexts else ''
            })
    
    return pd.DataFrame(strategy_data)


def extract_incentive_reactions(df):
    """
    Specifically extract reactions to availability incentive mentions
    """
    incentive_keywords = ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal']
    
    reactions = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Get FIFA/World Cup context
        fifa_context = extract_fifa_context(text, window=200)
        
        if not fifa_context:
            continue
        
        # Check if incentive is mentioned
        has_incentive = any(keyword in fifa_context for keyword in incentive_keywords)
        
        if has_incentive:
            # Get full context around incentive mention
            contexts = find_keyword_contexts(fifa_context, incentive_keywords, context_window=200)
            
            for ctx in contexts:
                # Analyze sentiment of the context
                sentiment = analyze_sentiment(ctx['context'])
                
                reactions.append({
                    'call_id': row.get('call_id', idx),
                    'market': row.get('market', 'unknown'),
                    'incentive_keyword': ctx['keyword'],
                    'context': ctx['context'],
                    'sentiment': sentiment['sentiment'],
                    'polarity': sentiment['polarity']
                })
    
    return pd.DataFrame(reactions)

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

"""
# ============================================================================
# COMPLETE ANALYSIS WORKFLOW - UPDATED FOR AVAILABILITY INCENTIVE FOCUS
# ============================================================================

# Load your data
df = pd.read_csv('your_fifa_data.csv')

# STEP 1: Parse and clean text
df['parsed_text'] = df['transcript'].apply(parse_transcript_json)
df['clean_text'] = df['parsed_text'].apply(clean_text)

# Verify cleaning worked
print("=== DATA CLEANING CHECK ===")
print(f"Total rows: {len(df)}")
print(f"Non-empty transcripts: {(df['clean_text'].str.len() > 0).sum()}")
print(f"Average text length: {df['clean_text'].str.len().mean():.0f} characters\n")

# STEP 2: Run main analysis
print("=== RUNNING MAIN ANALYSIS ===")
results_df = analyze_transcripts(df)
print(f"Calls with FIFA/World Cup mentions: {len(results_df)}")

# STEP 3: Extract specific insights for stakeholder needs

# 3a. Extract objections and pushbacks
print("\n=== EXTRACTING OBJECTIONS ===")
objections_df = extract_objections(df)
print(f"Total objection mentions found: {len(objections_df)}")
if len(objections_df) > 0:
    print("\nSample objections:")
    print(objections_df[['market', 'keyword', 'objection_text']].head(3))

# 3b. Extract rate and availability strategies with reasoning
print("\n=== EXTRACTING RATE & AVAILABILITY STRATEGIES ===")
strategy_df = extract_rate_and_availability_strategy(df)
print(f"Calls with strategy mentions: {len(strategy_df)}")
if len(strategy_df) > 0:
    print("\nStrategy summary:")
    print(strategy_df[['market', 'rate_mentions', 'availability_mentions', 'reasoning_mentions']].describe())

# 3c. Extract reactions to availability incentive (if pitched)
print("\n=== EXTRACTING INCENTIVE REACTIONS ===")
incentive_df = extract_incentive_reactions(df)
print(f"Calls where incentive was mentioned: {len(incentive_df)}")
if len(incentive_df) > 0:
    print("\nIncentive sentiment breakdown:")
    print(incentive_df['sentiment'].value_counts())
    print("\nSample incentive contexts:")
    print(incentive_df[['market', 'sentiment', 'context']].head(2))

# STEP 4: Topic modeling for discovering hidden themes
print("\n=== TOPIC MODELING ===")
if len(results_df) > 5:  # Need at least a few documents
    topics, lda_model, vectorizer = perform_topic_modeling(
        results_df['fifa_text_sample'].tolist(), 
        n_topics=min(5, len(results_df)//2)
    )
    print("Discovered Topics:")
    for topic in topics:
        print(f"  Topic {topic['topic_id']}: {', '.join(topic['top_words'][:5])}")

# STEP 5: Visualizations
print("\n=== GENERATING VISUALIZATIONS ===")
visualize_insights(results_df)

# STEP 6: Export all results
print("\n=== EXPORTING RESULTS ===")
results_df.to_csv('fifa_worldcup_analysis_results.csv', index=False)
objections_df.to_csv('partner_objections_pushbacks.csv', index=False)
strategy_df.to_csv('rate_availability_strategies.csv', index=False)
incentive_df.to_csv('availability_incentive_reactions.csv', index=False)
print("✓ All results exported")

# STEP 7: Generate summary for stakeholder
print("\n" + "="*70)
print("EXECUTIVE SUMMARY FOR STAKEHOLDER")
print("="*70)

print(f"\n📊 OVERALL STATISTICS")
print(f"   • Total calls analyzed: {len(df)}")
print(f"   • Calls with FIFA/World Cup mentions: {len(results_df)}")
print(f"   • Calls with objections/pushbacks: {objections_df['call_id'].nunique() if len(objections_df) > 0 else 0}")
print(f"   • Calls where incentive was mentioned: {len(incentive_df)}")
print(f"   • Calls with rate strategy: {results_df['has_rate_strategy'].sum()}")
print(f"   • Calls with availability strategy: {results_df['has_avail_strategy'].sum()}")

print(f"\n🎯 KEY THEMES (Total Mentions)")
theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 'strategy', 'objections', 'reasoning']
theme_summary = results_df[theme_cols].sum().sort_values(ascending=False)
for theme, count in theme_summary.items():
    print(f"   • {theme.replace('_', ' ').title()}: {int(count)}")

print(f"\n😊 SENTIMENT BREAKDOWN")
if len(results_df) > 0:
    sentiment_pct = results_df['sentiment'].value_counts(normalize=True) * 100
    for sentiment, pct in sentiment_pct.items():
        print(f"   • {sentiment.title()}: {pct:.1f}%")

print(f"\n🚫 TOP OBJECTIONS")
if len(objections_df) > 0:
    top_objection_keywords = objections_df['keyword'].value_counts().head(5)
    for keyword, count in top_objection_keywords.items():
        print(f"   • '{keyword}': {count} mentions")

print(f"\n💰 AVAILABILITY INCENTIVE FEEDBACK")
if len(incentive_df) > 0:
    incentive_sentiment = incentive_df['sentiment'].value_counts()
    for sentiment, count in incentive_sentiment.items():
        print(f"   • {sentiment.title()} reactions: {count}")
    print(f"   • Average sentiment polarity: {incentive_df['polarity'].mean():.2f} (-1 to +1)")
else:
    print("   • No availability incentive mentions found in transcripts")

print(f"\n📍 TOP MARKETS (by FIFA/World Cup discussion)")
if 'market' in results_df.columns and len(results_df) > 0:
    top_markets = results_df['market'].value_counts().head(5)
    for market, count in top_markets.items():
        print(f"   • {market}: {count} calls")

print("\n" + "="*70)
print("Analysis complete! Check the exported CSV files for detailed data.")
print("="*70)
"""