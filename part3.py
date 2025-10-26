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

# Expedia Brand Colors
EXPEDIA_BLUE = '#00355F'
EXPEDIA_YELLOW = '#EEC218'
EXPEDIA_PALETTE = [EXPEDIA_BLUE, EXPEDIA_YELLOW, '#4A90E2', '#F4A460', '#87CEEB']

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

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

# ============================================================================
# STEP 2: TEXT CLEANING AND PREPROCESSING
# ============================================================================

def clean_text(text):
    """
    Clean text - removes filler words and normalizes
    """
    if pd.isna(text) or text == '':
        return ''
    
    text = str(text)
    
    # Clean up excessive filler words (but don't remove them from objection analysis)
    text = re.sub(r'\b(um+|uh+|you know|i mean|basically|actually|literally)\b', '', text, flags=re.IGNORECASE)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Convert to lowercase for analysis
    text = text.lower()
    
    # Remove special characters but keep important punctuation
    text = re.sub(r'[^\w\s\.\,\?\!\-\']', '', text)
    
    return text

def extract_fifa_context(text, window=3):
    """
    Extract sentences/context around FIFA or World Cup mentions
    INCREASED CONTEXT WINDOW - now gets 3 sentences before and after
    """
    if not text:
        return ''
    
    sentences = sent_tokenize(text)
    fifa_contexts = []
    seen_indices = set()
    
    for i, sent in enumerate(sentences):
        sent_lower = sent.lower()
        # Search for both FIFA and World Cup
        if any(keyword in sent_lower for keyword in ['fifa', 'world cup', 'worldcup', 'wc 2026', 'world cup 2026']):
            # Get surrounding context - 3 sentences before and after for richer context
            start = max(0, i - window)
            end = min(len(sentences), i + window + 1)
            
            # Avoid duplicate contexts
            if i not in seen_indices:
                context = ' '.join(sentences[start:end])
                fifa_contexts.append(context)
                # Mark all sentences in this context as seen
                for idx in range(start, end):
                    seen_indices.add(idx)
    
    return ' '.join(fifa_contexts)

# ============================================================================
# STEP 3: KEYWORD AND THEME EXTRACTION
# ============================================================================

# Define keywords for themes - UPDATED with better objection terms
THEME_KEYWORDS = {
    'availability': ['availability', 'inventory', 'sold out', 'rooms available', 'capacity', 'supply', 'open', 'close', 'closing', 'full', 'booked'],
    'availability_incentive': ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal', 'promotion', 'package'],
    'rates': ['rate', 'price', 'pricing', 'cost', 'charge', 'fee', 'expensive', 'cheap', 'premium', 'increase', 'decrease'],
    'demand': ['demand', 'booking', 'occupancy', 'sell', 'forecasting', 'projection', 'expect', 'forecast'],
    'strategy': ['strategy', 'plan', 'approach', 'prepare', 'ready', 'tactic', 'planning', 'preparing'],
    'objections': [
        # MEANINGFUL objection phrases - not just "no"
        'concern about', 'worried about', 'issue with', 'problem with', 
        'challenge is', 'difficult because', 'hesitant because', 
        'not comfortable', 'not ready', 'too early', 'too late',
        'already have', 'already working', 'not interested because',
        'prefer to', 'rather not', 'dont think', "don't think",
        'uncertainty', 'unsure about', 'unclear about'
    ],
    'reasoning': ['because', 'reason', 'why', 'since', 'due to', 'as', 'so that', 'in order to', 'given that'],
    'competition': ['competitor', 'competing', 'booking.com', 'airbnb', 'other sites', 'other channels', 'direct booking']
}

def categorize_mentions(text):
    """
    Categorize text by themes with frequency counts
    """
    theme_scores = {}
    text_lower = text.lower()
    
    for theme, keywords in THEME_KEYWORDS.items():
        count = sum(text_lower.count(keyword) for keyword in keywords)
        theme_scores[theme] = count
    
    return theme_scores

def find_keyword_contexts(text, keywords, context_window=200):
    """
    Find contexts around specific keywords - INCREASED WINDOW
    """
    results = []
    
    for keyword in keywords:
        # Use word boundaries for exact matches
        pattern = re.compile(r'\b' + re.escape(keyword) + r'\w*\b', re.IGNORECASE)
        
        for match in pattern.finditer(text):
            start = max(0, match.start() - context_window)
            end = min(len(text), match.end() + context_window)
            context = text[start:end].strip()
            
            # Clean up partial sentences at boundaries
            if start > 0:
                first_period = context.find('. ')
                if first_period > 0 and first_period < 50:
                    context = context[first_period + 2:]
            
            results.append({
                'keyword': keyword,
                'context': context
            })
    
    return results

# ============================================================================
# STEP 4: SENTIMENT ANALYSIS
# ============================================================================

def analyze_sentiment(text):
    """
    Perform sentiment analysis using TextBlob
    """
    if not text:
        return {'polarity': 0, 'subjectivity': 0, 'sentiment': 'neutral'}
    
    blob = TextBlob(str(text))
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
# STEP 5: ANALYSIS PIPELINE
# ============================================================================

def analyze_transcripts(df):
    """
    Main analysis pipeline - FIXED to properly capture market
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
        
        # FIXED: Properly capture market from the dataframe
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        results.append({
            'call_id': row.get('call_id', row.get('Call_ID', idx)),
            'market': market_value,
            'fifa_text_sample': fifa_context[:400],  # Increased sample size
            **themes,
            **sentiment,
            'has_incentive_mention': has_incentive_mention,
            'has_objection': has_objection,
            'has_rate_strategy': has_rate_strategy,
            'has_avail_strategy': has_avail_strategy,
            'fifa_context_length': len(fifa_context)
        })
    
    return pd.DataFrame(results)

def extract_objections(df):
    """
    Extract MEANINGFUL objections with full reasoning - NOT just "no", "can't"
    """
    # Focus on objection PHRASES that include reasoning
    objection_phrases = [
        'concern about', 'concerned about', 'worried about', 'worry about',
        'issue with', 'problem with', 'challenge is', 'challenge with',
        'difficult because', 'difficult to', 'hesitant because', 'hesitant to',
        'not comfortable', 'not ready', 'too early', 'too late',
        'already have', 'already working', 'not interested because',
        'prefer to', 'rather not', 'dont think', "don't think",
        'uncertainty about', 'unsure about', 'unclear about',
        'not sure if', 'not sure about', 'not convinced'
    ]
    
    objections = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Only look at FIFA/World Cup related context
        fifa_context = extract_fifa_context(text, window=3)
        
        if not fifa_context:
            continue
        
        # Get contexts around meaningful objection phrases
        contexts = find_keyword_contexts(fifa_context, objection_phrases, context_window=250)
        
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        for ctx in contexts:
            objections.append({
                'call_id': row.get('call_id', row.get('Call_ID', idx)),
                'market': market_value,
                'objection_phrase': ctx['keyword'],
                'objection_context': ctx['context']
            })
    
    return pd.DataFrame(objections)

def extract_rate_and_availability_strategy(df):
    """
    Extract rate and availability strategies with reasoning
    """
    strategy_data = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Get FIFA/World Cup context with larger window
        fifa_context = extract_fifa_context(text, window=3)
        
        if not fifa_context:
            continue
        
        # Look for rate strategy
        rate_keywords = ['rate', 'price', 'pricing', 'premium', 'increase price', 'charge more']
        rate_contexts = find_keyword_contexts(fifa_context, rate_keywords, context_window=200)
        
        # Look for availability strategy
        avail_keywords = ['availability', 'inventory', 'rooms', 'capacity', 'close', 'open', 'allocation']
        avail_contexts = find_keyword_contexts(fifa_context, avail_keywords, context_window=200)
        
        # Look for reasoning
        reasoning_keywords = ['because', 'reason', 'since', 'due to', 'so that', 'given that']
        reasoning_contexts = find_keyword_contexts(fifa_context, reasoning_keywords, context_window=200)
        
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        if rate_contexts or avail_contexts:
            strategy_data.append({
                'call_id': row.get('call_id', row.get('Call_ID', idx)),
                'market': market_value,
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
    Extract reactions to availability incentive mentions
    """
    incentive_keywords = ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal', 'package']
    
    reactions = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Get FIFA/World Cup context
        fifa_context = extract_fifa_context(text, window=3)
        
        if not fifa_context:
            continue
        
        # Check if incentive is mentioned
        has_incentive = any(keyword in fifa_context for keyword in incentive_keywords)
        
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        if has_incentive:
            # Get full context around incentive mention
            contexts = find_keyword_contexts(fifa_context, incentive_keywords, context_window=250)
            
            for ctx in contexts:
                # Analyze sentiment of the context
                sentiment = analyze_sentiment(ctx['context'])
                
                reactions.append({
                    'call_id': row.get('call_id', row.get('Call_ID', idx)),
                    'market': market_value,
                    'incentive_keyword': ctx['keyword'],
                    'context': ctx['context'],
                    'sentiment': sentiment['sentiment'],
                    'polarity': sentiment['polarity']
                })
    
    return pd.DataFrame(reactions)

# ============================================================================
# STEP 6: VISUALIZATIONS WITH EXPEDIA COLORS
# ============================================================================

def create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df):
    """
    Create publication-ready charts with Expedia branding
    """
    
    # Chart 1: Theme Distribution
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('FIFA World Cup 2026 - Partner Insights Analysis', 
                 fontsize=18, fontweight='bold', color=EXPEDIA_BLUE)
    
    # 1. Theme Mentions
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 
                  'strategy', 'objections', 'reasoning']
    theme_totals = results_df[theme_cols].sum().sort_values(ascending=False)
    
    axes[0, 0].barh(range(len(theme_totals)), theme_totals.values, color=EXPEDIA_BLUE)
    axes[0, 0].set_yticks(range(len(theme_totals)))
    axes[0, 0].set_yticklabels([t.replace('_', ' ').title() for t in theme_totals.index])
    axes[0, 0].set_xlabel('Number of Mentions', fontweight='bold')
    axes[0, 0].set_title('Key Themes in FIFA/World Cup Discussions', 
                        fontweight='bold', pad=15)
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # 2. Sentiment Distribution
    sentiment_counts = results_df['sentiment'].value_counts()
    colors_sentiment = {'positive': EXPEDIA_YELLOW, 'neutral': '#87CEEB', 'negative': '#F08080'}
    pie_colors = [colors_sentiment.get(s, '#999999') for s in sentiment_counts.index]
    
    axes[0, 1].pie(sentiment_counts.values, labels=sentiment_counts.index, 
                   autopct='%1.1f%%', startangle=90, colors=pie_colors,
                   textprops={'fontsize': 11, 'fontweight': 'bold'})
    axes[0, 1].set_title('Overall Sentiment Distribution', fontweight='bold', pad=15)
    
    # 3. Key Discussion Indicators
    flag_data = {
        'Incentive\nDiscussed': results_df['has_incentive_mention'].sum(),
        'Objections\nRaised': results_df['has_objection'].sum(),
        'Rate Strategy\nMentioned': results_df['has_rate_strategy'].sum(),
        'Availability\nStrategy': results_df['has_avail_strategy'].sum()
    }
    
    bars = axes[1, 0].bar(range(len(flag_data)), list(flag_data.values()), 
                          color=[EXPEDIA_BLUE, '#F08080', EXPEDIA_YELLOW, '#4A90E2'])
    axes[1, 0].set_xticks(range(len(flag_data)))
    axes[1, 0].set_xticklabels(list(flag_data.keys()), fontsize=9, ha='center')
    axes[1, 0].set_ylabel('Number of Calls', fontweight='bold')
    axes[1, 0].set_title('Key Discussion Points Frequency', fontweight='bold', pad=15)
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Top Markets
    if 'market' in results_df.columns and results_df['market'].nunique() > 1:
        top_markets = results_df['market'].value_counts().head(10)
        axes[1, 1].barh(range(len(top_markets)), top_markets.values, color=EXPEDIA_YELLOW)
        axes[1, 1].set_yticks(range(len(top_markets)))
        axes[1, 1].set_yticklabels(top_markets.index, fontsize=9)
        axes[1, 1].set_xlabel('Number of Calls', fontweight='bold')
        axes[1, 1].set_title('Top 10 Markets by FIFA Discussion Volume', 
                            fontweight='bold', pad=15)
        axes[1, 1].grid(axis='x', alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Market data unavailable\nor all markets marked as Unknown', 
                       ha='center', va='center', fontsize=11, style='italic')
        axes[1, 1].set_title('Market Distribution', fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig('fifa_worldcup_executive_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Chart 2: Detailed Objections Analysis
    if len(objections_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Partner Objections & Pushbacks Analysis', 
                     fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
        
        # Top objection phrases
        top_objections = objections_df['objection_phrase'].value_counts().head(10)
        axes[0].barh(range(len(top_objections)), top_objections.values, color=EXPEDIA_BLUE)
        axes[0].set_yticks(range(len(top_objections)))
        axes[0].set_yticklabels(top_objections.index, fontsize=9)
        axes[0].set_xlabel('Frequency', fontweight='bold')
        axes[0].set_title('Top 10 Objection Themes', fontweight='bold', pad=15)
        axes[0].grid(axis='x', alpha=0.3)
        
        # Objections by market
        if objections_df['market'].nunique() > 1:
            market_obj = objections_df['market'].value_counts().head(10)
            axes[1].barh(range(len(market_obj)), market_obj.values, color=EXPEDIA_YELLOW)
            axes[1].set_yticks(range(len(market_obj)))
            axes[1].set_yticklabels(market_obj.index, fontsize=9)
            axes[1].set_xlabel('Number of Objections', fontweight='bold')
            axes[1].set_title('Top 10 Markets by Objection Frequency', fontweight='bold', pad=15)
            axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fifa_worldcup_objections_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # Chart 3: Strategy Insights
    if len(strategy_df) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Rate & Availability Strategy Insights', 
                     fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
        
        # Strategy type distribution
        strategy_types = pd.DataFrame({
            'Rate Strategy': [strategy_df['rate_mentions'].sum()],
            'Availability Strategy': [strategy_df['availability_mentions'].sum()],
            'With Reasoning': [strategy_df['reasoning_mentions'].sum()]
        })
        
        strategy_types.T.plot(kind='barh', ax=axes[0], legend=False, color=EXPEDIA_BLUE)
        axes[0].set_xlabel('Total Mentions', fontweight='bold')
        axes[0].set_title('Strategy Discussion Types', fontweight='bold', pad=15)
        axes[0].grid(axis='x', alpha=0.3)
        
        # Top markets by strategy mentions
        if strategy_df['market'].nunique() > 1:
            market_strat = strategy_df.groupby('market').agg({
                'rate_mentions': 'sum',
                'availability_mentions': 'sum'
            }).sum(axis=1).sort_values(ascending=False).head(10)
            
            axes[1].barh(range(len(market_strat)), market_strat.values, color=EXPEDIA_YELLOW)
            axes[1].set_yticks(range(len(market_strat)))
            axes[1].set_yticklabels(market_strat.index, fontsize=9)
            axes[1].set_xlabel('Total Strategy Mentions', fontweight='bold')
            axes[1].set_title('Top 10 Markets by Strategy Discussion', fontweight='bold', pad=15)
            axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fifa_worldcup_strategy_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

# ============================================================================
# EXAMPLE USAGE - COMPLETE WORKFLOW
# ============================================================================

"""
# Load your data
df = pd.read_csv('your_fifa_data.csv')

# Make sure column names are correct - check what they actually are:
print("Available columns:", df.columns.tolist())

# STEP 1: Parse and clean text
print("=== CLEANING DATA ===")
df['parsed_text'] = df['transcript'].apply(parse_transcript_json)
df['clean_text'] = df['parsed_text'].apply(clean_text)

print(f"Total rows: {len(df)}")
print(f"Non-empty transcripts: {(df['clean_text'].str.len() > 0).sum()}")
print(f"Average text length: {df['clean_text'].str.len().mean():.0f} characters")

# STEP 2: Run main analysis
print("\n=== RUNNING ANALYSIS ===")
results_df = analyze_transcripts(df)
print(f"Calls with FIFA/World Cup mentions: {len(results_df)}")

# STEP 3: Extract insights
print("\n=== EXTRACTING INSIGHTS ===")
objections_df = extract_objections(df)
strategy_df = extract_rate_and_availability_strategy(df)
incentive_df = extract_incentive_reactions(df)

print(f"Objection mentions: {len(objections_df)}")
print(f"Strategy discussions: {len(strategy_df)}")
print(f"Incentive reactions: {len(incentive_df)}")

# STEP 4: Create visualizations
print("\n=== CREATING VISUALIZATIONS ===")
create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df)

# STEP 5: Export results
print("\n=== EXPORTING RESULTS ===")
results_df.to_csv('fifa_worldcup_analysis_results.csv', index=False)
objections_df.to_csv('partner_objections_pushbacks.csv', index=False)
strategy_df.to_csv('rate_availability_strategies.csv', index=False)
incentive_df.to_csv('availability_incentive_reactions.csv', index=False)

# STEP 6: Generate Executive Summary
print("\n" + "="*80)
print("FIFA WORLD CUP 2026 - PARTNER INSIGHTS ANALYSIS")
print("Prepared by Insights Team")
print("="*80)

print(f"\n📊 DATASET OVERVIEW")
print(f"   • Total calls in dataset: {len(df):,}")
print(f"   • Calls with FIFA/World Cup mentions: {len(results_df):,}")
print(f"   • Coverage: {len(results_df)/len(df)*100:.1f}% of calls")

print(f"\n🎯 KEY THEMES (Total Mentions)")
theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 
              'strategy', 'objections', 'reasoning']
theme_summary = results_df[theme_cols].sum().sort_values(ascending=False)
for theme, count in theme_summary.items():
    print(f"   • {theme.replace('_', ' ').title()}: {int(count)}")

print(f"\n😊 SENTIMENT ANALYSIS")
sentiment_pct = results_df['sentiment'].value_counts(normalize=True) * 100
for sentiment, pct in sentiment_pct.items():
    print(f"   • {sentiment.title()}: {pct:.1f}%")

print(f"\n🚫 OBJECTIONS & PUSHBACKS")
if len(objections_df) > 0:
    print(f"   • Total objection instances: {len(objections_df)}")
    print(f"   • Calls with objections: {objections_df['call_id'].nunique()}")
    print(f"   • Top objection themes:")
    top_obj = objections_df['objection_phrase'].value_counts().head(5)
    for phrase, count in top_obj.items():
        print(f"     - '{phrase}': {count} mentions")
else:
    print("   • No objections detected (check if data has objection language)")

print(f"\n💰 AVAILABILITY INCENTIVE INSIGHTS")
if len(incentive_df) > 0:
    print(f"   • Calls where incentive discussed: {len(incentive_df)}")
    incentive_sentiment = incentive_df['sentiment'].value_counts()
    for sentiment, count in incentive_sentiment.items():
        pct = count / len(incentive_df) * 100
        print(f"   • {sentiment.title()} reactions: {count} ({pct:.1f}%)")
    print(f"   • Average sentiment: {incentive_df['polarity'].mean():.2f} (-1 to +1)")
else:
    print("   • No availability incentive discussions detected")

print(f"\n📈 STRATEGY DISCUSSIONS")
if len(strategy_df) > 0:
    print(f"   • Calls with strategy mentions: {len(strategy_df)}")
    print(f"   • Rate strategy mentions: {strategy_df['rate_mentions'].sum()}")
    print(f"   • Availability strategy mentions: {strategy_df['availability_mentions'].sum()}")
    print(f"   • Discussions with reasoning: {strategy_df['reasoning_mentions'].sum()}")
else:
    print("   • No explicit strategy discussions detected")

print(f"\n📍 MARKET INSIGHTS")
if 'market' in results_df.columns:
    total_markets = results_df['market'].nunique()
    print(f"   • Total markets represented: {total_markets}")
    if total_markets > 1:
        print(f"   • Top 5 markets by discussion volume:")
        top_markets = results_df['market'].value_counts().head(5)
        for market, count in top_markets.items():
            print(f"     - {market}: {count} calls
"""