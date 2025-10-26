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
            print(f"     - {market}: {count} calls")
    else:
        print(f"   ⚠️  WARNING: All markets showing as 'Unknown' - check source data column names")

print("\n" + "="*80)
print("✅ Analysis complete! Generated outputs:")
print("   • fifa_worldcup_executive_summary.png")
print("   • fifa_worldcup_objections_analysis.png")
print("   • fifa_worldcup_strategy_analysis.png")
print("   • 4 CSV files with detailed data")
print("="*80)
"""

# ============================================================================
# ADDITIONAL HELPER FUNCTIONS FOR DOCUMENT CREATION
# ============================================================================

def generate_top_objection_quotes(objections_df, n=10):
    """
    Generate a formatted table of top objection quotes for the report
    """
    if len(objections_df) == 0:
        return "No objections detected in the dataset."
    
    # Group by objection phrase and get sample contexts
    top_objections = objections_df.groupby('objection_phrase').agg({
        'objection_context': 'first',
        'call_id': 'count'
    }).rename(columns={'call_id': 'frequency'}).sort_values('frequency', ascending=False).head(n)
    
    output = []
    output.append("\n" + "="*80)
    output.append("TOP PARTNER OBJECTIONS & CONCERNS")
    output.append("="*80 + "\n")
    
    for i, (phrase, row) in enumerate(top_objections.iterrows(), 1):
        output.append(f"{i}. OBJECTION THEME: '{phrase}'")
        output.append(f"   Frequency: {row['frequency']} mentions")
        output.append(f"   Sample context: \"{row['objection_context'][:300]}...\"")
        output.append("")
    
    return "\n".join(output)

def generate_strategy_summary(strategy_df):
    """
    Generate formatted strategy insights for the report
    """
    if len(strategy_df) == 0:
        return "No strategy discussions detected in the dataset."
    
    output = []
    output.append("\n" + "="*80)
    output.append("RATE & AVAILABILITY STRATEGY INSIGHTS")
    output.append("="*80 + "\n")
    
    output.append(f"Total calls with strategy discussions: {len(strategy_df)}\n")
    
    # Rate strategy examples
    rate_examples = strategy_df[strategy_df['sample_rate_context'] != ''].head(3)
    if len(rate_examples) > 0:
        output.append("RATE STRATEGY EXAMPLES:")
        for i, row in enumerate(rate_examples.iterrows(), 1):
            idx, data = row
            output.append(f"\n{i}. Market: {data['market']}")
            output.append(f"   Context: \"{data['sample_rate_context'][:250]}...\"")
    
    # Availability strategy examples
    output.append("\n")
    avail_examples = strategy_df[strategy_df['sample_avail_context'] != ''].head(3)
    if len(avail_examples) > 0:
        output.append("AVAILABILITY STRATEGY EXAMPLES:")
        for i, row in enumerate(avail_examples.iterrows(), 1):
            idx, data = row
            output.append(f"\n{i}. Market: {data['market']}")
            output.append(f"   Context: \"{data['sample_avail_context'][:250]}...\"")
    
    return "\n".join(output)

def generate_incentive_summary(incentive_df):
    """
    Generate formatted incentive reaction insights
    """
    if len(incentive_df) == 0:
        return "No availability incentive discussions detected in the dataset."
    
    output = []
    output.append("\n" + "="*80)
    output.append("AVAILABILITY INCENTIVE REACTIONS")
    output.append("="*80 + "\n")
    
    # Sentiment breakdown
    sentiment_counts = incentive_df['sentiment'].value_counts()
    output.append(f"Total incentive discussions: {len(incentive_df)}")
    output.append(f"\nSentiment Distribution:")
    for sentiment, count in sentiment_counts.items():
        pct = count / len(incentive_df) * 100
        output.append(f"  • {sentiment.title()}: {count} ({pct:.1f}%)")
    
    output.append(f"\nAverage sentiment polarity: {incentive_df['polarity'].mean():.2f}")
    
    # Examples by sentiment
    output.append("\n\nPOSITIVE REACTIONS:")
    positive_samples = incentive_df[incentive_df['sentiment'] == 'positive'].head(2)
    for i, row in enumerate(positive_samples.iterrows(), 1):
        idx, data = row
        output.append(f"\n{i}. Market: {data['market']}")
        output.append(f"   Context: \"{data['context'][:200]}...\"")
    
    output.append("\n\nNEGATIVE REACTIONS:")
    negative_samples = incentive_df[incentive_df['sentiment'] == 'negative'].head(2)
    for i, row in enumerate(negative_samples.iterrows(), 1):
        idx, data = row
        output.append(f"\n{i}. Market: {data['market']}")
        output.append(f"   Context: \"{data['context'][:200]}...\"")
    
    return "\n".join(output)

def create_market_comparison_chart(results_df):
    """
    Create a market comparison visualization
    """
    if 'market' not in results_df.columns or results_df['market'].nunique() <= 1:
        print("Market comparison not available - insufficient market data")
        return
    
    # Get top 15 markets
    top_markets = results_df['market'].value_counts().head(15)
    
    # Create sentiment breakdown by market
    market_sentiment = results_df[results_df['market'].isin(top_markets.index)].groupby(
        ['market', 'sentiment']
    ).size().unstack(fill_value=0)
    
    # Reorder by total volume
    market_sentiment['total'] = market_sentiment.sum(axis=1)
    market_sentiment = market_sentiment.sort_values('total', ascending=True).drop('total', axis=1)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Stacked horizontal bar chart
    market_sentiment.plot(
        kind='barh', 
        stacked=True, 
        ax=ax,
        color={'positive': EXPEDIA_YELLOW, 'neutral': '#87CEEB', 'negative': '#F08080'}
    )
    
    ax.set_xlabel('Number of Calls', fontweight='bold', fontsize=12)
    ax.set_ylabel('Market', fontweight='bold', fontsize=12)
    ax.set_title('FIFA/World Cup Discussion Volume & Sentiment by Market', 
                 fontweight='bold', fontsize=14, color=EXPEDIA_BLUE, pad=20)
    ax.legend(title='Sentiment', title_fontsize=11, fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('fifa_worldcup_market_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Market comparison chart saved")

def create_word_cloud_analysis(results_df):
    """
    Create word clouds for different themes (optional - requires wordcloud package)
    """
    try:
        from wordcloud import WordCloud
        
        # Combine all FIFA context text
        all_text = ' '.join(results_df['fifa_text_sample'].dropna())
        
        # Create word cloud
        wordcloud = WordCloud(
            width=1200, 
            height=600,
            background_color='white',
            colormap='YlGnBu',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate(all_text)
        
        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('FIFA World Cup Discussion - Key Terms', 
                  fontsize=16, fontweight='bold', color=EXPEDIA_BLUE, pad=20)
        plt.tight_layout()
        plt.savefig('fifa_worldcup_wordcloud.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Word cloud generated")
    except ImportError:
        print("⚠️  WordCloud package not installed - skipping word cloud generation")
        print("   Install with: pip install wordcloud")

def generate_recommendations(results_df, objections_df, strategy_df, incentive_df):
    """
    Generate data-driven recommendations based on analysis
    """
    output = []
    output.append("\n" + "="*80)
    output.append("RECOMMENDATIONS FOR MARKET MANAGERS")
    output.append("="*80 + "\n")
    
    # Recommendation 1: Based on objections
    if len(objections_df) > 0:
        top_objection = objections_df['objection_phrase'].value_counts().index[0]
        objection_count = objections_df['objection_phrase'].value_counts().iloc[0]
        
        output.append("1. ADDRESS TOP OBJECTION THEME")
        output.append(f"   Issue: '{top_objection}' mentioned {objection_count} times")
        output.append("   Recommendation: Develop talking points and enablement materials")
        output.append("   specifically addressing this concern.\n")
    
    # Recommendation 2: Based on sentiment
    if len(results_df) > 0:
        negative_pct = (results_df['sentiment'] == 'negative').sum() / len(results_df) * 100
        if negative_pct > 30:
            output.append("2. HIGH NEGATIVE SENTIMENT DETECTED")
            output.append(f"   Issue: {negative_pct:.1f}% of FIFA discussions have negative sentiment")
            output.append("   Recommendation: Review partner pain points and adjust pitch strategy")
            output.append("   to address concerns proactively.\n")
    
    # Recommendation 3: Based on incentive reactions
    if len(incentive_df) > 0:
        positive_incentive = (incentive_df['sentiment'] == 'positive').sum()
        negative_incentive = (incentive_df['sentiment'] == 'negative').sum()
        
        if negative_incentive > positive_incentive:
            output.append("3. AVAILABILITY INCENTIVE NEEDS REFINEMENT")
            output.append(f"   Issue: More negative ({negative_incentive}) than positive ({positive_incentive}) reactions")
            output.append("   Recommendation: Review incentive structure and pitch approach.")
            output.append("   Consider A/B testing different incentive offers.\n")
        else:
            output.append("3. LEVERAGE POSITIVE INCENTIVE RECEPTION")
            output.append(f"   Insight: Incentive receiving mostly positive reactions ({positive_incentive} vs {negative_incentive})")
            output.append("   Recommendation: Scale up incentive pitching to more partners.\n")
    
    # Recommendation 4: Based on strategy discussions
    if len(strategy_df) > 0:
        reasoning_rate = strategy_df['reasoning_mentions'].sum() / len(strategy_df)
        if reasoning_rate < 0.3:
            output.append("4. STRENGTHEN STRATEGIC CONVERSATIONS")
            output.append(f"   Issue: Only {reasoning_rate*100:.1f}% of strategy discussions include reasoning")
            output.append("   Recommendation: Train MMs to ask 'why' questions and understand")
            output.append("   partner decision-making processes more deeply.\n")
    
    # Recommendation 5: Market-specific
    if 'market' in results_df.columns and results_df['market'].nunique() > 1:
        market_objections = objections_df.groupby('market').size().sort_values(ascending=False)
        if len(market_objections) > 0:
            top_problem_market = market_objections.index[0]
            output.append("5. PRIORITIZE HIGH-OBJECTION MARKETS")
            output.append(f"   Issue: {top_problem_market} has highest objection rate")
            output.append("   Recommendation: Conduct focused training or market-specific")
            output.append("   strategy sessions for this region.\n")
    
    return "\n".join(output)

def save_complete_report(results_df, objections_df, strategy_df, incentive_df, filename='FIFA_WorldCup_Analysis_Report.txt'):
    """
    Save a complete text report with all insights
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("FIFA WORLD CUP 2026 - PARTNER INSIGHTS ANALYSIS\n")
        f.write("Expedia Group - Insights Team\n")
        f.write("="*80 + "\n\n")
        
        # Executive Summary
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-"*80 + "\n")
        f.write(f"Total calls analyzed: {len(results_df):,}\n")
        f.write(f"Analysis period: [Add your date range]\n\n")
        
        # Key Findings
        f.write(generate_top_objection_quotes(objections_df))
        f.write("\n\n")
        f.write(generate_strategy_summary(strategy_df))
        f.write("\n\n")
        f.write(generate_incentive_summary(incentive_df))
        f.write("\n\n")
        f.write(generate_recommendations(results_df, objections_df, strategy_df, incentive_df))
        
    print(f"✓ Complete report saved to {filename}")

# ============================================================================
# MASTER FUNCTION - RUN EVERYTHING
# ============================================================================

def run_complete_fifa_analysis(df, market_column='market'):
    """
    Master function to run the complete analysis pipeline
    
    Parameters:
    -----------
    df : DataFrame
        Your dataframe with transcript column
    market_column : str
        Name of the market column in your dataframe (default: 'market')
    """
    
    print("\n" + "="*80)
    print("FIFA WORLD CUP 2026 - COMPLETE ANALYSIS PIPELINE")
    print("="*80 + "\n")
    
    # Step 1: Data Cleaning
    print("STEP 1: Cleaning and parsing transcripts...")
    df['parsed_text'] = df['transcript'].apply(parse_transcript_json)
    df['clean_text'] = df['parsed_text'].apply(clean_text)
    print(f"✓ Processed {len(df):,} transcripts")
    print(f"  Average text length: {df['clean_text'].str.len().mean():.0f} characters\n")
    
    # Step 2: Main Analysis
    print("STEP 2: Analyzing FIFA/World Cup mentions...")
    results_df = analyze_transcripts(df)
    print(f"✓ Found {len(results_df):,} calls with FIFA/World Cup discussions")
    print(f"  Coverage: {len(results_df)/len(df)*100:.1f}% of total calls\n")
    
    # Step 3: Extract Insights
    print("STEP 3: Extracting detailed insights...")
    objections_df = extract_objections(df)
    print(f"✓ Extracted {len(objections_df):,} objection mentions")
    
    strategy_df = extract_rate_and_availability_strategy(df)
    print(f"✓ Found {len(strategy_df):,} strategy discussions")
    
    incentive_df = extract_incentive_reactions(df)
    print(f"✓ Identified {len(incentive_df):,} incentive-related conversations\n")
    
    # Step 4: Create Visualizations
    print("STEP 4: Generating visualizations with Expedia branding...")
    create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df)
    create_market_comparison_chart(results_df)
    # Uncomment if you have wordcloud installed:
    # create_word_cloud_analysis(results_df)
    print("✓ All visualizations created\n")
    
    
    # Step 6: Generate Report
    print("STEP 6: Generating comprehensive report...")
    save_complete_report(results_df, objections_df, strategy_df, incentive_df)
    print("✓ Text report generated\n")
    
    # Step 7: Print Executive Summary
    print("\n" + "="*80)
    print("EXECUTIVE SUMMARY")
    print("="*80)
    print(f"\n📊 DATASET OVERVIEW")
    print(f"   • Total calls: {len(df):,}")
    print(f"   • FIFA/World Cup mentions: {len(results_df):,} ({len(results_df)/len(df)*100:.1f}%)")
    
    print(f"\n🎯 KEY THEMES")
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 
                  'strategy', 'objections', 'reasoning']
    for theme, count in results_df[theme_cols].sum().sort_values(ascending=False).items():
        print(f"   • {theme.replace('_', ' ').title()}: {int(count)} mentions")
    
    print(f"\n😊 SENTIMENT")
    for sentiment, pct in (results_df['sentiment'].value_counts(normalize=True) * 100).items():
        print(f"   • {sentiment.title()}: {pct:.1f}%")
    
    if len(objections_df) > 0:
        print(f"\n🚫 TOP OBJECTIONS")
        for phrase, count in objections_df['objection_phrase'].value_counts().head(3).items():
            print(f"   • '{phrase}': {count} times")
    
    if len(incentive_df) > 0:
        print(f"\n💰 INCENTIVE REACTIONS")
        for sentiment, count in incentive_df['sentiment'].value_counts().items():
            print(f"   • {sentiment.title()}: {count} reactions")
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  📊 fifa_worldcup_executive_summary.png")
    print("  📊 fifa_worldcup_objections_analysis.png")
    print("  📊 fifa_worldcup_strategy_analysis.png")
    print("  📊 fifa_worldcup_market_comparison.png")
    print("  📄 FIFA_WorldCup_Analysis_Report.txt")
    print("  📁 4 CSV files with detailed data")
    print("\n" + "="*80 + "\n")
    
    return results_df, objections_df, strategy_df, incentive_df


# ============================================================================
# SIMPLE USAGE - JUST CALL THIS ONE FUNCTION!
# ============================================================================

# Example:
# df = pd.read_csv('your_data.csv')
# results_df, objections_df, strategy_df, incentive_df = run_complete_fifa_analysis(df)
