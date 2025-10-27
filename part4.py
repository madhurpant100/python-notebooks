import pandas as pd
import numpy as np
import json
import re
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Expedia Brand Colors
EXPEDIA_BLUE = '#00355F'
EXPEDIA_YELLOW = '#EEC218'
EXPEDIA_LIGHT_BLUE = '#4A90E2'
EXPEDIA_ORANGE = '#F4A460'
EXPEDIA_PALETTE = [EXPEDIA_BLUE, EXPEDIA_YELLOW, EXPEDIA_LIGHT_BLUE, EXPEDIA_ORANGE, '#87CEEB', '#90EE90']

sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

# ============================================================================
# CORE PREPROCESSING FUNCTIONS
# ============================================================================

def parse_transcript_json(transcript_text):
    if pd.isna(transcript_text) or transcript_text == '':
        return ''
    transcript_text = str(transcript_text)
    try:
        transcript_items = json.loads(transcript_text)
        if isinstance(transcript_items, list):
            full_text = []
            for item in transcript_items:
                if isinstance(item, dict) and 'text' in item:
                    full_text.append(item['text'].strip())
            if full_text:
                return ' '.join(full_text)
        return transcript_text
    except (json.JSONDecodeError, TypeError):
        return transcript_text

def clean_text(text):
    if pd.isna(text) or text == '':
        return ''
    text = str(text)
    text = re.sub(r'\b(um+|uh+|you know|i mean|basically|actually|literally)\b', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    text = text.lower()
    text = re.sub(r'[^\w\s\.\,\?\!\-\']', '', text)
    return text

def extract_fifa_context(text, window=7):
    """
    Extract sentences/context around FIFA or World Cup mentions
    LARGE CONTEXT WINDOW - 7 sentences before and after
    """
    if not text:
        return ''
    
    sentences = sent_tokenize(text)
    fifa_contexts = []
    seen_indices = set()
    
    for i, sent in enumerate(sentences):
        sent_lower = sent.lower()
        if any(keyword in sent_lower for keyword in ['fifa', 'world cup', 'worldcup', 'wc 2026', 'wc2026']):
            # Get large surrounding context - 7 sentences before and after
            start = max(0, i - window)
            end = min(len(sentences), i + window + 1)
            
            if i not in seen_indices:
                context = ' '.join(sentences[start:end])
                fifa_contexts.append(context)
                for idx in range(start, end):
                    seen_indices.add(idx)
    
    return ' '.join(fifa_contexts)

def find_keyword_contexts(text, keywords, context_window=400):
    """
    Find contexts around specific keywords - LARGE 400 char window
    """
    results = []
    
    for keyword in keywords:
        pattern = re.compile(r'\b' + re.escape(keyword) + r'\w*\b', re.IGNORECASE)
        
        for match in pattern.finditer(text):
            start = max(0, match.start() - context_window)
            end = min(len(text), match.end() + context_window)
            context = text[start:end].strip()
            
            if start > 0:
                first_period = context.find('. ')
                if first_period > 0 and first_period < 100:
                    context = context[first_period + 2:]
            
            results.append({
                'keyword': keyword,
                'context': context
            })
    
    return results

def analyze_sentiment(text):
    if not text:
        return {'polarity': 0, 'subjectivity': 0, 'sentiment': 'neutral'}
    
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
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
# ANALYSIS FUNCTIONS
# ============================================================================

def analyze_transcripts(df):
    """
    Main analysis pipeline with proper FIFA context extraction
    """
    results = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        
        # Extract FIFA/World Cup-specific context with LARGE window
        fifa_context = extract_fifa_context(text, window=7)
        
        if not fifa_context:
            continue
        
        # Categorize by themes
        theme_scores = {}
        theme_keywords = {
            'availability': ['availability', 'inventory', 'sold out', 'rooms available', 'capacity', 'supply', 'open', 'close', 'closing', 'full', 'booked'],
            'availability_incentive': ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal', 'promotion', 'package'],
            'rates': ['rate', 'price', 'pricing', 'cost', 'charge', 'fee', 'expensive', 'cheap', 'premium', 'increase', 'decrease'],
            'demand': ['demand', 'booking', 'occupancy', 'sell', 'forecasting', 'projection', 'expect', 'forecast'],
            'strategy': ['strategy', 'plan', 'approach', 'prepare', 'ready', 'tactic', 'planning', 'preparing'],
            'objections': [
                'concern about', 'worried about', 'issue with', 'problem with', 
                'challenge is', 'difficult because', 'hesitant because', 
                'not comfortable', 'not ready', 'too early', 'too late',
                'already have', 'not interested because',
                'prefer to', 'rather not', 'dont think', "don't think",
                'uncertainty', 'unsure about', 'unclear about'
            ],
            'reasoning': ['because', 'reason', 'why', 'since', 'due to', 'as', 'so that', 'in order to', 'given that'],
            'competition': ['competitor', 'competing', 'booking.com', 'airbnb', 'other sites', 'other channels', 'direct booking']
        }
        
        for theme, keywords in theme_keywords.items():
            count = sum(fifa_context.count(keyword) for keyword in keywords)
            theme_scores[theme] = count
        
        # Sentiment analysis
        sentiment = analyze_sentiment(fifa_context)
        
        # Check for key topics
        has_incentive_mention = any(word in fifa_context for word in ['incentive', 'discount', 'compensation', 'exclusive', 'offer'])
        has_objection = theme_scores.get('objections', 0) > 0
        has_rate_strategy = theme_scores.get('rates', 0) > 0
        has_avail_strategy = theme_scores.get('availability', 0) > 0
        
        # Properly capture market
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        # FIXED: Store the actual FIFA context, not the beginning of clean_text!
        results.append({
            'call_id': row.get('call_id', row.get('Call_ID', idx)),
            'market': market_value,
            'fifa_text_sample': fifa_context[:1500],  # First 1500 chars of ACTUAL FIFA CONTEXT
            'full_fifa_context': fifa_context,  # Store full context too
            **theme_scores,
            **sentiment,
            'has_incentive_mention': has_incentive_mention,
            'has_objection': has_objection,
            'has_rate_strategy': has_rate_strategy,
            'has_avail_strategy': has_avail_strategy,
            'fifa_context_length': len(fifa_context)
        })
    
    return pd.DataFrame(results)

def extract_objections(df):
    """Extract meaningful objections with reasoning"""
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
        fifa_context = extract_fifa_context(text, window=7)
        
        if not fifa_context:
            continue
        
        contexts = find_keyword_contexts(fifa_context, objection_phrases, context_window=400)
        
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
    """Extract rate and availability strategies with reasoning"""
    strategy_data = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        fifa_context = extract_fifa_context(text, window=7)
        
        if not fifa_context:
            continue
        
        rate_keywords = ['rate', 'price', 'pricing', 'premium', 'increase price', 'charge more']
        rate_contexts = find_keyword_contexts(fifa_context, rate_keywords, context_window=400)
        
        avail_keywords = ['availability', 'inventory', 'rooms', 'capacity', 'close', 'open', 'allocation']
        avail_contexts = find_keyword_contexts(fifa_context, avail_keywords, context_window=400)
        
        reasoning_keywords = ['because', 'reason', 'since', 'due to', 'so that', 'given that']
        reasoning_contexts = find_keyword_contexts(fifa_context, reasoning_keywords, context_window=400)
        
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
    """Extract reactions to availability incentive"""
    incentive_keywords = ['incentive', 'discount', 'compensation', 'exclusive', 'offer', 'deal', 'package']
    reactions = []
    
    for idx, row in df.iterrows():
        text = row['clean_text']
        fifa_context = extract_fifa_context(text, window=7)
        
        if not fifa_context:
            continue
        
        has_incentive = any(keyword in fifa_context for keyword in incentive_keywords)
        
        market_value = row.get('market', row.get('Market', 'Unknown'))
        if pd.isna(market_value):
            market_value = 'Unknown'
        
        if has_incentive:
            contexts = find_keyword_contexts(fifa_context, incentive_keywords, context_window=400)
            
            for ctx in contexts:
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
# VISUALIZATIONS
# ============================================================================

def create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df):
    """Create publication-ready charts with Expedia branding"""
    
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
    plt.show()

def create_objections_chart(objections_df):
    """Objections analysis"""
    if len(objections_df) == 0:
        print("No objections to visualize")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Partner Objections & Pushbacks Analysis', 
                 fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
    
    top_objections = objections_df['objection_phrase'].value_counts().head(10)
    axes[0].barh(range(len(top_objections)), top_objections.values, color=EXPEDIA_BLUE)
    axes[0].set_yticks(range(len(top_objections)))
    axes[0].set_yticklabels(top_objections.index, fontsize=9)
    axes[0].set_xlabel('Frequency', fontweight='bold')
    axes[0].set_title('Top 10 Objection Themes', fontweight='bold', pad=15)
    axes[0].grid(axis='x', alpha=0.3)
    
    if objections_df['market'].nunique() > 1:
        market_obj = objections_df['market'].value_counts().head(10)
        axes[1].barh(range(len(market_obj)), market_obj.values, color=EXPEDIA_YELLOW)
        axes[1].set_yticks(range(len(market_obj)))
        axes[1].set_yticklabels(market_obj.index, fontsize=9)
        axes[1].set_xlabel('Number of Objections', fontweight='bold')
        axes[1].set_title('Top 10 Markets by Objection Frequency', fontweight='bold', pad=15)
        axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def create_strategy_chart(strategy_df):
    """Strategy insights"""
    if len(strategy_df) == 0:
        print("No strategy discussions to visualize")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Rate & Availability Strategy Insights', 
                 fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
    
    strategy_types = pd.DataFrame({
        'Rate Strategy': [strategy_df['rate_mentions'].sum()],
        'Availability Strategy': [strategy_df['availability_mentions'].sum()],
        'With Reasoning': [strategy_df['reasoning_mentions'].sum()]
    })
    
    strategy_types.T.plot(kind='barh', ax=axes[0], legend=False, color=EXPEDIA_BLUE)
    axes[0].set_xlabel('Total Mentions', fontweight='bold')
    axes[0].set_title('Strategy Discussion Types', fontweight='bold', pad=15)
    axes[0].grid(axis='x', alpha=0.3)
    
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
    plt.show()

# ============================================================================
# MASTER EXECUTION FUNCTION
# ============================================================================

def run_complete_fifa_analysis(df):
    """
    Master function - run complete analysis
    """
    
    print("\n" + "="*90)
    print("FIFA WORLD CUP 2026 - COMPREHENSIVE ANALYSIS")
    print("="*90 + "\n")
    
    # Step 1: Clean data
    print("Step 1: Cleaning and parsing transcripts...")
    df['parsed_text'] = df['transcript'].apply(parse_transcript_json)
    df['clean_text'] = df['parsed_text'].apply(clean_text)
    print(f"✓ Processed {len(df):,} transcripts\n")
    
    # Step 2: Run analysis
    print("Step 2: Analyzing FIFA/World Cup mentions (7-sentence context window)...")
    results_df = analyze_transcripts(df)
    print(f"✓ Found {len(results_df):,} calls with FIFA/World Cup discussions")
    print(f"  Average context length: {results_df['fifa_context_length'].mean():.0f} characters\n")
    
    # Verify FIFA content
    has_fifa = results_df['fifa_text_sample'].str.contains('fifa|world cup|worldcup', case=False, regex=True)
    print(f"  Verification: {has_fifa.sum()}/{len(results_df)} samples contain FIFA/World Cup keywords\n")
    
    # Step 3: Extract insights
    print("Step 3: Extracting detailed insights...")
    objections_df = extract_objections(df)
    print(f"✓ Extracted {len(objections_df):,} objection mentions")
    
    strategy_df = extract_rate_and_availability_strategy(df)
    print(f"✓ Found {len(strategy_df):,} strategy discussions")
    
    incentive_df = extract_incentive_reactions(df)
    print(f"✓ Identified {len(incentive_df):,} incentive-related conversations\n")
    
    # Step 4: Visualizations
    print("Step 4: Generating visualizations...")
    create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df)
    create_objections_chart(objections_df)
    create_strategy_chart(strategy_df)
    print("✓ All visualizations generated\n")
    
    # Step 5: Summary
    print("="*90)
    print("EXECUTIVE SUMMARY")
    print("="*90)
    print(f"\n📊 Total calls with FIFA/World Cup: {len(results_df):,}")
    print(f"\n🎯 KEY THEMES:")
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 'strategy', 'objections', 'reasoning']
    for theme, count in results_df[theme_cols].sum().sort_values(ascending=False).items():
        print(f"   • {theme.replace('_', ' ').title()}: {int(count)}")
    
    print(f"\n😊 SENTIMENT:")
    for sentiment, pct in (results_df['sentiment'].value_counts(normalize=True) * 100).items():
        print(f"   • {sentiment.title()}: {pct:.1f}%")
    
    if len(objections_df) > 0:
        print(f"\n🚫 TOP OBJECTIONS:")
        for phrase, count in objections_df['objection_phrase'].value_counts().head(3).items():
            print(f"   • '{phrase}': {count} times")
    
    if len(incentive_df) > 0:
        print(f"\n💰 INCENTIVE REACTIONS:")
        for sentiment, count in incentive_df['sentiment'].value_counts().items():
            print(f"   • {sentiment.title()}: {count} reactions")
    
    print("\n" + "="*90 + "\n")
    
    return results_df, objections_df, strategy_df, incentive_df

"""
# USAGE:
df = pd.read_csv('your_data.csv')
results_df, objections_df, strategy_df, incentive_df = run_complete_fifa_analysis(df)

# Access FIFA context - NOW PROPERLY EXTRACTED!
print(results_df['fifa_text_sample'].head())  # First 1500 chars of ACTUAL FIFA discussion
print(results_df['full_fifa_context'].iloc[0])  # Complete FIFA context for first call

# Verify it contains FIFA keywords:
print("\nVerification - sample should contain 'fifa' or 'world cup':")
print(results_df['fifa_text_sample'].iloc[0][:500])
"""