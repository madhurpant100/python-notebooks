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
    print(f"  Verification: {has_fifa.sum()}/{len(results_df)} samples contain FIFA/World Cup keywords")
    if has_fifa.sum() < len(results_df):
        print(f"  ⚠️  {len(results_df) - has_fifa.sum()} samples may need review\n")
    else:
        print("  ✓ All samples verified!\n")
    
    # Step 3: Extract insights
    print("Step 3: Extracting detailed insights...")
    objections_df = extract_objections(df)
    print(f"✓ Extracted {len(objections_df):,} objection mentions")
    
    strategy_df = extract_rate_and_availability_strategy(df)
    print(f"✓ Found {len(strategy_df):,} strategy discussions")
    
    incentive_df = extract_incentive_reactions(df)
    print(f"✓ Identified {len(incentive_df):,} incentive-related conversations\n")
    
    # Step 4: Topic Modeling
    print("Step 4: Running topic modeling...")
    topics = None
    if len(results_df) >= 10:
        topics, lda_model, vectorizer = perform_topic_modeling(results_df, n_topics=min(5, len(results_df)//3))
    else:
        print(f"⚠️  Need at least 10 documents for topic modeling (have {len(results_df)})\n")
    
    # Step 5: Visualizations
    print("Step 5: Generating visualizations...")
    create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df)
    
    if len(objections_df) > 0:
        create_objections_chart(objections_df)
    
    if len(strategy_df) > 0:
        create_strategy_chart(strategy_df)
    
    if len(incentive_df) > 0:
        create_incentive_chart(incentive_df)
    
    if results_df['market'].nunique() > 1:
        create_market_comparison_chart(results_df)
    
    print("✓ All visualizations generated\n")
    
    # Step 6: Detailed Report
    print("Step 6: Generating detailed insights report...")
    generate_detailed_insights_report(results_df, objections_df, strategy_df, incentive_df)
    
    # Step 7: Summary Statistics
    print("\n" + "="*90)
    print("EXECUTIVE SUMMARY")
    print("="*90)
    print(f"\n📊 DATASET OVERVIEW")
    print(f"   • Total calls with FIFA/World Cup: {len(results_df):,}")
    print(f"   • Average discussion length: {results_df['fifa_context_length'].mean():.0f} characters")
    
    print(f"\n🎯 KEY THEMES (Total Mentions)")
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 'strategy', 'objections', 'reasoning']
    for theme, count in results_df[theme_cols].sum().sort_values(ascending=False).items():
        print(f"   • {theme.replace('_', ' ').title()}: {int(count)}")
    
    print(f"\n😊 SENTIMENT BREAKDOWN")
    for sentiment, pct in (results_df['sentiment'].value_counts(normalize=True) * 100).items():
        print(f"   • {sentiment.title()}: {pct:.1f}%")
    
    print(f"\n🚫 OBJECTIONS")
    if len(objections_df) > 0:
        print(f"   • Total objection instances: {len(objections_df)}")
        print(f"   • Objection rate: {objections_df['call_id'].nunique() / len(results_df) * 100:.1f}%")
        print(f"   • Top objection: '{objections_df['objection_phrase'].value_counts().index[0]}'")
    else:
        print(f"   • No objections detected")
    
    print(f"\n💰 AVAILABILITY INCENTIVE")
    if len(incentive_df) > 0:
        print(f"   • Discussions: {len(incentive_df)}")
        print(f"   • Positive reactions: {(incentive_df['sentiment'] == 'positive').sum()} ({(incentive_df['sentiment'] == 'positive').sum()/len(incentive_df)*100:.1f}%)")
        print(f"   • Negative reactions: {(incentive_df['sentiment'] == 'negative').sum()} ({(incentive_df['sentiment'] == 'negative').sum()/len(incentive_df)*100:.1f}%)")
        print(f"   • Average sentiment: {incentive_df['polarity'].mean():.3f}")
    else:
        print(f"   • No incentive discussions detected")
    
    print(f"\n📈 STRATEGY DISCUSSIONS")
    if len(strategy_df) > 0:
        print(f"   • Total discussions: {len(strategy_df)}")
        print(f"   • Rate strategy mentions: {strategy_df['rate_mentions'].sum()}")
        print(f"   • Availability strategy mentions: {strategy_df['availability_mentions'].sum()}")
        print(f"   • With reasoning: {(strategy_df['reasoning_mentions'] > 0).sum()}")
    else:
        print(f"   • No strategy discussions detected")
    
    print(f"\n📍 TOP 5 MARKETS")
    if results_df['market'].nunique() > 1:
        for i, (market, count) in enumerate(results_df['market'].value_counts().head(5).items(), 1):
            print(f"   {i}. {market}: {count} calls")
    else:
        print(f"   • Market data unavailable")
    
    print("\n" + "="*90)
    print("✅ Analysis complete! All results ready for your report.")
    print("="*90 + "\n")
    
    return results_df, objections_df, strategy_df, incentive_df

# ============================================================================
# ADDITIONAL UTILITY FUNCTIONS
# ============================================================================

def export_key_quotes(results_df, objections_df, strategy_df, incentive_df, n=10):
    """
    Export key quotes for each category - useful for report writing
    """
    print("\n" + "="*90)
    print("KEY QUOTES FOR REPORT")
    print("="*90 + "\n")
    
    print("="*90)
    print("OBJECTION QUOTES")
    print("="*90)
    if len(objections_df) > 0:
        for i, (idx, row) in enumerate(objections_df.head(n).iterrows(), 1):
            print(f"\n{i}. [{row['market']}] Objection Type: '{row['objection_phrase']}'")
            print(f"   Quote: \"{row['objection_context'][:300]}...\"")
    else:
        print("No objections found")
    
    print("\n\n" + "="*90)
    print("RATE STRATEGY QUOTES")
    print("="*90)
    if len(strategy_df) > 0:
        rate_quotes = strategy_df[strategy_df['sample_rate_context'] != ''].head(n)
        for i, (idx, row) in enumerate(rate_quotes.iterrows(), 1):
            print(f"\n{i}. [{row['market']}] Rate Strategy")
            print(f"   Quote: \"{row['sample_rate_context'][:300]}...\"")
    else:
        print("No rate strategy discussions found")
    
    print("\n\n" + "="*90)
    print("AVAILABILITY STRATEGY QUOTES")
    print("="*90)
    if len(strategy_df) > 0:
        avail_quotes = strategy_df[strategy_df['sample_avail_context'] != ''].head(n)
        for i, (idx, row) in enumerate(avail_quotes.iterrows(), 1):
            print(f"\n{i}. [{row['market']}] Availability Strategy")
            print(f"   Quote: \"{row['sample_avail_context'][:300]}...\"")
    else:
        print("No availability strategy discussions found")
    
    print("\n\n" + "="*90)
    print("INCENTIVE REACTION QUOTES")
    print("="*90)
    if len(incentive_df) > 0:
        # Positive reactions
        print("\nPOSITIVE REACTIONS:")
        positive = incentive_df[incentive_df['sentiment'] == 'positive'].head(5)
        for i, (idx, row) in enumerate(positive.iterrows(), 1):
            print(f"\n{i}. [{row['market']}] Sentiment: {row['polarity']:.2f}")
            print(f"   Quote: \"{row['context'][:300]}...\"")
        
        # Negative reactions
        negative = incentive_df[incentive_df['sentiment'] == 'negative'].head(5)
        if len(negative) > 0:
            print("\n\nNEGATIVE REACTIONS:")
            for i, (idx, row) in enumerate(negative.iterrows(), 1):
                print(f"\n{i}. [{row['market']}] Sentiment: {row['polarity']:.2f}")
                print(f"   Quote: \"{row['context'][:300]}...\"")
    else:
        print("No incentive discussions found")
    
    print("\n" + "="*90 + "\n")

def get_market_specific_insights(results_df, objections_df, strategy_df, market_name):
    """
    Get detailed insights for a specific market
    """
    print("\n" + "="*90)
    print(f"MARKET-SPECIFIC INSIGHTS: {market_name}")
    print("="*90 + "\n")
    
    market_data = results_df[results_df['market'] == market_name]
    
    if len(market_data) == 0:
        print(f"No data found for market: {market_name}")
        return
    
    print(f"Total FIFA discussions: {len(market_data)}")
    print(f"Average sentiment: {market_data['polarity'].mean():.3f}")
    print(f"Sentiment distribution:")
    for sentiment, count in market_data['sentiment'].value_counts().items():
        pct = count / len(market_data) * 100
        print(f"  • {sentiment.title()}: {count} ({pct:.1f}%)")
    
    print(f"\nKey themes:")
    theme_cols = ['availability', 'availability_incentive', 'rates', 'demand', 'strategy', 'objections']
    for theme, count in market_data[theme_cols].sum().sort_values(ascending=False).items():
        if count > 0:
            print(f"  • {theme.replace('_', ' ').title()}: {int(count)}")
    
    market_objections = objections_df[objections_df['market'] == market_name]
    if len(market_objections) > 0:
        print(f"\nObjections in this market: {len(market_objections)}")
        print("Top objection types:")
        for phrase, count in market_objections['objection_phrase'].value_counts().head(3).items():
            print(f"  • '{phrase}': {count}")
    
    market_strategy = strategy_df[strategy_df['market'] == market_name]
    if len(market_strategy) > 0:
        print(f"\nStrategy discussions: {len(market_strategy)}")
        print(f"  Rate mentions: {market_strategy['rate_mentions'].sum()}")
        print(f"  Availability mentions: {market_strategy['availability_mentions'].sum()}")
    
    print("\n" + "="*90 + "\n")

def compare_markets(results_df, market1, market2):
    """
    Compare two markets side by side
    """
    print("\n" + "="*90)
    print(f"MARKET COMPARISON: {market1} vs {market2}")
    print("="*90 + "\n")
    
    data1 = results_df[results_df['market'] == market1]
    data2 = results_df[results_df['market'] == market2]
    
    if len(data1) == 0 or len(data2) == 0:
        print("Insufficient data for comparison")
        return
    
    comparison = pd.DataFrame({
        'Metric': [
            'Total Discussions',
            'Avg Sentiment',
            'Positive %',
            'Negative %',
            'Objection Rate %',
            'Avg Context Length'
        ],
        market1: [
            len(data1),
            f"{data1['polarity'].mean():.3f}",
            f"{(data1['sentiment'] == 'positive').sum() / len(data1) * 100:.1f}%",
            f"{(data1['sentiment'] == 'negative').sum() / len(data1) * 100:.1f}%",
            f"{data1['has_objection'].mean() * 100:.1f}%",
            f"{data1['fifa_context_length'].mean():.0f}"
        ],
        market2: [
            len(data2),
            f"{data2['polarity'].mean():.3f}",
            f"{(data2['sentiment'] == 'positive').sum() / len(data2) * 100:.1f}%",
            f"{(data2['sentiment'] == 'negative').sum() / len(data2) * 100:.1f}%",
            f"{data2['has_objection'].mean() * 100:.1f}%",
            f"{data2['fifa_context_length'].mean():.0f}"
        ]
    })
    
    print(comparison.to_string(index=False))
    print("\n" + "="*90 + "\n")

"""
# ============================================================================
# COMPLETE USAGE GUIDE
# ============================================================================

import pandas as pd

# Load your data
df = pd.read_csv('your_fifa_data.csv')

# RUN COMPLETE ANALYSIS (This does everything!)
results_df, objections_df, strategy_df, incentive_df = run_complete_fifa_analysis(df)

# The above function will:
# 1. Clean and parse all transcripts
# 2. Extract FIFA context (7-sentence window)
# 3. Generate all visualizations
# 4. Perform topic modeling
# 5. Create detailed insights report
# 6. Print executive summary

# ============================================================================
# ADDITIONAL ANALYSIS OPTIONS
# ============================================================================

# Get key quotes for your report
export_key_quotes(results_df, objections_df, strategy_df, incentive_df, n=10)

# Get insights for a specific market
get_market_specific_insights(results_df, objections_df, strategy_df, 'United States')

# Compare two markets
compare_markets(results_df, 'United States', 'United Kingdom')

# Access the data directly
print(results_df['fifa_text_sample'].iloc[0])  # See actual FIFA context
print(results_df.columns)  # See all available columns

# Filter for specific insights
high_objection_calls = results_df[results_df['has_objection'] == True]
positive_incentive = incentive_df[incentive_df['sentiment'] == 'positive']
rate_strategy_calls = strategy_df[strategy_df['rate_mentions'] > 0]

# Export to CSV if needed (uncomment to use)
# results_df.to_csv('fifa_analysis_results.csv', index=False)
# objections_df.to_csv('objections_detail.csv', index=False)
# strategy_df.to_csv('strategy_detail.csv', index=False)
# incentive_df.to_csv('incentive_detail.csv', index=False)

# ============================================================================
# VISUALIZATION OPTIONS
# ============================================================================

# You can call individual visualizations:
# create_executive_summary_charts(results_df, objections_df, strategy_df, incentive_df)
# create_objections_chart(objections_df)
# create_strategy_chart(strategy_df)
# create_incentive_chart(incentive_df)
# create_market_comparison_chart(results_df)

# Perform topic modeling separately
# topics, lda_model, vectorizer = perform_topic_modeling(results_df, n_topics=5)
"""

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

def create_incentive_chart(incentive_df):
    """Incentive effectiveness visualization"""
    if len(incentive_df) == 0:
        print("No incentive discussions to visualize")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Availability Incentive Effectiveness', 
                 fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
    
    # 1. Sentiment distribution
    sentiment_counts = incentive_df['sentiment'].value_counts()
    colors_sentiment = {'positive': EXPEDIA_YELLOW, 'neutral': '#87CEEB', 'negative': '#F08080'}
    pie_colors = [colors_sentiment.get(s, '#999999') for s in sentiment_counts.index]
    
    axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.1f%%', colors=pie_colors, startangle=90,
                textprops={'fontweight': 'bold'})
    axes[0].set_title('Incentive Discussion Sentiment', fontweight='bold', pad=15)
    
    # 2. Top markets with incentive discussions
    if incentive_df['market'].nunique() > 1:
        market_incentive = incentive_df.groupby('market')['polarity'].agg(['mean', 'count'])
        market_incentive = market_incentive[market_incentive['count'] >= 2].sort_values('mean', ascending=False).head(10)
        
        colors_bars = [EXPEDIA_YELLOW if x > 0 else '#F08080' for x in market_incentive['mean'].values]
        axes[1].barh(range(len(market_incentive)), market_incentive['mean'].values, color=colors_bars)
        axes[1].set_yticks(range(len(market_incentive)))
        axes[1].set_yticklabels(market_incentive.index, fontsize=9)
        axes[1].axvline(0, color='black', linestyle='-', linewidth=1)
        axes[1].set_xlabel('Average Sentiment Score', fontweight='bold')
        axes[1].set_title('Markets by Incentive Reception', fontweight='bold', pad=15)
        axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def create_market_comparison_chart(results_df):
    """Market-level comparative analysis"""
    if results_df['market'].nunique() <= 1:
        print("Insufficient market data for comparison")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Market Comparison Analysis', 
                 fontsize=18, fontweight='bold', color=EXPEDIA_BLUE)
    
    # Get top 15 markets
    top_markets = results_df['market'].value_counts().head(15).index
    df_top = results_df[results_df['market'].isin(top_markets)]
    
    # 1. Volume by market
    market_volume = df_top['market'].value_counts()
    axes[0, 0].barh(range(len(market_volume)), market_volume.values, color=EXPEDIA_BLUE)
    axes[0, 0].set_yticks(range(len(market_volume)))
    axes[0, 0].set_yticklabels(market_volume.index, fontsize=9)
    axes[0, 0].set_xlabel('Number of Calls', fontweight='bold')
    axes[0, 0].set_title('Discussion Volume by Market', fontweight='bold', pad=15)
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # 2. Average sentiment by market
    market_sentiment = df_top.groupby('market')['polarity'].mean().sort_values(ascending=False)
    colors_sent = [EXPEDIA_YELLOW if x > 0 else '#F08080' for x in market_sentiment.values]
    axes[0, 1].barh(range(len(market_sentiment)), market_sentiment.values, color=colors_sent)
    axes[0, 1].set_yticks(range(len(market_sentiment)))
    axes[0, 1].set_yticklabels(market_sentiment.index, fontsize=9)
    axes[0, 1].axvline(0, color='black', linestyle='-', linewidth=1)
    axes[0, 1].set_xlabel('Average Sentiment Score', fontweight='bold')
    axes[0, 1].set_title('Sentiment by Market', fontweight='bold', pad=15)
    axes[0, 1].grid(axis='x', alpha=0.3)
    
    # 3. Theme intensity by market
    theme_cols = ['availability', 'rates', 'demand', 'strategy']
    market_themes = df_top.groupby('market')[theme_cols].sum()
    market_themes_top = market_themes.sum(axis=1).sort_values(ascending=False).head(10)
    
    axes[1, 0].barh(range(len(market_themes_top)), market_themes_top.values, color=EXPEDIA_YELLOW)
    axes[1, 0].set_yticks(range(len(market_themes_top)))
    axes[1, 0].set_yticklabels(market_themes_top.index, fontsize=9)
    axes[1, 0].set_xlabel('Total Theme Mentions', fontweight='bold')
    axes[1, 0].set_title('Top Markets by Theme Intensity', fontweight='bold', pad=15)
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # 4. Objection rate by market
    market_obj_rate = df_top.groupby('market')['has_objection'].mean() * 100
    market_obj_rate_sorted = market_obj_rate.sort_values(ascending=False).head(10)
    
    axes[1, 1].barh(range(len(market_obj_rate_sorted)), market_obj_rate_sorted.values, color='#F08080')
    axes[1, 1].set_yticks(range(len(market_obj_rate_sorted)))
    axes[1, 1].set_yticklabels(market_obj_rate_sorted.index, fontsize=9)
    axes[1, 1].set_xlabel('Objection Rate (%)', fontweight='bold')
    axes[1, 1].set_title('Markets with Highest Objection Rates', fontweight='bold', pad=15)
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def perform_topic_modeling(results_df, n_topics=5):
    """
    Perform LDA topic modeling on FIFA contexts
    """
    if len(results_df) < 10:
        print(f"Need at least 10 documents for topic modeling, have {len(results_df)}")
        return None
    
    print(f"\nPerforming topic modeling with {n_topics} topics...")
    
    # Use full FIFA context
    texts = results_df['full_fifa_context'].tolist()
    
    # Vectorize
    stop_words = list(stopwords.words('english'))
    stop_words.extend(['fifa', 'world', 'cup', 'worldcup', '2026'])  # Remove these from topics
    
    vectorizer = CountVectorizer(
        max_features=1000,
        stop_words=stop_words,
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2)
    )
    
    doc_term_matrix = vectorizer.fit_transform(texts)
    
    # LDA
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=20
    )
    
    lda.fit(doc_term_matrix)
    
    # Get top words for each topic
    feature_names = vectorizer.get_feature_names_out()
    topics = []
    
    print("\n" + "="*80)
    print("DISCOVERED TOPICS FROM FIFA DISCUSSIONS")
    print("="*80 + "\n")
    
    for topic_idx, topic in enumerate(lda.components_):
        top_words_idx = topic.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_words_idx]
        topics.append({
            'topic_id': topic_idx,
            'top_words': top_words
        })
        
        print(f"Topic {topic_idx + 1}: {', '.join(top_words[:7])}")
    
    print("\n" + "="*80 + "\n")
    
    # Assign dominant topic to each document
    doc_topics = lda.transform(doc_term_matrix)
    results_df['dominant_topic'] = doc_topics.argmax(axis=1)
    
    # Visualize topic distribution
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Topic Modeling Results', fontsize=16, fontweight='bold', color=EXPEDIA_BLUE)
    
    # Topic distribution
    topic_counts = results_df['dominant_topic'].value_counts().sort_index()
    axes[0].bar(range(len(topic_counts)), topic_counts.values, color=EXPEDIA_PALETTE[:len(topic_counts)])
    axes[0].set_xticks(range(len(topic_counts)))
    axes[0].set_xticklabels([f'Topic {i+1}' for i in range(len(topic_counts))])
    axes[0].set_ylabel('Number of Discussions', fontweight='bold')
    axes[0].set_title('Topic Distribution Across Discussions', fontweight='bold', pad=15)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Topic by sentiment
    topic_sentiment = results_df.groupby(['dominant_topic', 'sentiment']).size().unstack(fill_value=0)
    topic_sentiment.plot(kind='bar', stacked=True, ax=axes[1],
                         color={'positive': EXPEDIA_YELLOW, 'neutral': '#87CEEB', 'negative': '#F08080'})
    axes[1].set_xlabel('Topic', fontweight='bold')
    axes[1].set_ylabel('Number of Discussions', fontweight='bold')
    axes[1].set_title('Sentiment by Topic', fontweight='bold', pad=15)
    axes[1].set_xticklabels([f'Topic {i+1}' for i in range(len(topic_sentiment))], rotation=0)
    axes[1].legend(title='Sentiment')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return topics, lda, vectorizer

def generate_detailed_insights_report(results_df, objections_df, strategy_df, incentive_df):
    """
    Generate comprehensive text report with insights
    """
    print("\n" + "="*90)
    print("DETAILED INSIGHTS REPORT")
    print("="*90 + "\n")
    
    # Section 1: Objections Analysis
    print("🚫 OBJECTIONS & PUSHBACKS ANALYSIS")
    print("-"*90)
    if len(objections_df) > 0:
        print(f"Total objection instances: {len(objections_df)}")
        print(f"Calls with objections: {objections_df['call_id'].nunique()}")
        print(f"Objection rate: {objections_df['call_id'].nunique() / len(results_df) * 100:.1f}%\n")
        
        print("Top 5 objection types:")
        for i, (phrase, count) in enumerate(objections_df['objection_phrase'].value_counts().head(5).items(), 1):
            print(f"  {i}. '{phrase}': {count} mentions")
        
        if objections_df['market'].nunique() > 1:
            print(f"\nTop 3 markets by objection frequency:")
            for i, (market, count) in enumerate(objections_df['market'].value_counts().head(3).items(), 1):
                print(f"  {i}. {market}: {count} objections")
        
        print("\nSample objection contexts:")
        for i, row in objections_df.head(3).iterrows():
            print(f"\n  Example {i+1} - '{row['objection_phrase']}' from {row['market']}:")
            print(f"  \"{row['objection_context'][:250]}...\"")
    else:
        print("No objections detected in dataset")
    
    # Section 2: Strategy Analysis
    print("\n\n📈 RATE & AVAILABILITY STRATEGY ANALYSIS")
    print("-"*90)
    if len(strategy_df) > 0:
        print(f"Total calls with strategy discussions: {len(strategy_df)}")
        print(f"Total rate strategy mentions: {strategy_df['rate_mentions'].sum()}")
        print(f"Total availability strategy mentions: {strategy_df['availability_mentions'].sum()}")
        print(f"Discussions with reasoning: {(strategy_df['reasoning_mentions'] > 0).sum()}\n")
        
        print("Sample rate strategy contexts:")
        rate_samples = strategy_df[strategy_df['sample_rate_context'] != ''].head(2)
        for i, (idx, row) in enumerate(rate_samples.iterrows(), 1):
            print(f"\n  Example {i} - {row['market']}:")
            print(f"  \"{row['sample_rate_context'][:300]}...\"")
        
        print("\n\nSample availability strategy contexts:")
        avail_samples = strategy_df[strategy_df['sample_avail_context'] != ''].head(2)
        for i, (idx, row) in enumerate(avail_samples.iterrows(), 1):
            print(f"\n  Example {i} - {row['market']}:")
            print(f"  \"{row['sample_avail_context'][:300]}...\"")
    else:
        print("No strategy discussions detected")
    
    # Section 3: Incentive Analysis
    print("\n\n💰 AVAILABILITY INCENTIVE ANALYSIS")
    print("-"*90)
    if len(incentive_df) > 0:
        print(f"Total incentive discussions: {len(incentive_df)}")
        print(f"Calls with incentive mentions: {incentive_df['call_id'].nunique()}\n")
        
        print("Sentiment breakdown:")
        for sentiment, count in incentive_df['sentiment'].value_counts().items():
            pct = count / len(incentive_df) * 100
            print(f"  • {sentiment.title()}: {count} ({pct:.1f}%)")
        
        print(f"\nAverage sentiment polarity: {incentive_df['polarity'].mean():.3f} (-1 to +1)")
        
        print("\n\nSample positive incentive reactions:")
        positive_samples = incentive_df[incentive_df['sentiment'] == 'positive'].head(2)
        for i, (idx, row) in enumerate(positive_samples.iterrows(), 1):
            print(f"\n  Example {i} - {row['market']}:")
            print(f"  \"{row['context'][:250]}...\"")
        
        if len(incentive_df[incentive_df['sentiment'] == 'negative']) > 0:
            print("\n\nSample negative incentive reactions:")
            negative_samples = incentive_df[incentive_df['sentiment'] == 'negative'].head(2)
            for i, (idx, row) in enumerate(negative_samples.iterrows(), 1):
                print(f"\n  Example {i} - {row['market']}:")
                print(f"  \"{row['context'][:250]}...\"")
    else:
        print("No incentive discussions detected")
    
    # Section 4: Market Insights
    print("\n\n🌍 MARKET-LEVEL INSIGHTS")
    print("-"*90)
    if results_df['market'].nunique() > 1:
        print(f"Total markets: {results_df['market'].nunique()}\n")
        
        print("Top 5 markets by volume:")
        for i, (market, count) in enumerate(results_df['market'].value_counts().head(5).items(), 1):
            avg_sentiment = results_df[results_df['market'] == market]['polarity'].mean()
            obj_rate = results_df[results_df['market'] == market]['has_objection'].mean() * 100
            print(f"  {i}. {market}: {count} calls | Sentiment: {avg_sentiment:.3f} | Objection rate: {obj_rate:.1f}%")
        
        print("\n\nMost positive markets:")
        for i, (market, sentiment) in enumerate(results_df.groupby('market')['polarity'].mean().nlargest(3).items(), 1):
            volume = len(results_df[results_df['market'] == market])
            print(f"  {i}. {market}: {sentiment:.3f} ({volume} calls)")
        
        print("\n\nMarkets with highest objection rates:")
        for i, (market, rate) in enumerate((results_df.groupby('market')['has_objection'].mean() * 100).nlargest(3).items(), 1):
            volume = len(results_df[results_df['market'] == market])
            print(f"  {i}. {market}: {rate:.1f}% ({volume} calls)")
    
    # Section 5: Recommendations
    print("\n\n💡 KEY RECOMMENDATIONS")
    print("-"*90)
    
    recommendations = []
    
    # Based on objection analysis
    if len(objections_df) > 0:
        objection_rate = objections_df['call_id'].nunique() / len(results_df) * 100
        top_objection = objections_df['objection_phrase'].value_counts().index[0]
        
        if objection_rate > 25:
            recommendations.append(
                f"1. HIGH OBJECTION RATE ({objection_rate:.1f}%)\n"
                f"   Top concern: '{top_objection}'\n"
                f"   → Develop targeted enablement materials addressing this objection\n"
                f"   → Train market managers on proactive objection handling\n"
                f"   → Create FAQ document for partners"
            )
    
    # Based on strategy analysis
    if len(strategy_df) > 0:
        reasoning_rate = (strategy_df['reasoning_mentions'] > 0).sum() / len(strategy_df) * 100
        if reasoning_rate < 40:
            recommendations.append(
                f"\n2. LIMITED STRATEGIC REASONING ({reasoning_rate:.1f}% include reasoning)\n"
                f"   → Train MMs to ask deeper 'why' questions\n"
                f"   → Develop conversation frameworks for strategic discussions\n"
                f"   → Share partner success stories with detailed reasoning"
            )
    
    # Based on incentive analysis
    if len(incentive_df) > 0:
        positive_rate = (incentive_df['sentiment'] == 'positive').sum() / len(incentive_df) * 100
        negative_rate = (incentive_df['sentiment'] == 'negative').sum() / len(incentive_df) * 100
        
        if positive_rate > negative_rate:
            recommendations.append(
                f"\n3. INCENTIVE PROGRAM SHOWING PROMISE ({positive_rate:.1f}% positive)\n"
                f"   → Scale incentive offering to more partners\n"
                f"   → Identify and replicate successful pitch patterns\n"
                f"   → Focus on markets with highest positive reception"
            )
        else:
            recommendations.append(
                f"\n3. INCENTIVE PROGRAM NEEDS REFINEMENT ({negative_rate:.1f}% negative)\n"
                f"   → Review incentive structure and partner feedback\n"
                f"   → Test different value propositions\n"
                f"   → Consider market-specific incentive customization"
            )
    
    # Based on sentiment
    negative_sentiment_rate = (results_df['sentiment'] == 'negative').sum() / len(results_df) * 100
    if negative_sentiment_rate > 30:
        recommendations.append(
            f"\n4. HIGH NEGATIVE SENTIMENT ({negative_sentiment_rate:.1f}%)\n"
            f"   → Investigate root causes of partner concerns\n"
            f"   → Improve value proposition communication\n"
            f"   → Consider early engagement strategies"
        )
    
    for rec in recommendations:
        print(rec)
    
    print("\n" + "="*90 + "\n")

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