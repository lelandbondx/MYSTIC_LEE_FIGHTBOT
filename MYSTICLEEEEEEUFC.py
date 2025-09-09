import requests
from bs4 import BeautifulSoup
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
import time
import random  # For simple randomization in demos

# Initialize sentiment analyzer (even though sentiment is neutral now)
nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

# Global model (trained once)
model = None
feature_columns = ['age_diff', 'height_diff', 'reach_diff', 'win_streak_a', 'win_streak_b', 
                   'ko_rate_a', 'ko_rate_b', 'sub_rate_a', 'sub_rate_b', 'sentiment_a', 'sentiment_b']

def fetch_ufc_past_data():
    """Fetch sample past UFC fights (in real use, scrape ufcstats.com for 1000+ fights)."""
    # Simulated data for demo; replace with real scraping
    data = []
    for i in range(1000):  # Fake data based on real patterns
        data.append({
            'fighter_a': f'FighterA_{i}',
            'fighter_b': f'FighterB_{i}',
            'winner': random.choice([0, 1]),  # 0 for A, 1 for B
            'age_a': random.randint(25, 40),
            'age_b': random.randint(25, 40),
            'height_a': random.uniform(65, 78),
            'height_b': random.uniform(65, 78),
            'reach_a': random.uniform(65, 82),
            'reach_b': random.uniform(65, 82),
            'wins_a': random.randint(10, 30),
            'losses_a': random.randint(0, 10),
            'ko_wins_a': random.randint(5, 15),
            'sub_wins_a': random.randint(0, 10),
            'wins_b': random.randint(10, 30),
            'losses_b': random.randint(0, 10),
            'ko_wins_b': random.randint(5, 15),
            'sub_wins_b': random.randint(0, 10),
            'rounds': random.choice([1, 2, 3, 4, 5])
        })
    return pd.DataFrame(data)

def prepare_features(df):
    """Prepare ML features from data."""
    try:
        df['age_diff'] = df['age_a'] - df['age_b']
        df['height_diff'] = df['height_a'] - df['height_b']
        df['reach_diff'] = df['reach_a'] - df['reach_b']
        df['total_fights_a'] = df['wins_a'] + df['losses_a']
        df['total_fights_b'] = df['wins_b'] + df['losses_b']
        df['ko_rate_a'] = df['ko_wins_a'] / df['total_fights_a'].replace(0, 1)
        df['ko_rate_b'] = df['ko_wins_b'] / df['total_fights_b'].replace(0, 1)
        df['sub_rate_a'] = df['sub_wins_a'] / df['total_fights_a'].replace(0, 1)
        df['sub_rate_b'] = df['sub_wins_b'] / df['total_fights_b'].replace(0, 1)
        df['win_streak_a'] = df['wins_a'] - df['losses_a']  # Simplified
        df['win_streak_b'] = df['wins_b'] - df['losses_b']
        # Sentiment neutral
        df['sentiment_a'] = 0
        df['sentiment_b'] = 0
        features = df[feature_columns]
        return features, df['winner']
    except Exception as e:
        print(f"Error preparing features: {e}")
        raise

def train_model():
    global model
    print("Training model on past data...")
    try:
        df = fetch_ufc_past_data()
        X, y = prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"Model accuracy: {acc:.2f}")
        return model
    except Exception as e:
        print(f"Model training failed: {e}")
        raise

def get_fighter_data(name, sport='ufc'):
    """Fetch fighter stats (simplified; real: scrape ufcstats.com or boxrec.com)."""
    # Demo data; expand with requests.get('http://ufcstats.com/fighter-details/' + id)
    base_stats = {
        'age': random.randint(25, 40),
        'height': random.uniform(65, 78),
        'reach': random.uniform(65, 78),
        'wins': random.randint(15, 30),
        'losses': random.randint(2, 8),
        'ko_wins': random.randint(8, 20),
        'sub_wins': random.randint(3, 10),
        'win_streak': random.randint(3, 10)
    }
    return base_stats

def predict_fight(fighter_a, fighter_b, sport='ufc'):
    if not model:
        train_model()
    
    try:
        stats_a = get_fighter_data(fighter_a, sport)
        stats_b = get_fighter_data(fighter_b, sport)
        
        # Sentiment neutral
        sent_a = 0
        sent_b = 0
        
        # Prepare features
        features = pd.DataFrame({
            'age_diff': [stats_a['age'] - stats_b['age']],
            'height_diff': [stats_a['height'] - stats_b['height']],
            'reach_diff': [stats_a['reach'] - stats_b['reach']],
            'win_streak_a': [stats_a['win_streak']],
            'win_streak_b': [stats_b['win_streak']],
            'ko_rate_a': [stats_a['ko_wins'] / (stats_a['wins'] + stats_a['losses'])],
            'ko_rate_b': [stats_b['ko_wins'] / (stats_b['wins'] + stats_b['losses'])],
            'sub_rate_a': [stats_a['sub_wins'] / (stats_a['wins'] + stats_a['losses'])],
            'sub_rate_b': [stats_b['sub_wins'] / (stats_b['wins'] + stats_b['losses'])],
            'sentiment_a': [sent_a],
            'sentiment_b': [sent_b]
        })
        
        prob = model.predict_proba(features)[0]
        winner = 0 if prob[0] > prob[1] else 1
        confidence = max(prob)
        
        # Smart bets (based on stats)
        avg_rounds = (stats_a['wins'] * 2.5 + stats_b['wins'] * 2.5) / (stats_a['wins'] + stats_b['wins'])  # Simplified
        ko_prob = (stats_a['ko_wins'] + stats_b['ko_wins']) / (stats_a['wins'] + stats_b['wins'])
        bets = []
        if avg_rounds > 2.5:
            bets.append("Over 2.5 rounds (high stamina fighters)")
        if ko_prob > 0.5:
            bets.append("KO/TKO method (aggressive styles)")
        else:
            bets.append("Decision (technical matchup)")
        
        result = f"{fighter_a} vs {fighter_b} ({sport.upper()}): "
        if winner == 0:
            result += f"{fighter_a} wins with {confidence*100:.1f}% confidence."
        else:
            result += f"{fighter_b} wins with {confidence*100:.1f}% confidence."
        result += f"\nSmart bets: {', '.join(bets)}"
        return result
    except Exception as e:
        return f"Prediction failed: {e}. Try again with different fighters."

def get_upcoming_events(sport='ufc'):
    """Fetch upcoming events (updated for September 2025)."""
    if sport == 'ufc':
        events = [
            "Noche UFC: Lopes vs. Silva (September 13, 2025, Frost Bank Center, San Antonio, TX)",
            "UFC Fight Night: Ulberg vs. Reyes (September 27, 2025, RAC Arena, Perth, Australia)"
        ]
    else:  # boxing
        events = [
            "Canelo Alvarez vs. Terence Crawford (September 13, 2025, Las Vegas, NV - Super-Middleweight)",
            "Christian Mbilli vs. Lester Martinez (September 13, 2025 - Super Middleweight)",
            "Callum Walsh vs. Fernando Vargas Jr. (September 13, 2025 - Welterweight)"
        ]
    return events

def main():
    global model
    try:
        model = train_model()
        print("Mystic Lee's Fight Machine ready! Ask 'Predict [sport]: [Fighter A] vs [Fighter B]' or 'Upcoming [sport] events' or 'quit'.")
        
        while True:
            query = input("> ").strip().lower()
            if 'quit' in query:
                break
            elif 'upcoming' in query:
                sport = 'boxing' if 'boxing' in query else 'ufc'
                events = get_upcoming_events(sport)
                print(f"Upcoming {sport.upper()} events:\n" + "\n".join(events))
            elif 'predict' in query:
                # Improved parse: flexible for "predict ufc jon jones vs stipe miocic"
                match = re.search(r'predict\s+(boxing|ufc)?\s*[: ]*([\w\s]+)\s+vs\s+([\w\s]+)', query, re.IGNORECASE)
                if match:
                    sport = match.group(1) or 'ufc'
                    fighter_a = match.group(2).strip()
                    fighter_b = match.group(3).strip()
                    print(predict_fight(fighter_a, fighter_b, sport))
                else:
                    print("Format: Predict [sport] FighterA vs FighterB (e.g., predict ufc jon jones vs stipe miocic)")
            else:
                print("Ask about predictions or upcoming events.")
    except Exception as e:
        print(f"Bot startup failed: {e}. Check libraries and Python version.")

if __name__ == "__main__":
    main()
