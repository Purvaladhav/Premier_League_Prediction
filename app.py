"""
Web Dashboard for Premier League Predictions
Displays ML predictions in an interactive web interface
"""

from flask import Flask, render_template, send_from_directory, url_for
import pandas as pd
import os
import urllib.parse

app = Flask(__name__)
OUTPUT_DIR = "outputs"

TEAM_BADGES = {
    'Arsenal': 'https://crests.football-data.org/57.svg',
    'Manchester City': 'https://crests.football-data.org/65.svg',
    'Manchester United': 'https://crests.football-data.org/66.svg',
    'Aston Villa': 'https://crests.football-data.org/58.svg',
    'Liverpool': 'https://crests.football-data.org/64.svg',
    'Chelsea': 'https://crests.football-data.org/61.svg',
    'Brentford': 'https://crests.football-data.org/96.svg',
    'Everton': 'https://crests.football-data.org/62.svg',
    'Fulham': 'https://crests.football-data.org/63.svg',
    'Brighton': 'https://crests.football-data.org/397.svg',
    'Tottenham': 'https://crests.football-data.org/73.svg',
    'Newcastle United': 'https://crests.football-data.org/67.svg',
    'West Ham': 'https://crests.football-data.org/563.svg',
    'Wolverhampton': 'https://crests.football-data.org/36.svg',
    'Burnley': 'https://crests.football-data.org/328.svg',
    'Leicester City': 'https://crests.football-data.org/338.svg',
    'AFC Bournemouth': 'https://crests.football-data.org/104.svg',
    'Crystal Palace': 'https://crests.football-data.org/354.svg',
    'Newcastle': 'https://crests.football-data.org/67.svg',
}


def initials_image(text, size=80, bg='1a1a2e', fg='ffffff'):
    initials = ''.join([word[0] for word in text.split() if word])[:2].upper()
    query = urllib.parse.quote(initials)
    return f"https://via.placeholder.com/{size}/{bg}/{fg}?text={query}"


def badge_url(team_name):
    return TEAM_BADGES.get(team_name, initials_image(team_name, size=60, bg='0f172a', fg='f8fafc'))


def load_data():
    data = {}
    for key, path in [
        ('pl', os.path.join(OUTPUT_DIR, 'pl_predicted_standings.csv')),
        ('championship', os.path.join(OUTPUT_DIR, 'championship_predicted_standings.csv')),
        ('players', os.path.join(OUTPUT_DIR, 'player_predictions.csv')),
    ]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            if key == 'players':
                df = df.drop(columns=[col for col in df.columns if col.startswith('Unnamed')], errors='ignore')
                df['Badge'] = df['Team'].apply(badge_url)
                df['PlayerImage'] = df['Player'].apply(lambda name: initials_image(name, size=90, bg='111827', fg='f8fafc'))
                df['Goals_Remaining'] = df['Pred_Goals'] - df['Goals_Now']
                df['Assists_Remaining'] = df['Pred_Assists'] - df['Assists_Now']
            else:
                df['Badge'] = df['Team'].apply(badge_url)
            data[key] = df
    return data


def output_exists(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    return filename if os.path.exists(path) else None


@app.route('/outputs/<path:filename>')
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route('/')
def index():
    data = load_data()
    pl_df = data.get('pl')
    pl_data = []
    if pl_df is not None:
        pl_data = pl_df.sort_values('Pred_Rank').to_dict(orient='records')
        danger = sorted(pl_data, key=lambda x: x['Relegation_%'], reverse=True)[:3]
    charts = {
        'pl': output_exists('pl_standings_charts.png') or output_exists('pl_standings_chart.png'),
        'relegation': output_exists('relegation_probability.png'),
    }
    return render_template('index.html', pl_data=pl_data, charts=charts, danger=danger)


@app.route('/championship')
def championship():
    data = load_data()
    champ_df = data.get('championship')
    champ_data = []
    if champ_df is not None:
        champ_data = champ_df.sort_values('Pts', ascending=False).to_dict(orient='records')
    charts = {
        'promo': output_exists('championship_promotion.png'),
    }
    return render_template('championship.html', champ_data=champ_data, charts=charts)


@app.route('/players')
def players():
    data = load_data()
    players_df = data.get('players')
    if players_df is None:
        return render_template('players.html', players=[], goals=[], assists=[], charts={})

    all_players = players_df.sort_values('Pred_Goals', ascending=False).to_dict(orient='records')
    goals = players_df.sort_values('Pred_Goals', ascending=False).head(10).to_dict(orient='records')
    assists = players_df.sort_values('Pred_Assists', ascending=False).head(10).to_dict(orient='records')
    charts = {
        'goals': output_exists('golden_boot_race.png'),
        'assists': output_exists('assists_race.png'),
    }

    return render_template('players.html', players=all_players, goals=goals, assists=assists, charts=charts)


if __name__ == '__main__':
    print("🚀 Starting PL Predictor Dashboard...")
    print("📱 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, port=5000)
