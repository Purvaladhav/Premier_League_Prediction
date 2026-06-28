# ⚽ Premier League 2025-26 ML Season Predictor

A machine learning pipeline that predicts:
- **Final PL standings** with relegation/title probabilities
- **EFL Championship** promotion & relegation outcomes
- **Player stats**: Golden Boot, top assists & xG projections
- **Team xG analysis**: who's over/underperforming

---

## 📦 Setup (VS Code)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the main predictor (terminal output)
```bash
python pl_predictor.py
```

### 3. View predictions in web dashboard 🌐
```bash
python app.py
```
Then open your browser to: **http://localhost:5000**

- 🏆 **Premier League Tab** — Final standings with title/relegation probabilities
- 🏅 **Championship Tab** — Promotion & relegation predictions
- ⚽ **Players Tab** — Golden Boot & assist race projections

### 4. Generate visualizations (5 charts)
```bash
python visualize.py
```

Charts are saved to `outputs/`:
| File | Description |
|------|-------------|
| `pl_standings_chart.png` | PL current vs predicted final table |
| `relegation_probability.png` | Bottom-8 relegation risk bars |
| `xg_scatter.png` | Attack vs Defense xG scatter |
| `golden_boot_race.png` | Top scorer projected totals |
| `championship_promotion.png` | Championship promo probabilities |

---

## 🤖 ML Model Architecture

| Model | Purpose | Weight |
|-------|---------|--------|
| `RandomForestRegressor` (200 trees) | PPG prediction per team | 55% |
| `GradientBoostingRegressor` (150 trees) | Form-adjusted PPG | 45% |
| Monte Carlo (5000 simulations) | Final table probability distribution | — |

**Features used:**
- Points per game (PPG)
- xG differential (for − against)
- Win rate
- Last-5 form points
- xG over/underperformance

---

## 📊 Data Sources (Current as of GW31, April 6, 2026)

- Premier League standings: live SportRadar API + official PL data
- EFL Championship: Wikipedia / EFL official (updated April 3, 2026)
- Player stats: Football365, Premier League official stats, Yahoo Sports
- xG data: Understat / xGStat

---

## 🔴 Relegation Predictions

| Team | Rel. Prob | Status |
|------|-----------|--------|
| Wolverhampton | ~95% | ⬇️ Near-certain |
| Burnley | ~90% | ⬇️ Near-certain |
| West Ham | ~55-65% | ⚠️ Danger zone |

---

## ⬆️ Championship Promotion Picks

| Route | Team | Confidence |
|-------|------|-----------|
| Auto (1st) | Coventry City | 92% |
| Auto (2nd) | Middlesbrough | 68% |
| Playoff winner | Ipswich Town / Wrexham | 50/50 |

---

## 🏆 Player Projections

**Golden Boot:** Erling Haaland — projected ~27-30 goals  
**Top Assists:** Bruno Fernandes — projected ~15-17 assists  
**Best xG:** Haaland (22.8 xG), Gyokeres (15.8 xG)

---

## 🗂 File Structure

```
pl_predictor/
├── pl_predictor.py    ← Main ML engine + terminal output
├── visualize.py       ← Chart generation (5 PNGs)
├── requirements.txt   ← Python dependencies
├── README.md          ← This file
└── outputs/
    ├── pl_predicted_standings.csv
    ├── championship_predicted_standings.csv
    ├── player_predictions.csv
    ├── pl_standings_chart.png
    ├── relegation_probability.png
    ├── xg_scatter.png
    ├── golden_boot_race.png
    └── championship_promotion.png
```

---

> **Disclaimer:** This is a statistical ML model, not guaranteed predictions.  
> Results are based on current-season data and probabilistic simulation.
