"""
Premier League ML Predictor — Visualizations
=============================================
Run after pl_predictor.py to generate charts.
Requires: pip install matplotlib seaborn pandas numpy
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import os
import sys

# Ensure prints work correctly on Windows consoles
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Add parent dir to path so we can import data
sys.path.insert(0, os.path.dirname(__file__))
from pl_predictor import (
    build_pl_dataframe, build_champ_dataframe,
    simulate_remaining_pl, simulate_championship,
    simulate_player_goals, PLAYER_STATS, PLAYER_COLS
)

# ── Palette ──────────────────────────────────
BG     = "#0a0e1a"
CARD   = "#111827"
ACCENT = "#00d4ff"
GREEN  = "#22c55e"
RED    = "#ef4444"
AMBER  = "#f59e0b"
PURPLE = "#a855f7"
TEXT   = "#e2e8f0"
MUTED  = "#64748b"

PL_PURPLE = "#38003c"
PL_CYAN   = "#00ff85"

def set_dark_style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "text.color": TEXT,
        "grid.color": "#1e293b",
        "grid.alpha": 0.6,
        "font.family": "monospace",
    })

set_dark_style()

def chart_pl_standings(df):
    """Horizontal bar chart — current vs predicted pts."""
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor(BG)
    
    teams = df.index.tolist()[::-1]
    current = [df.loc[t, "Pts"] for t in teams]
    predicted = [df.loc[t, "Pred_Final_Pts"] for t in teams]
    ranks = [df.loc[t, "Pred_Rank"] for t in teams]
    
    y = np.arange(len(teams))
    
    # Color by zone
    colors = []
    for t in teams:
        r = df.loc[t, "Pred_Rank"]
        if r <= 4:   colors.append("#3b82f6")   # UCL blue
        elif r <= 6: colors.append("#f97316")   # UEL orange
        elif r <= 7: colors.append("#eab308")   # UECL yellow
        elif r >= 18:colors.append(RED)          # Relegation
        else:        colors.append(MUTED)
    
    ax.barh(y, current, height=0.5, color="#1e293b", label="Current Pts", zorder=2)
    ax.barh(y, predicted, height=0.35, color=colors, alpha=0.85, label="Predicted Final", zorder=3)
    
    for i, (cur, pred) in enumerate(zip(current, predicted)):
        ax.text(pred + 0.5, i, str(pred), va="center", fontsize=8, color=TEXT)
        ax.text(cur + 0.2, i - 0.18, str(cur), va="center", fontsize=7, color=MUTED)
    
    ax.set_yticks(y)
    ax.set_yticklabels(teams, fontsize=9)
    ax.set_xlabel("Points", fontsize=11)
    ax.set_title("🔵 PREMIER LEAGUE 2025-26 — PREDICTED FINAL STANDINGS", 
                 fontsize=13, color=ACCENT, pad=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.4)
    ax.set_xlim(0, 110)
    
    # Zone legend
    patches = [
        mpatches.Patch(color="#3b82f6", label="Champions League (Top 4)"),
        mpatches.Patch(color="#f97316", label="Europa League (5-6)"),
        mpatches.Patch(color="#eab308", label="Conference League (7)"),
        mpatches.Patch(color=MUTED,     label="Mid-table"),
        mpatches.Patch(color=RED,       label="Relegation (18-20)"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=8, 
              facecolor=CARD, edgecolor=MUTED)
    
    ax.axhline(y=2.5, color=RED, linewidth=1.5, linestyle="--", alpha=0.7)
    ax.text(1, 2.6, "▲ Relegation Zone", color=RED, fontsize=8)
    
    plt.tight_layout()
    plt.savefig("outputs/pl_standings_chart.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/pl_standings_chart.png")

def chart_relegation_probability(df):
    """Bar chart for relegation probabilities."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    bottom8 = df.tail(8)
    teams = bottom8.index.tolist()
    probs = bottom8["Relegation_%"].tolist()
    
    colors = [RED if p > 50 else AMBER if p > 20 else GREEN for p in probs]
    bars = ax.bar(teams, probs, color=colors, edgecolor=BG, linewidth=1.5)
    
    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{p:.1f}%", ha="center", va="bottom", fontsize=10, color=TEXT, fontweight="bold")
    
    ax.axhline(50, color=RED, linestyle="--", linewidth=1.5, alpha=0.8, label="50% threshold")
    ax.set_ylabel("Relegation Probability (%)", fontsize=11)
    ax.set_title("⚠️  RELEGATION PROBABILITY — BOTTOM 8 TEAMS", 
                 fontsize=13, color=RED, pad=12, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9, facecolor=CARD)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.4)
    
    plt.tight_layout()
    plt.savefig("outputs/relegation_probability.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/relegation_probability.png")

def chart_xg_scatter(df):
    """Scatter: xG for vs xG against."""
    fig, ax = plt.subplots(figsize=(13, 9))
    
    for team, row in df.iterrows():
        x = row["xG_for"]
        y = row["xG_against"]
        r = row["Pred_Rank"]
        
        if r <= 4:   c = "#3b82f6"
        elif r >= 18: c = RED
        else:         c = MUTED
        
        ax.scatter(x, y, s=200, color=c, alpha=0.85, edgecolors=BG, linewidth=1.5, zorder=3)
        ax.annotate(team, (x, y), textcoords="offset points", xytext=(6, 3),
                    fontsize=7.5, color=TEXT)
    
    # Diagonal reference line (equal xG)
    lim = max(df["xG_for"].max(), df["xG_against"].max()) + 5
    ax.plot([0, lim], [0, lim], color=MUTED, linestyle="--", linewidth=1, alpha=0.5, label="xG parity line")
    
    ax.fill_between([0, lim], [0, 0], [0, lim], alpha=0.04, color=GREEN)   # below = better defense
    ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.04, color=RED)  # above = worse defense
    
    ax.set_xlabel("xG For (Attacking Quality)", fontsize=11)
    ax.set_ylabel("xG Against (Defensive Vulnerability)", fontsize=11)
    ax.set_title("📊  PREMIER LEAGUE xG SCATTER — ATTACK vs DEFENSE", 
                 fontsize=13, color=ACCENT, pad=12, fontweight="bold")
    ax.legend(fontsize=9, facecolor=CARD)
    ax.grid(alpha=0.3)
    
    patches = [
        mpatches.Patch(color="#3b82f6", label="Top 4"),
        mpatches.Patch(color=RED,       label="Relegation Zone"),
        mpatches.Patch(color=MUTED,     label="Mid-table"),
    ]
    ax.legend(handles=patches, fontsize=9, facecolor=CARD, edgecolor=MUTED)
    
    plt.tight_layout()
    plt.savefig("outputs/xg_scatter.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/xg_scatter.png")

def chart_golden_boot(df_players):
    """Bar chart: projected goals race."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    top10 = df_players.drop_duplicates("Player").nlargest(10, "Pred_Goals")
    players = top10["Player"].tolist()
    goals_now = top10["Goals_Now"].tolist()
    goals_add = (top10["Pred_Goals"] - top10["Goals_Now"]).tolist()
    xg = top10["Pred_xG"].tolist()
    
    y = np.arange(len(players))
    ax.barh(y, goals_now, height=0.5, color=PURPLE, label="Goals so far", alpha=0.9, zorder=2)
    ax.barh(y, goals_add, height=0.5, left=goals_now, color=ACCENT, label="Projected additions", alpha=0.8, zorder=3)
    
    # xG line
    ax.scatter(xg, y, color=AMBER, s=100, zorder=4, marker="D", label="Projected xG (final)")
    
    for i, (g, ga, xg_val) in enumerate(zip(goals_now, goals_add, xg)):
        total = g + ga
        ax.text(total + 0.3, i, str(total), va="center", fontsize=9, color=TEXT, fontweight="bold")
    
    ax.set_yticks(y)
    ax.set_yticklabels(players, fontsize=9)
    ax.set_xlabel("Goals", fontsize=11)
    ax.set_title("🏆  GOLDEN BOOT RACE 2025-26 — PROJECTED FINAL TOTALS", 
                 fontsize=13, color=AMBER, pad=12, fontweight="bold")
    ax.legend(fontsize=9, facecolor=CARD)
    ax.grid(axis="x", alpha=0.4)
    ax.set_xlim(0, 38)
    
    plt.tight_layout()
    plt.savefig("outputs/golden_boot_race.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/golden_boot_race.png")


def chart_assists_race(df_players):
    """Bar chart: projected assists race."""
    fig, ax = plt.subplots(figsize=(12, 6))

    top10 = df_players.drop_duplicates("Player").nlargest(10, "Pred_Assists")
    players = top10["Player"].tolist()
    assists_now = top10["Assists_Now"].tolist()
    assists_add = (top10["Pred_Assists"] - top10["Assists_Now"]).tolist()
    xg = top10["Pred_xG"].tolist()

    y = np.arange(len(players))
    ax.barh(y, assists_now, height=0.5, color=ACCENT, label="Assists so far", alpha=0.95, zorder=2)
    ax.barh(y, assists_add, height=0.4, left=assists_now, color=PL_CYAN, label="Projected additions", alpha=0.9, zorder=3)
    ax.scatter(xg, y, color=AMBER, s=110, zorder=4, marker="D", label="Projected xG (final)")

    for i, (a, aa, xg_val) in enumerate(zip(assists_now, assists_add, xg)):
        total = a + aa
        ax.text(total + 0.2, i, str(total), va="center", fontsize=9, color=TEXT, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(players, fontsize=9)
    ax.set_xlabel("Assists", fontsize=11)
    ax.set_title("🎯  ASSISTS RACE 2025-26 — PROJECTED FINAL TOTALS", 
                 fontsize=13, color=ACCENT, pad=12, fontweight="bold")
    ax.legend(fontsize=9, facecolor=CARD)
    ax.grid(axis="x", alpha=0.4)
    ax.set_xlim(0, max([a + aa for a, aa in zip(assists_now, assists_add)]) + 6)

    plt.tight_layout()
    plt.savefig("outputs/assists_race.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/assists_race.png")


def chart_championship_promo(df_champ):
    """Championship promotion probability chart."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    top12 = df_champ.head(12)
    teams = top12.index.tolist()
    auto   = top12["AutoPromo_%"].tolist()
    play   = top12["Playoff_%"].tolist()
    
    y = np.arange(len(teams))
    ax.barh(y, auto, height=0.4, color=GREEN, label="Auto Promotion %", alpha=0.9, zorder=2)
    ax.barh(y, play, height=0.4, left=auto, color=AMBER, label="Playoff Spot %", alpha=0.8, zorder=3)
    
    for i, (a, p) in enumerate(zip(auto, play)):
        total = a + p
        if total > 5:
            ax.text(total + 0.5, i, f"{total:.0f}%", va="center", fontsize=8.5, color=TEXT)
    
    ax.set_yticks(y)
    ax.set_yticklabels(teams, fontsize=9)
    ax.set_xlabel("Probability (%)", fontsize=11)
    ax.set_title("⬆️  EFL CHAMPIONSHIP 2025-26 — PROMOTION PROBABILITY", 
                 fontsize=13, color=GREEN, pad=12, fontweight="bold")
    ax.legend(fontsize=10, facecolor=CARD)
    ax.grid(axis="x", alpha=0.4)
    ax.set_xlim(0, 120)
    
    plt.tight_layout()
    plt.savefig("outputs/championship_promotion.png", dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("  ✅ Saved: outputs/championship_promotion.png")

def main():
    print("\n" + "=" * 60)
    print("  🎨 GENERATING VISUALIZATIONS...")
    print("=" * 60)
    
    os.makedirs("outputs", exist_ok=True)
    
    df_pl = build_pl_dataframe()
    df_champ = build_champ_dataframe()
    df_players_raw = pd.DataFrame(PLAYER_STATS, columns=PLAYER_COLS)
    
    print("  ⏳ Running simulations...")
    df_pl_pred = simulate_remaining_pl(df_pl)
    df_champ_pred = simulate_championship(df_champ)
    df_players_pred = simulate_player_goals(df_players_raw)
    
    print("  🖼️  Generating 6 charts...")
    chart_pl_standings(df_pl_pred)
    chart_relegation_probability(df_pl_pred)
    chart_xg_scatter(df_pl_pred)
    chart_golden_boot(df_players_pred)
    chart_assists_race(df_players_pred)
    chart_championship_promo(df_champ_pred)
    
    print("\n  ✅ All charts saved to outputs/ folder!")
    print("  Open them in VS Code with the Image Preview extension.\n")

if __name__ == "__main__":
    main()
