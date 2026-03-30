# Valorant Esports Match Predictor

A Monte Carlo simulation system for predicting VCT match outcomes using historical economy data, map statistics, and player performance.

## Overview

This project simulates Valorant esports series round-by-round using real VCT historical data. It models buy states, economy cycles, map pick/ban phases, and player-level statistics to estimate win probabilities for best-of-3 and best-of-5 series. Results are visualized in a summary dashboard.

## Features

- **Round-by-round economy simulation**: Models PISTOL, ECO, FORCE, BONUS, and FULL buy states with credit carry-over
- **Map pick/ban phase modeling**: Simulates the full veto process to determine which maps are played
- **H2H head-to-head weighting**: Blends direct historical matchup data between two teams into round win probabilities
- **Player stats (ACS/KAST/Clutch)**: Incorporates per-team player performance metrics to adjust round outcomes
- **Recency-weighted historical data**: Applies year-based weights so recent seasons influence predictions more than older ones
- **Visualization dashboard**: Generates matplotlib charts showing series win probabilities and round-by-round breakdowns

## Files

- `SeriesPredictor.py` — Main simulation engine; loads data, builds team profiles, runs Monte Carlo simulations, and produces output charts
- `Champions2025_Sim.py` — Script to simulate the VCT Champions 2025 bracket using SeriesPredictor
- `PredictMatch.py` — Standalone script for predicting a single match between two specified teams
- `Prediction.py` — Helper module with prediction utilities and result formatting

## Requirements

- numpy
- pandas
- matplotlib

Install dependencies with:

```
pip install numpy pandas matplotlib
```

## Usage

```
python SeriesPredictor.py
```

The script requires `valorant-dataset.zip` to be present in the same directory. This zip file contains CSV files with historical VCT match, economy, draft, and player statistics.

## Dataset

The dataset is sourced from the Kaggle VCT (Valorant Champions Tour) dataset, which includes historical match data across VCT seasons from 2021 onward.
