import sqlite3
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

import pandas as pd
import streamlit as st
from model import match_probabilities


DB = Path("football_ai.sqlite3")

LIGLER = {
    "PL": "Premier League",
    "BL1": "Bundesliga",
    "PD": "La Liga",
    "SA": "Serie A",
    "FL1": "Ligue 1",
    "PPL": "Primeira Liga",
    "CL": "UEFA Champions League",
}


st.set_page_config(
    page_title="FOOTBALL INTELLIGENCE AI",
    page_icon="⚽",
    layout="wide"
)


def connect():
    return sqlite3.connect(DB)


def init_db():
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                league TEXT NOT NULL,
