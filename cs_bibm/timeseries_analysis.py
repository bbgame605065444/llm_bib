"""
Time-series analysis module for bibliometric data.
Tracks publication trends, topic emergence/decay, and venue growth.
"""

import sqlite3
import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Any

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

STOP_WORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has',
    'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was',
    'were', 'will', 'with', 'this', 'but', 'they', 'have', 'had', 'what',
    'when', 'where', 'who', 'which', 'their', 'can', 'all', 'been', 'one',
    'do', 'does', 'did', 'not', 'we', 'our', 'us', 'via', 'using', 'based',
    'new', 'method', 'approach', 'towards', 'through', 'how', 'why', 'more',
}


class BibTimeSeriesAnalyzer:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _load_papers(self, venues: List[str] = None, years: List[int] = None) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            query = "SELECT title, authors, venue, year, keywords, arxiv_id, citation_count FROM papers WHERE year IS NOT NULL"
            params = []
            if venues:
                placeholders = ','.join('?' for _ in venues)
                query += f" AND venue IN ({placeholders})"
                params.extend(venues)
            if years:
                placeholders = ','.join('?' for _ in years)
                query += f" AND year IN ({placeholders})"
                params.extend(years)
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def _extract_keywords(self, title: str) -> List[str]:
        words = re.sub(r'[^\w\s]', ' ', title.lower()).split()
        return [w for w in words if len(w) > 2 and w not in STOP_WORDS]

    def get_publication_trends(self, venues: List[str] = None) -> pd.DataFrame:
        df = self._load_papers(venues=venues)
        if df.empty:
            return pd.DataFrame()
        trend = df.groupby(['year', 'venue']).size().reset_index(name='count')
        return trend.sort_values(['venue', 'year'])

    def get_topic_trends(self, venues: List[str] = None, top_n: int = 15) -> pd.DataFrame:
        df = self._load_papers(venues=venues)
        if df.empty:
            return pd.DataFrame()

        records = []
        for _, row in df.iterrows():
            kws = []
            if row.get('keywords') and row['keywords'] != '[]':
                try:
                    kws = json.loads(row['keywords'])
                except (json.JSONDecodeError, TypeError):
                    pass
            if not kws:
                kws = self._extract_keywords(str(row.get('title', '')))
            for kw in kws:
                records.append({'year': row['year'], 'keyword': kw})

        if not records:
            return pd.DataFrame()
        kw_df = pd.DataFrame(records)

        # Keep only top_n keywords by total frequency
        top_kws = kw_df['keyword'].value_counts().head(top_n).index.tolist()
        kw_df = kw_df[kw_df['keyword'].isin(top_kws)]

        trend = kw_df.groupby(['year', 'keyword']).size().reset_index(name='count')
        return trend.sort_values(['keyword', 'year'])

    def get_venue_growth(self, venues: List[str] = None) -> pd.DataFrame:
        trends = self.get_publication_trends(venues)
        if trends.empty:
            return pd.DataFrame()

        pivot = trends.pivot(index='year', columns='venue', values='count').fillna(0)
        growth = pivot.pct_change().iloc[1:]  # skip first row (NaN)
        growth_records = []
        for venue in growth.columns:
            avg_growth = growth[venue].mean()
            latest_growth = growth[venue].iloc[-1] if len(growth) > 0 else 0
            growth_records.append({
                'venue': venue,
                'avg_growth_rate': round(avg_growth, 3),
                'latest_growth_rate': round(latest_growth, 3),
                'total_papers': int(pivot[venue].sum()),
            })
        return pd.DataFrame(growth_records).sort_values('avg_growth_rate', ascending=False)

    def detect_emerging_topics(self, venues: List[str] = None, min_growth_rate: float = 0.3, top_n: int = 20) -> pd.DataFrame:
        topic_trends = self.get_topic_trends(venues, top_n=50)
        if topic_trends.empty:
            return pd.DataFrame()

        pivot = topic_trends.pivot(index='year', columns='keyword', values='count').fillna(0)
        if len(pivot) < 2:
            return pd.DataFrame()

        results = []
        for kw in pivot.columns:
            series = pivot[kw]
            if series.sum() < 3:
                continue
            half = len(series) // 2
            first_half = series.iloc[:max(half, 1)].mean()
            second_half = series.iloc[max(half, 1):].mean()
            if first_half > 0:
                growth = (second_half - first_half) / first_half
            elif second_half > 0:
                growth = 1.0
            else:
                growth = 0.0

            if growth >= min_growth_rate:
                results.append({
                    'keyword': kw,
                    'growth_rate': round(growth, 3),
                    'recent_count': int(second_half),
                    'early_count': int(first_half),
                    'total': int(series.sum()),
                    'trend': 'emerging'
                })

        return pd.DataFrame(results).sort_values('growth_rate', ascending=False).head(top_n)

    def detect_declining_topics(self, venues: List[str] = None, max_decline_rate: float = -0.2, top_n: int = 20) -> pd.DataFrame:
        topic_trends = self.get_topic_trends(venues, top_n=50)
        if topic_trends.empty:
            return pd.DataFrame()

        pivot = topic_trends.pivot(index='year', columns='keyword', values='count').fillna(0)
        if len(pivot) < 2:
            return pd.DataFrame()

        results = []
        for kw in pivot.columns:
            series = pivot[kw]
            if series.sum() < 3:
                continue
            half = len(series) // 2
            first_half = series.iloc[:max(half, 1)].mean()
            second_half = series.iloc[max(half, 1):].mean()
            if first_half > 0:
                growth = (second_half - first_half) / first_half
            else:
                growth = 0.0

            if growth <= max_decline_rate:
                results.append({
                    'keyword': kw,
                    'decline_rate': round(growth, 3),
                    'recent_count': int(second_half),
                    'early_count': int(first_half),
                    'total': int(series.sum()),
                    'trend': 'declining'
                })

        return pd.DataFrame(results).sort_values('decline_rate').head(top_n)

    def forecast_trend(self, series: pd.Series, periods: int = 2, alpha: float = 0.3) -> pd.Series:
        """Simple exponential smoothing forecast."""
        if len(series) < 2:
            return pd.Series(dtype=float)
        values = series.values.astype(float)
        smoothed = [values[0]]
        for v in values[1:]:
            smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])

        forecasts = []
        last = smoothed[-1]
        for _ in range(periods):
            forecasts.append(last)

        last_year = series.index[-1]
        forecast_index = [last_year + i + 1 for i in range(periods)]
        return pd.Series(forecasts, index=forecast_index)

    def to_plotly_figures(self, venues: List[str] = None) -> Dict[str, go.Figure]:
        figures = {}

        # Publication trends
        trends = self.get_publication_trends(venues)
        if not trends.empty:
            fig = go.Figure()
            for venue in trends['venue'].unique():
                vdata = trends[trends['venue'] == venue]
                fig.add_trace(go.Scatter(x=vdata['year'], y=vdata['count'],
                                         mode='lines+markers', name=venue))
            fig.update_layout(title='Publication Trends by Venue', xaxis_title='Year',
                              yaxis_title='Paper Count', hovermode='x unified')
            figures['publication_trends'] = fig

        # Topic trends
        topic_trends = self.get_topic_trends(venues, top_n=10)
        if not topic_trends.empty:
            fig = go.Figure()
            for kw in topic_trends['keyword'].unique():
                kdata = topic_trends[topic_trends['keyword'] == kw]
                fig.add_trace(go.Scatter(x=kdata['year'], y=kdata['count'],
                                         mode='lines+markers', name=kw))
            fig.update_layout(title='Top Keyword Trends Over Time', xaxis_title='Year',
                              yaxis_title='Frequency', hovermode='x unified')
            figures['topic_trends'] = fig

        # Venue growth comparison
        growth = self.get_venue_growth(venues)
        if not growth.empty:
            fig = go.Figure(data=[
                go.Bar(x=growth['venue'], y=growth['avg_growth_rate'],
                       text=[f"{v:.1%}" for v in growth['avg_growth_rate']],
                       textposition='outside')
            ])
            fig.update_layout(title='Average Venue Growth Rate', xaxis_title='Venue',
                              yaxis_title='Growth Rate', yaxis_tickformat='.0%')
            figures['venue_growth'] = fig

        return figures
