"""
Gradio web interface for bibliometric research analysis.
Combines search, knowledge graph visualization, time-series analysis, and data export.
"""

import sys
import os
import json
import tempfile
from pathlib import Path
from typing import List, Optional

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database_manager import DatabaseManager
from conference_registry import ConferenceRegistry
from knowledge_graph import BibKnowledgeGraph
from timeseries_analysis import BibTimeSeriesAnalyzer

DEFAULT_DB = str(Path(__file__).parent / "test_limited.db")

# Find the best available database
def _find_db():
    base = Path(__file__).parent
    candidates = [
        base / "data" / "conference_papers.db",
        base / "test_limited.db",
        base / "papers_2020_2025.db",
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 1000:
            return str(c)
    return DEFAULT_DB

DB_PATH = _find_db()
registry = ConferenceRegistry()
VENUE_CHOICES = ["All"] + sorted([c.acronym for c in registry.conferences])


def search_papers(query: str, venue: str, year_min: int, year_max: int):
    if not query.strip():
        return pd.DataFrame(), "Please enter a search query."
    try:
        db = DatabaseManager(DB_PATH)
        papers = db.search_papers(query, limit=500)

        if venue and venue != "All":
            papers = [p for p in papers if p.get('venue') == venue]
        papers = [p for p in papers if year_min <= (p.get('year') or 0) <= year_max]

        if not papers:
            return pd.DataFrame(), f"No papers found for '{query}'."

        rows = []
        for p in papers:
            authors = p.get('authors', '')
            if isinstance(authors, str):
                try:
                    authors = ', '.join(json.loads(authors)[:3])
                except (json.JSONDecodeError, TypeError):
                    pass
            rows.append({
                'Title': p.get('title', ''),
                'Authors': authors,
                'Venue': p.get('venue', ''),
                'Year': p.get('year', ''),
                'arXiv': p.get('arxiv_id', ''),
            })
        df = pd.DataFrame(rows)
        return df, f"Found {len(df)} papers."
    except Exception as e:
        return pd.DataFrame(), f"Error: {e}"


def scrape_conferences(conferences_str: str, years_str: str):
    if not conferences_str.strip():
        return "Please specify conferences (e.g., 'neurips, icml')."
    try:
        from conference_scraper import ConferenceScraper
        conferences = [c.strip().upper() for c in conferences_str.split(',')]
        years = [int(y.strip()) for y in years_str.split(',') if y.strip()]
        if not years:
            years = [2023, 2024]

        scraper = ConferenceScraper(db_path=DB_PATH, enable_arxiv=False, rate_limit_delay=1.0)
        total = 0
        messages = []
        for conf in conferences:
            try:
                results = scraper.scrape_conference(conf, years, max_papers=50)
                total += results.get('total_papers', 0)
                messages.append(f"{conf}: {results.get('total_papers', 0)} papers")
            except Exception as e:
                messages.append(f"{conf}: Error - {e}")

        return f"Scraped {total} papers total.\n" + "\n".join(messages)
    except Exception as e:
        return f"Scraping error: {e}"


def build_knowledge_graph(venue: str, graph_type: str):
    try:
        venues = None if venue == "All" else [venue]
        kg = BibKnowledgeGraph(DB_PATH)
        kg.build_graph(venues=venues)
        stats = kg.get_graph_stats()

        fig = kg.to_plotly_figure(graph_type=graph_type.lower().replace(' ', '_').replace('-', ''))

        stats_text = f"Papers: {stats['total_papers']}\n"
        stats_text += f"Co-authorship: {stats['coauthorship_nodes']} authors, {stats['coauthorship_edges']} collaborations\n"
        stats_text += f"Topics: {stats['topic_nodes']} keywords, {stats['topic_edges']} co-occurrences\n"

        authors = kg.get_influential_authors(10)
        if authors:
            stats_text += "\nTop Authors (by network centrality):\n"
            for a in authors[:10]:
                stats_text += f"  {a['author']}: {a['paper_count']} papers, {a['collaborators']} collaborators\n"

        fronts = kg.detect_research_fronts()
        if fronts:
            stats_text += f"\nResearch Fronts ({len(fronts)} detected):\n"
            for f in fronts[:5]:
                stats_text += f"  [{', '.join(f['keywords'][:5])}] (size={f['size']})\n"

        gaps = kg.find_knowledge_gaps(5)
        if gaps:
            stats_text += "\nKnowledge Gaps:\n"
            for g in gaps[:5]:
                stats_text += f"  {g['topic_a']} <-> {g['topic_b']} (distance={g['distance']})\n"

        return fig, stats_text
    except Exception as e:
        empty_fig = go.Figure()
        empty_fig.add_annotation(text=f"Error: {e}", showarrow=False)
        return empty_fig, f"Error: {e}"


def analyze_timeseries(venue: str):
    try:
        venues = None if venue == "All" else [venue]
        ts = BibTimeSeriesAnalyzer(DB_PATH)
        figures = ts.to_plotly_figures(venues)

        pub_fig = figures.get('publication_trends', go.Figure())
        topic_fig = figures.get('topic_trends', go.Figure())

        emerging = ts.detect_emerging_topics(venues)
        declining = ts.detect_declining_topics(venues)

        summary = ""
        if not emerging.empty:
            summary += "Emerging Topics:\n"
            for _, row in emerging.head(10).iterrows():
                summary += f"  {row['keyword']}: +{row['growth_rate']:.0%} growth\n"

        if not declining.empty:
            summary += "\nDeclining Topics:\n"
            for _, row in declining.head(10).iterrows():
                summary += f"  {row['keyword']}: {row['decline_rate']:.0%}\n"

        growth = ts.get_venue_growth(venues)
        if not growth.empty and not growth['avg_growth_rate'].isna().all():
            summary += "\nVenue Growth Rates:\n"
            for _, row in growth.iterrows():
                rate = row['avg_growth_rate']
                if pd.notna(rate):
                    summary += f"  {row['venue']}: {rate:.1%} avg growth ({row['total_papers']} papers)\n"

        if not summary:
            summary = "Not enough multi-year data for trend analysis. Scrape multiple years to see trends."

        return pub_fig, topic_fig, summary
    except Exception as e:
        empty = go.Figure()
        empty.add_annotation(text=f"Error: {e}", showarrow=False)
        return empty, empty, f"Error: {e}"


def export_data(fmt: str, venue: str, year: str):
    try:
        db = DatabaseManager(DB_PATH)
        v = None if venue == "All" else venue
        y = int(year) if year and year.strip() else None

        if v:
            papers = db.get_papers_by_venue(v, y)
        else:
            papers = db.search_papers("", limit=100000)

        if not papers:
            return None, "No papers to export."

        for p in papers:
            if isinstance(p.get('authors'), str):
                try:
                    p['authors'] = json.loads(p['authors'])
                except (json.JSONDecodeError, TypeError):
                    pass

        suffix = '.csv' if fmt == 'CSV' else '.json'
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix='bibm_export_')

        if fmt == 'CSV':
            df = pd.DataFrame(papers)
            if 'authors' in df.columns:
                df['authors'] = df['authors'].apply(lambda x: ', '.join(x) if isinstance(x, list) else str(x))
            df.to_csv(tmp.name, index=False)
        else:
            with open(tmp.name, 'w', encoding='utf-8') as f:
                json.dump(papers, f, indent=2, ensure_ascii=False, default=str)

        return tmp.name, f"Exported {len(papers)} papers as {fmt}."
    except Exception as e:
        return None, f"Export error: {e}"


def get_db_status():
    try:
        db = DatabaseManager(DB_PATH)
        stats = db.get_database_stats()
        text = f"Database: {DB_PATH}\n"
        text += f"Total papers: {stats.get('total_papers', 0):,}\n"
        text += f"Unique venues: {stats.get('unique_venues', 0)}\n"
        text += f"Years covered: {stats.get('years_covered', 0)}\n"
        text += f"Papers with arXiv: {stats.get('papers_with_arxiv', 0):,}\n"
        text += f"Database size: {stats.get('database_size_mb', 0):.1f} MB\n"
        if stats.get('top_venues'):
            text += "\nTop Venues:\n"
            for venue, count in list(stats['top_venues'].items())[:10]:
                text += f"  {venue}: {count:,} papers\n"
        return text
    except Exception as e:
        return f"Error: {e}"


def create_app():
    with gr.Blocks(title="BibM Research Analyzer") as app:
        gr.Markdown("# Bibliometric Research Analyzer\nSearch papers, explore knowledge graphs, analyze trends, and export data.")

        with gr.Tab("Search & Scrape"):
            with gr.Row():
                with gr.Column(scale=2):
                    search_query = gr.Textbox(label="Search Query", placeholder="e.g., transformer, attention, graph neural network")
                    with gr.Row():
                        search_venue = gr.Dropdown(choices=VENUE_CHOICES, value="All", label="Venue Filter")
                        year_min = gr.Number(value=2018, label="Year From", precision=0)
                        year_max = gr.Number(value=2025, label="Year To", precision=0)
                    search_btn = gr.Button("Search Database", variant="primary")
                with gr.Column(scale=1):
                    db_status = gr.Textbox(label="Database Status", lines=10, interactive=False, value=get_db_status())
                    refresh_btn = gr.Button("Refresh Status")

            search_status = gr.Textbox(label="Status", interactive=False)
            search_results = gr.Dataframe(label="Search Results", wrap=True)

            gr.Markdown("### Scrape New Data")
            with gr.Row():
                scrape_confs = gr.Textbox(label="Conferences (comma-separated)", placeholder="neurips, icml, iclr")
                scrape_years = gr.Textbox(label="Years (comma-separated)", placeholder="2023, 2024", value="2023, 2024")
            scrape_btn = gr.Button("Scrape Conferences")
            scrape_status = gr.Textbox(label="Scraping Status", interactive=False)

            search_btn.click(search_papers, inputs=[search_query, search_venue, year_min, year_max], outputs=[search_results, search_status])
            refresh_btn.click(get_db_status, outputs=[db_status])
            scrape_btn.click(scrape_conferences, inputs=[scrape_confs, scrape_years], outputs=[scrape_status])

        with gr.Tab("Knowledge Graph"):
            with gr.Row():
                kg_venue = gr.Dropdown(choices=VENUE_CHOICES, value="All", label="Venue Filter")
                kg_type = gr.Dropdown(choices=["coauthorship", "topic"], value="coauthorship", label="Graph Type")
                kg_btn = gr.Button("Build Knowledge Graph", variant="primary")

            kg_plot = gr.Plot(label="Knowledge Graph")
            kg_stats = gr.Textbox(label="Analysis", lines=20, interactive=False)

            kg_btn.click(build_knowledge_graph, inputs=[kg_venue, kg_type], outputs=[kg_plot, kg_stats])

        with gr.Tab("Time-Series Analysis"):
            with gr.Row():
                ts_venue = gr.Dropdown(choices=VENUE_CHOICES, value="All", label="Venue Filter")
                ts_btn = gr.Button("Analyze Trends", variant="primary")

            pub_plot = gr.Plot(label="Publication Trends")
            topic_plot = gr.Plot(label="Topic Trends")
            ts_summary = gr.Textbox(label="Trend Analysis Summary", lines=15, interactive=False)

            ts_btn.click(analyze_timeseries, inputs=[ts_venue], outputs=[pub_plot, topic_plot, ts_summary])

        with gr.Tab("Export"):
            with gr.Row():
                export_fmt = gr.Dropdown(choices=["CSV", "JSON"], value="CSV", label="Format")
                export_venue = gr.Dropdown(choices=VENUE_CHOICES, value="All", label="Venue Filter")
                export_year = gr.Textbox(label="Year (optional)", placeholder="e.g., 2023")
            export_btn = gr.Button("Export Data", variant="primary")
            export_status = gr.Textbox(label="Export Status", interactive=False)
            export_file = gr.File(label="Download")

            export_btn.click(export_data, inputs=[export_fmt, export_venue, export_year], outputs=[export_file, export_status])

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
