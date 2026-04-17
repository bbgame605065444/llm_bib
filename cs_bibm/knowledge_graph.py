"""
Knowledge Graph module for bibliometric analysis.
Builds and analyzes graphs from paper metadata: co-authorship, topic co-occurrence, venue networks.
"""

import sqlite3
import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple, Any

import networkx as nx
import plotly.graph_objects as go

STOP_WORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has',
    'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was',
    'were', 'will', 'with', 'this', 'but', 'they', 'have', 'had', 'what',
    'when', 'where', 'who', 'which', 'their', 'can', 'all', 'been', 'one',
    'do', 'does', 'did', 'not', 'we', 'our', 'us', 'via', 'using', 'based',
    'new', 'method', 'approach', 'towards', 'through', 'how', 'why', 'more',
}


class BibKnowledgeGraph:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.graph = nx.Graph()
        self.papers = []

    def _load_papers(self, venues: List[str] = None, years: List[int] = None) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            query = "SELECT * FROM papers WHERE 1=1"
            params = []
            if venues:
                placeholders = ','.join('?' for _ in venues)
                query += f" AND venue IN ({placeholders})"
                params.extend(venues)
            if years:
                placeholders = ','.join('?' for _ in years)
                query += f" AND year IN ({placeholders})"
                params.extend(years)

            cursor.execute(query, params)
            rows = [dict(r) for r in cursor.fetchall()]

        for paper in rows:
            if isinstance(paper.get('authors'), str):
                try:
                    paper['authors'] = json.loads(paper['authors'])
                except (json.JSONDecodeError, TypeError):
                    paper['authors'] = []
            if isinstance(paper.get('keywords'), str):
                try:
                    paper['keywords'] = json.loads(paper['keywords'])
                except (json.JSONDecodeError, TypeError):
                    paper['keywords'] = []
        return rows

    def _extract_title_keywords(self, title: str, top_n: int = 5) -> List[str]:
        words = re.sub(r'[^\w\s]', ' ', title.lower()).split()
        return [w for w in words if len(w) > 2 and w not in STOP_WORDS][:top_n]

    def build_graph(self, venues: List[str] = None, years: List[int] = None):
        self.papers = self._load_papers(venues, years)
        self.graph = nx.Graph()

        for paper in self.papers:
            title = paper.get('title', '')
            authors = paper.get('authors') or []
            venue = paper.get('venue', 'Unknown')
            year = paper.get('year', 0)
            keywords = paper.get('keywords') or []
            if not keywords:
                keywords = self._extract_title_keywords(title)

            # Normalize author names: strip trailing numeric IDs like "0001"
            clean_authors = []
            for a in authors:
                name = re.sub(r'\s+\d{4}$', '', a).strip()
                if name:
                    clean_authors.append(name)

            # Add co-authorship edges
            for i, a1 in enumerate(clean_authors):
                self.graph.add_node(a1, type='author')
                for a2 in clean_authors[i + 1:]:
                    self.graph.add_node(a2, type='author')
                    if self.graph.has_edge(a1, a2):
                        self.graph[a1][a2]['weight'] += 1
                    else:
                        self.graph.add_edge(a1, a2, weight=1, relation='co_author')

    def get_coauthorship_network(self, min_weight: int = 1) -> nx.Graph:
        subgraph_nodes = set()
        for u, v, d in self.graph.edges(data=True):
            if d.get('relation') == 'co_author' and d.get('weight', 1) >= min_weight:
                subgraph_nodes.add(u)
                subgraph_nodes.add(v)
        return self.graph.subgraph(subgraph_nodes).copy()

    def get_topic_network(self, min_cooccurrence: int = 2) -> nx.Graph:
        """Build keyword co-occurrence graph from paper titles/keywords."""
        cooccurrence = Counter()
        keyword_counts = Counter()

        for paper in self.papers:
            keywords = paper.get('keywords', [])
            if not keywords:
                keywords = self._extract_title_keywords(paper.get('title', ''))
            for kw in keywords:
                keyword_counts[kw] += 1
            for i, k1 in enumerate(keywords):
                for k2 in keywords[i + 1:]:
                    pair = tuple(sorted([k1, k2]))
                    cooccurrence[pair] += 1

        G = nx.Graph()
        for (k1, k2), count in cooccurrence.items():
            if count >= min_cooccurrence:
                G.add_node(k1, type='keyword', count=keyword_counts[k1])
                G.add_node(k2, type='keyword', count=keyword_counts[k2])
                G.add_edge(k1, k2, weight=count)
        return G

    def detect_research_fronts(self, min_cluster_size: int = 3) -> List[Dict]:
        topic_graph = self.get_topic_network(min_cooccurrence=2)
        if len(topic_graph) == 0:
            return []

        communities = nx.community.label_propagation_communities(topic_graph)
        fronts = []
        for community in communities:
            if len(community) >= min_cluster_size:
                subg = topic_graph.subgraph(community)
                keywords = sorted(community, key=lambda n: topic_graph.degree(n, weight='weight'), reverse=True)
                fronts.append({
                    'keywords': keywords[:10],
                    'size': len(community),
                    'density': nx.density(subg),
                    'total_weight': sum(d['weight'] for _, _, d in subg.edges(data=True)),
                })
        return sorted(fronts, key=lambda x: x['total_weight'], reverse=True)

    def find_knowledge_gaps(self, top_n: int = 10) -> List[Dict]:
        """Find weakly connected keyword pairs that could represent research gaps."""
        topic_graph = self.get_topic_network(min_cooccurrence=1)
        if len(topic_graph) < 5:
            return []

        high_degree_nodes = sorted(topic_graph.nodes(), key=lambda n: topic_graph.degree(n), reverse=True)[:50]
        gaps = []
        for i, n1 in enumerate(high_degree_nodes):
            for n2 in high_degree_nodes[i + 1:]:
                if not topic_graph.has_edge(n1, n2):
                    try:
                        path_len = nx.shortest_path_length(topic_graph, n1, n2)
                        if path_len >= 3:
                            gaps.append({
                                'topic_a': n1,
                                'topic_b': n2,
                                'distance': path_len,
                                'degree_a': topic_graph.degree(n1),
                                'degree_b': topic_graph.degree(n2),
                            })
                    except nx.NetworkXNoPath:
                        gaps.append({
                            'topic_a': n1,
                            'topic_b': n2,
                            'distance': float('inf'),
                            'degree_a': topic_graph.degree(n1),
                            'degree_b': topic_graph.degree(n2),
                        })
        gaps.sort(key=lambda x: (x['degree_a'] + x['degree_b']), reverse=True)
        return gaps[:top_n]

    def get_influential_authors(self, top_n: int = 20) -> List[Dict]:
        coauthor_net = self.get_coauthorship_network()
        if len(coauthor_net) == 0:
            return []

        degree_cent = nx.degree_centrality(coauthor_net)
        betweenness = nx.betweenness_centrality(coauthor_net) if len(coauthor_net) < 5000 else {}

        author_papers = Counter()
        for paper in self.papers:
            for a in (paper.get('authors') or []):
                name = re.sub(r'\s+\d{4}$', '', a).strip()
                author_papers[name] += 1

        results = []
        for author in sorted(degree_cent, key=degree_cent.get, reverse=True)[:top_n]:
            results.append({
                'author': author,
                'degree_centrality': round(degree_cent.get(author, 0), 4),
                'betweenness_centrality': round(betweenness.get(author, 0), 4),
                'paper_count': author_papers.get(author, 0),
                'collaborators': coauthor_net.degree(author),
            })
        return results

    def get_graph_stats(self) -> Dict[str, Any]:
        coauthor_net = self.get_coauthorship_network()
        topic_net = self.get_topic_network()
        return {
            'total_papers': len(self.papers),
            'coauthorship_nodes': coauthor_net.number_of_nodes(),
            'coauthorship_edges': coauthor_net.number_of_edges(),
            'coauthorship_density': round(nx.density(coauthor_net), 6) if len(coauthor_net) > 0 else 0,
            'topic_nodes': topic_net.number_of_nodes(),
            'topic_edges': topic_net.number_of_edges(),
            'topic_density': round(nx.density(topic_net), 6) if len(topic_net) > 0 else 0,
        }

    def to_plotly_figure(self, graph_type: str = 'coauthorship', max_nodes: int = 150) -> go.Figure:
        if graph_type == 'coauthorship':
            G = self.get_coauthorship_network(min_weight=2)
        else:
            G = self.get_topic_network(min_cooccurrence=2)

        if len(G) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No data to display", showarrow=False, font=dict(size=20))
            return fig

        # Keep only top nodes by degree
        if len(G) > max_nodes:
            top_nodes = sorted(G.nodes(), key=lambda n: G.degree(n, weight='weight'), reverse=True)[:max_nodes]
            G = G.subgraph(top_nodes).copy()

        pos = nx.spring_layout(G, k=1.5 / (len(G) ** 0.5), iterations=50, seed=42)

        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines',
                                line=dict(width=0.5, color='#888'), hoverinfo='none')

        node_x = [pos[n][0] for n in G.nodes()]
        node_y = [pos[n][1] for n in G.nodes()]
        node_text = [f"{n}<br>Connections: {G.degree(n)}" for n in G.nodes()]
        node_size = [min(5 + G.degree(n, weight='weight') * 2, 40) for n in G.nodes()]
        node_color = [G.degree(n, weight='weight') for n in G.nodes()]

        node_trace = go.Scatter(
            x=node_x, y=node_y, mode='markers+text',
            text=[n if G.degree(n) > 3 else '' for n in G.nodes()],
            textposition='top center', textfont=dict(size=8),
            hovertext=node_text, hoverinfo='text',
            marker=dict(size=node_size, color=node_color, colorscale='YlOrRd',
                        showscale=True, colorbar=dict(title='Connections'), line=dict(width=0.5, color='white')))

        title = 'Co-authorship Network' if graph_type == 'coauthorship' else 'Topic Co-occurrence Network'
        fig = go.Figure(data=[edge_trace, node_trace],
                        layout=go.Layout(title=title, showlegend=False, hovermode='closest',
                                         xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                         yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                         margin=dict(b=20, l=5, r=5, t=40)))
        return fig
