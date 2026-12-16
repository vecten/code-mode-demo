"""Tool code shared by the MCP server (demo 1), the tag review agent (demo 2) and the ground-truth scripts.

Demo 1: `score` (asks Jev a yes/no question, returns P(yes)) and `site_status`.
Demo 2: `query_companies`, `fetch_live_profile`, `site_status`, `classify_domain` and `propose_tag_change`.
"""

from tagreview.tools import jev
from tagreview.tools.classify import DOMAINS, classify_domain
from tagreview.tools.companies import fetch_live_profile, query_companies
from tagreview.tools.review_queue import propose_tag_change, read_queue
from tagreview.tools.scoring import ascore, p_yes, question, score
from tagreview.tools.sites import normalise_url, site_status

__all__ = ['DOMAINS', 'ascore', 'classify_domain', 'fetch_live_profile', 'jev', 'normalise_url', 'p_yes',
           'propose_tag_change', 'query_companies', 'question', 'read_queue', 'score', 'site_status']
