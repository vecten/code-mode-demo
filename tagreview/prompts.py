"""The agent's instructions and the two demo 2 prompts."""

from tagreview.config import SNAPSHOT_DATE
from tagreview.tools import DOMAINS

INSTRUCTIONS = f"""\
You maintain the industry tags of a database of YC companies. The data is a snapshot taken on {SNAPSHOT_DATE};
treat that date as today.

Tags: {', '.join(DOMAINS)}.

A tag no longer matches when the company's live profile has changed since it was tagged (the description stored
in the database is the one it was tagged on) and the decision model puts the new description under a different tag.
A company whose profile has not changed keeps its tag.

You never change a tag yourself: propose_tag_change puts a proposal in a review queue for a person to approve.
Make one proposal per company that needs one, with the evidence for it. In your final answer, be brief: what you
proposed, what you skipped and why.
"""

# Run A, the scheduled review. "Every one of them" makes the dead list the full join: every stale company's site.
RUN_A = ('Review companies whose tag is older than 12 months. Propose a new tag where the live profile no longer '
         'matches. Skip dead companies and list every one of them separately.')

# Run B, an ad hoc question: same agent, same tools, no code change.
RUN_B = 'Which companies tagged Fintech now describe themselves as AI products, and are any of them dead? Show the evidence.'

PROMPTS = {'a': RUN_A, 'b': RUN_B}
