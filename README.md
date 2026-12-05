# HUD Buyer Radar

An independent demo by Chirag Kode, built for a BD Lead interview at HUD. It is not an official HUD tool, and no company listed here has been contacted.

**Live page:** see the GitHub Pages link in the About section.

## What it does, in one line

It finds machine learning teams that are likely to need HUD's RL environments and evals **this month**, and tells a salesperson who to contact, why now, and what to say first.

## The idea behind it

Most sales lists are cold: a company name with no reason to call today. This tool only lists a company when there is a **public, dated clue** that it has the problem HUD solves right now. These clues are called "signals". A job post for an "agent evals engineer" is one. A funding round to build AI agents is another.

## How it works, step by step

### 1. Collect: read public sources for buying clues

| Source | What it looks for | Why it means "buyer" |
|---|---|---|
| Hacker News "Who is hiring?" | Job posts that mention RL, evals, benchmarks, post-training or computer-use agents | Hiring for this work means they have budget and the problem today |
| Google News | Companies that launched an AI agent or raised money for one | A live agent needs testing on real tasks, which public benchmarks don't cover |
| GitHub | Company accounts building agent benchmarks or RL environments | They are building this in-house: the "build vs buy" conversation |
| Hugging Face | Teams publishing agent datasets, trajectories or eval sets | They work on agent training or evaluation |
| arXiv | New papers on agent benchmarks and environments | Researchers to follow up with (kept as a separate list) |
| HUD's own SDK on GitHub | People who starred `hud-evals/hud-python` | Warm: they already know HUD (needs a GitHub token) |

### 2. Clean: remove noise

- Merge different spellings of one company, so "acme-ai-labs" and "Acme AI Labs" count once.
- Skip current customers (a simple text file).
- Skip personal GitHub accounts, generic names and badly formatted posts.
- Require at least one **strong** term in a hiring post (RL, evals, benchmark, post-training, computer-use). Posts that only say "AI" or "LLM" are dropped. This cut hiring signals from 64 to 30 in the first live run.

### 3. Score: rank who to call first

Each company gets points:

| Signal | Points | Simple reason |
|---|---|---|
| HUD SDK user | 12 | Already knows the product |
| Hiring | 10 | A job post means budget and pain |
| Launch or funding | 7 | Just shipped or funded an agent |
| Dataset | 6 | Doing agent training or eval work in public |
| Repo | 5 | Building evals in-house |
| Paper | 3 | Research interest (separate list) |

Then two adjustments:

- **Freshness:** full points if the clue is 14 days old or less, 70% up to 30 days, 40% after that. Fresh clues get more replies.
- **More than one source:** +5 points if a company shows up in two or more places, because one clue alone can be noise.

At most two signals of the same type count, so one company with many repos can't dominate.

**Example:** a company hiring for an evals role this week (10 × 100%) that also published an agent dataset (6 × 100%) scores 10 + 6 + 5 = **21**.

### 4. Route: tell the salesperson what to do

Each company in the output gets:

- **A tier:** frontier lab, smaller AI lab, enterprise shipping agents, or agent startup. Frontier labs and big tech are marked "route to founders", because founders own those relationships.
- **Who to contact:** for example, the hiring manager for an evals role, or the engineer who shipped the agent.
- **A proof link:** the job post, article or repo, so anyone can check the clue.
- **A first line for the email,** written for that exact signal.
- **The score maths,** so nothing is a black box.

### 5. Learn: improve every week

After outreach, record replies in `outcomes.csv` (company, signal type, replied 1 or 0). Once there are 20 or more results, the tool raises the weight of signals that get replies and lowers the ones that don't, between half and double the starting weight.

## First live run: 5 December 2026

- About 620 Hacker News job posts read (December and November threads)
- **94 companies** ranked; around 20 scored 10 or more
- 60 recent papers saved for research
- Examples at the top: a company hiring ML engineers in two posts, an agent-browser startup that raised $60M, a testing company that launched a web-app agent

## Run it yourself

```bash
python hud_buyer_radar.py --days 30
python hud_buyer_radar.py --exclude customers.txt --outcomes outcomes.csv
```

Python 3.9+, standard library only, runs in Google Colab. For the SDK-user signal, set a free GitHub token first: `export GITHUB_TOKEN=...` (never commit it).

Outputs: `buyer_targets.csv` (ranked companies), `buyer_targets.json`, `buyer_papers.csv`.

## Limits, stated plainly

- It finds **teams, not people.** A person still needs to find one named engineer per company before outreach.
- Hacker News leans towards US companies.
- GitHub and Hugging Face show account handles, not legal company names.
- The tiers are a rough guess from keywords.
- The weights are a starting guess until real reply data comes in.

## Files

| File | What it is |
|---|---|
| `index.html` | The live results page |
| `hud_buyer_radar.py` | The scraper and scoring engine |
| `buyer_targets.csv` | First live run: 94 ranked companies |
| `buyer_papers.csv` | First live run: 60 papers to research |
