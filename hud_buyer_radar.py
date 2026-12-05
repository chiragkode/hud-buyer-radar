#!/usr/bin/env python3
"""
HUD Buyer Radar: finds ML teams likely to buy HUD (RL environments, evals,
tasksets) this month, scores them with an auditable formula, and writes a
ranked list with a first line for each signal.

Standard library only. Runs in Google Colab or any Python 3.9+.

  python hud_buyer_radar.py                       # last 30 days, all sources
  python hud_buyer_radar.py --days 14             # fresher window
  python hud_buyer_radar.py --exclude customers.txt --outcomes outcomes.csv
  python hud_buyer_radar.py --mock fixtures/      # offline test

Optional: set GITHUB_TOKEN (a free personal token) for the SDK-user signal and
higher GitHub rate limits.

Pipeline (as in the interview deck):
  1 Collect  HN "Who is hiring", product launches and funding news, Hugging
             Face datasets, GitHub repos, arXiv papers, HUD SDK stargazers.
  2 Clean    merge name variants, drop duplicates, skip customers.
  3 Score    weight x freshness, +5 when seen in two or more sources.
  4 Route    ranked CSV/JSON with tier, persona and a first line per signal.
  5 Learn    reweight signal types from last week's replies (--outcomes).

Every row is a candidate. Check the proof link and name one engineer before
anything is sent.
"""
import argparse, csv, datetime as dt, email.utils, html, json, math, os, re, sys, time
import urllib.parse, urllib.request
import xml.etree.ElementTree as ET

NOW = dt.datetime.now(dt.timezone.utc)

# ---------------------------------------------------------------- weights ----
# Deck weights: hiring 10, dataset 6, repo 5, paper 3. Added: SDK user 12
# (warm, strongest), launch or funding 7. All are guesses until --outcomes
# has a few weeks of replies.
WEIGHTS = {"SDK_USER": 12, "HIRING": 10, "LAUNCH": 7, "DATASET": 6, "REPO": 5, "PAPER": 3}
MULTI_SOURCE_BONUS = 5
FRESH = [(14, 1.0), (30, 0.7)]          # days -> multiplier; older = 0.4
OLD = 0.4

# What a buyer looks like in text. Two hits needed for a hiring post to count.
KEYWORDS = [
    r"reinforcement learning", r"\brl\b", r"rlhf", r"rlaif", r"post-?training", r"\bevals?\b",
    r"evaluation", r"benchmark", r"\bagents?\b", r"agentic", r"computer[- ]use", r"browser[- ]use",
    r"tool[- ]use", r"reward model", r"\bgrpo\b", r"\bppo\b", r"fine-?tun", r"\bllm\b",
    r"environment", r"trajector", r"swe-?bench", r"web ?arena", r"osworld",
]
KW = [re.compile(k, re.I) for k in KEYWORDS]
# A hiring post must also name the actual work HUD supports, not just "AI" or "LLM".
STRONG = re.compile(r"reinforcement learning|\brl\b|rlhf|rlaif|post-?training|\bevals?\b|evaluation (?:harness|framework|infra)|"
                    r"benchmark|reward model|\bgrpo\b|rl environment|computer[- ]use|browser[- ]use|swe-?bench|"
                    r"agent (?:evaluation|reliability|testing)|model evaluation|llm evaluation", re.I)

FRONTIER = {"openai", "anthropic", "google deepmind", "deepmind", "google", "meta", "xai",
            "mistral", "microsoft", "amazon", "nvidia", "apple", "cohere",
            # big-tech orgs that publish on Hugging Face and GitHub under other names
            "qwen", "alibaba", "meta-llama", "facebook", "facebookresearch", "google-research",
            "microsoft-research", "salesforce", "ibm", "ibm-granite", "deepseek-ai", "tencent", "bytedance"}
ENTERPRISE_HINTS = r"fintech|bank|insurance|saas|crm|e-?commerce|retail|logistics|healthcare|legal|support|automation|workflow|enterprise"
RESEARCH_HINTS = r"\blab\b|labs\b|research|post-?training|foundation model|model training|alignment"

# Not companies: hosting platforms, universities and generic words.
NOT_COMPANY = {"small company", "stealth startup", "stealth ai startup", "confidential", "huggingface", "hugging face", "github", "arxiv", "remote", "anywhere", "usa",
               "us", "full-time", "hiring", "stealth", "various", "multiple", "n/a", "none"}

PERSONA = {
    "SDK_USER": "The engineer who starred or forked the SDK, then their ML lead",
    "HIRING": "Hiring manager for the RL / evals / post-training role",
    "LAUNCH": "Head of AI or the engineering lead who shipped the agent",
    "DATASET": "Dataset author, then their research lead",
    "REPO": "Repo maintainer, then their ML lead",
    "PAPER": "First or last author on the paper",
}

OPENER = {
    "SDK_USER": "Saw someone on your team starred hud-python. Happy to set up one environment for {company}'s real workflow so you can see a score move, no slides.",
    "HIRING": "Saw {company} is hiring for {topic}. Most teams I talk to run public benchmarks that don't look like their real tasks, then build graders by hand. HUD gives you sandboxed copies of the apps your agent uses, with tasks and graders, run in parallel.",
    "LAUNCH": "Saw the news that {company} {topic}. Once an agent is live, public benchmarks stop telling you much. HUD builds environments that copy your own product, so you can test and train on the tasks your users actually do.",
    "DATASET": "Saw your dataset {topic}. If you're turning trajectories into evals or RL, HUD runs those tasks as environments with graders at scale, so you don't build the harness yourself.",
    "REPO": "Saw {topic}. If you're building agent evals in-house, HUD's open-source SDK covers the environment and grader plumbing, and the platform runs thousands of rollouts in parallel.",
    "PAPER": "Read your paper {topic}. Curious how you're running evals beyond the public benchmarks. HUD turns real software into environments with graders, which may save the harness work for the follow-up.",
}

UA = {"User-Agent": "Mozilla/5.0 hud-buyer-radar"}


# ------------------------------------------------------------- utilities ----
def fetch(url, accept="application/json", retries=2, headers=None):
    h = dict(UA, Accept=accept, **(headers or {}))
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=25) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # network, 403, 429: wait and retry, then give up
            if attempt == retries:
                print(f"  ! {url[:80]}... {e.__class__.__name__}: {e}", file=sys.stderr)
                return None
            time.sleep(2 * (attempt + 1))


def fetch_json(url, headers=None):
    t = fetch(url, headers=headers)
    try:
        return json.loads(t) if t else None
    except json.JSONDecodeError:
        return None


def parse_date(v):
    if not v:
        return None
    if isinstance(v, (int, float)):
        return dt.datetime.fromtimestamp(v, dt.timezone.utc)
    try:
        d = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        try:
            return email.utils.parsedate_to_datetime(v)
        except (TypeError, ValueError):
            return None


def freshness(when):
    if not when:
        return OLD
    age = (NOW - when).days
    for limit, mult in FRESH:
        if age <= limit:
            return mult
    return OLD


def keyword_hits(text):
    return [k.pattern for k in KW if k.search(text or "")]


def clean_name(name):
    name = html.unescape(re.sub(r"<[^>]+>", " ", name or "")).strip(" -|:,.()[]\"'")
    name = re.sub(r"\s+", " ", name)
    name = re.sub(r"\s*\((?:yc|ycombinator)[^)]*\)", "", name, flags=re.I)
    return name[:60]


def key(name):
    """Merge 'acme-ai-labs', 'Acme AI Labs', 'Acme AI, Inc.' into one company."""
    k = name.lower()
    k = re.sub(r"\b(inc|llc|ltd|corp|co|gmbh|pvt|limited|technologies|technology|labs?|ai|hq|io)\b", " ", k)
    k = re.sub(r"[^a-z0-9]+", "", k)
    return k or re.sub(r"[^a-z0-9]+", "", name.lower())


def signal(company, kind, when, title, url, topic=None, person=None, source=None):
    return {"company": clean_name(company), "type": kind, "when": when, "title": (title or "")[:200],
            "url": url, "topic": (topic or title or "")[:90], "person": person or "", "source": source or kind}


# --------------------------------------------------------------- sources ----
def hn_hiring(days, mock=None):
    """HN 'Ask HN: Who is hiring?' comments that mention RL / evals / agents."""
    out = []
    if mock is not None:
        comments = mock
    else:
        s = fetch_json("https://hn.algolia.com/api/v1/search_by_date?tags=story,author_whoishiring&hitsPerPage=5")
        if not s:
            return out
        stories = [h for h in s.get("hits", []) if "who is hiring" in (h.get("title") or "").lower()]
        comments = []
        for st in stories[:2]:
            d = fetch_json(f"https://hn.algolia.com/api/v1/items/{st['objectID']}")
            comments += (d or {}).get("children", [])
    for c in comments:
        text = html.unescape(re.sub(r"<[^>]+>", " ", c.get("text") or ""))
        hits = keyword_hits(text)
        when = parse_date(c.get("created_at") or c.get("created_at_i"))
        if len(hits) < 2 or not STRONG.search(text) or (when and (NOW - when).days > max(days, 45)):
            continue
        # Standard HN format is "Company | Role | Location | ...". Anything else is skipped.
        if "|" not in text[:150]:
            continue
        company = re.sub(r"https?://\S+|\(.*?\)", "", text.split("|")[0]).strip(" -:")
        if (not company or company.lower() in NOT_COMPANY or len(company) > 45
                or re.match(r"^\d|^(we|i|our|hi|hello)\b", company, re.I) or len(company.split()) > 5):
            continue
        parts = [p.strip() for p in text.split("|")]
        role = parts[1] if len(parts) > 1 and 3 < len(parts[1]) < 80 else ""
        topic = (f"a {role}" if role else "RL and evals roles")
        out.append(signal(company, "HIRING", when, text[:200],
                          f"https://news.ycombinator.com/item?id={c.get('id')}", topic.strip(), source="HN hiring"))
    return out


def news(days, mock=None):
    """Google News RSS: agent launches and fresh funding for agent startups."""
    queries = ['"launches" "AI agent"', '"raises" "AI agents" startup', '"agentic" "launches" enterprise',
               '"raises" "reinforcement learning" startup', '"computer use agent" launch']
    out = []
    feeds = mock if mock is not None else []
    if mock is None:
        for q in queries:
            url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                {"q": f"{q} when:{max(days,7)}d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
            t = fetch(url, accept="application/rss+xml")
            if t:
                feeds.append(t)
    pat = re.compile(r"^([A-Z][\w.&'-]*(?:\s+[A-Z][\w.&'-]*){0,3})\s+(?:launches|raises|unveils|debuts|introduces|announces)\b")
    for xml_text in feeds:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            continue
        for it in root.iter("item"):
            title = html.unescape(it.findtext("title") or "")
            head = title.split(" - ")[0]
            m = pat.search(head)
            if not m or not keyword_hits(head):
                continue
            company = re.sub(r"^(?:[A-Z][\w]*-(?:founded|based|backed)\s+)", "", m.group(1))
            if company.lower().split()[0] in FRONTIER | {"telegram", "salesforce", "oracle", "sap", "adobe"}:
                continue
            out.append(signal(company, "LAUNCH", parse_date(it.findtext("pubDate")), title,
                              it.findtext("link"), head[len(company):].strip(), source="News"))
    return out


def hf_datasets(days, mock=None, terms=("agent trajectories", "agent eval", "rl environment", "computer use", "tool use")):
    out, seen = [], set()
    rows = mock if mock is not None else []
    if mock is None:
        for t in terms:
            rows += fetch_json("https://huggingface.co/api/datasets?" + urllib.parse.urlencode(
                {"search": t, "sort": "lastModified", "direction": -1, "limit": 40})) or []
    for d in rows:
        did = d.get("id", "")
        if "/" not in did or did in seen:
            continue
        seen.add(did)
        org = did.split("/")[0]
        when = parse_date(d.get("lastModified") or d.get("createdAt"))
        if when and (NOW - when).days > days * 2:
            continue
        out.append(signal(org, "DATASET", when, did, f"https://huggingface.co/datasets/{did}", did, source="Hugging Face"))
    return out


def github_repos(days, mock=None, terms=("agent benchmark", "rl environment llm", "agent evaluation", "computer use agent")):
    out = []
    items = mock if mock is not None else []
    if mock is None:
        since = (NOW - dt.timedelta(days=days)).date().isoformat()
        hdr = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"} if os.environ.get("GITHUB_TOKEN") else None
        for t in terms:
            q = f"{t} pushed:>={since}"
            d = fetch_json("https://api.github.com/search/repositories?" + urllib.parse.urlencode(
                {"q": q, "sort": "updated", "per_page": 30}), headers=hdr)
            items += (d or {}).get("items", [])
            time.sleep(2 if hdr else 7)   # search API: 30/min with a token, 10/min without
    seen = set()
    for r in items:
        owner = r.get("owner") or {}
        if owner.get("type") != "Organization" or r.get("full_name") in seen:
            continue
        seen.add(r.get("full_name"))
        out.append(signal(owner.get("login", ""), "REPO", parse_date(r.get("pushed_at")), r.get("full_name"),
                          r.get("html_url"), r.get("full_name"), source="GitHub"))
    return out


def arxiv_papers(days, mock=None, max_results=60):
    """Papers on agent evals and RL environments. arXiv has no affiliations, so
    papers go to their own list of people to research, not the company table."""
    q = 'all:"agent" AND (all:"benchmark" OR all:"reinforcement learning" OR all:"environment") AND cat:cs.*'
    xml_text = mock if mock is not None else fetch(
        "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "sortBy": "submittedDate", "sortOrder": "descending", "max_results": max_results}),
        accept="application/atom+xml")
    out = []
    if not xml_text:
        return out
    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for e in root.findall("a:entry", ns):
        when = parse_date(e.findtext("a:published", namespaces=ns))
        if when and (NOW - when).days > days:
            continue
        title = re.sub(r"\s+", " ", e.findtext("a:title", "", ns)).strip()
        authors = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]
        out.append({"title": title, "authors": "; ".join(authors[:6]), "first_author": authors[0] if authors else "",
                    "published": when.date().isoformat() if when else "", "url": e.findtext("a:id", "", ns),
                    "opener": OPENER["PAPER"].format(topic=f'"{title[:70]}"', company="your team")})
    return out


def sdk_users(mock=None, repo="hud-evals/hud-python", limit=100):
    """People who starred HUD's SDK and list a company on GitHub: warm leads."""
    out = []
    if mock is not None:
        users = mock
    else:
        tok = os.environ.get("GITHUB_TOKEN")
        if not tok:
            print("  - SDK users skipped: set GITHUB_TOKEN to read stargazers' companies", file=sys.stderr)
            return out
        hdr = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github.star+json"}
        stars = fetch_json(f"https://api.github.com/repos/{repo}/stargazers?per_page={limit}", headers=hdr) or []
        users = []
        for s in stars[-limit:]:
            login = (s.get("user") or {}).get("login")
            if not login:
                continue
            u = fetch_json(f"https://api.github.com/users/{login}", headers={"Authorization": f"Bearer {tok}"}) or {}
            u["starred_at"] = s.get("starred_at")
            users.append(u)
    for u in users:
        company = (u.get("company") or "").lstrip("@").strip()
        if not company or company.lower() in NOT_COMPANY:
            continue
        out.append(signal(company, "SDK_USER", parse_date(u.get("starred_at")), f"{u.get('login')} starred {repo}",
                          u.get("html_url"), "hud-python", person=u.get("name") or u.get("login"), source="SDK stars"))
    return out


# ---------------------------------------------------------- clean + score ----
def tier(name, sigs):
    low = name.lower()
    if any(low == f or low.startswith(f + " ") for f in FRONTIER):
        return "Frontier lab (founder-owned)"
    text = " ".join(s["title"] + " " + s["topic"] for s in sigs).lower()
    if re.search(ENTERPRISE_HINTS, text):
        return "Enterprise shipping agents"
    if re.search(RESEARCH_HINTS, text) or any(s["type"] in ("DATASET", "PAPER") for s in sigs):
        return "Neolab / post-training"
    return "Agent startup"


def load_learned_weights(path):
    """outcomes.csv: company,signal_type,replied (1/0). Reweight each signal type
    by its reply rate against the overall rate, within 0.5x to 2x."""
    w = dict(WEIGHTS)
    if not path or not os.path.exists(path):
        return w, None
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if len(rows) < 20:
        return w, f"only {len(rows)} outcomes: weights unchanged until 20"
    total = sum(int(r.get("replied") or 0) for r in rows) / len(rows) or 1e-9
    notes = []
    for t in w:
        sub = [r for r in rows if r.get("signal_type") == t]
        if len(sub) >= 5:
            rate = sum(int(r.get("replied") or 0) for r in sub) / len(sub)
            factor = max(0.5, min(2.0, math.sqrt(rate / total)))
            w[t] = round(WEIGHTS[t] * factor, 1)
            notes.append(f"{t} {WEIGHTS[t]}->{w[t]}")
    return w, "learned: " + ", ".join(notes) if notes else "no type had 5+ outcomes"


def score(signals, weights, exclude):
    groups = {}
    for s in signals:
        k = key(s["company"])
        if not k or k in exclude or s["company"].lower() in NOT_COMPANY:
            continue
        groups.setdefault(k, []).append(s)
    rows = []
    for k, sigs in groups.items():
        # one signal per (type, url): duplicates across queries count once
        uniq = {(s["type"], s["url"]): s for s in sigs}.values()
        sigs = sorted(uniq, key=lambda s: -weights[s["type"]] * freshness(s["when"]))
        parts = [weights[s["type"]] * freshness(s["when"]) for s in sigs]
        # cap each type at two signals so one busy repo owner can't dominate
        capped, per_type = 0.0, {}
        for s, p in zip(sigs, parts):
            per_type[s["type"]] = per_type.get(s["type"], 0) + 1
            if per_type[s["type"]] <= 2:
                capped += p
        sources = {s["source"] for s in sigs}
        bonus = MULTI_SOURCE_BONUS if len(sources) >= 2 else 0
        best = sigs[0]
        name = max((s["company"] for s in sigs), key=lambda n: (n[:1].isupper(), " " in n, len(n)))
        newest = max((s["when"] for s in sigs if s["when"]), default=None)
        rows.append({
            "company": name,
            "score": round(capped + bonus, 1),
            "tier": tier(name, sigs),
            "signals": " + ".join(sorted({s["type"] for s in sigs})),
            "sources": len(sources),
            "newest": newest.date().isoformat() if newest else "",
            "why_now": best["title"],
            "contact": ("Route to founders (frontier / big tech)" if tier(name, sigs).startswith("Frontier")
                        else best["person"] or PERSONA[best["type"]]),
            "opener": OPENER[best["type"]].format(company=name, topic=best["topic"]),
            "proof": best["url"],
            "all_proofs": " | ".join(s["url"] for s in sigs[:5] if s["url"]),
            "math": " + ".join(f"{s['type']} {weights[s['type']]}x{freshness(s['when'])}" for s in sigs[:4])
                    + (f" + multi-source {bonus}" if bonus else ""),
        })
    return sorted(rows, key=lambda r: (-r["score"], r["company"]))


def write(rows, papers, out_dir, note):
    os.makedirs(out_dir, exist_ok=True)
    fields = ["company", "score", "tier", "signals", "sources", "newest", "why_now", "contact",
              "opener", "proof", "all_proofs", "math"]
    with open(os.path.join(out_dir, "buyer_targets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "buyer_papers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["published", "title", "first_author", "authors", "url", "opener"])
        w.writeheader()
        w.writerows(papers)
    with open(os.path.join(out_dir, "buyer_targets.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": NOW.date().isoformat(), "weights_note": note, "targets": rows}, f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", default=".")
    ap.add_argument("--exclude", help="text file, one current customer per line")
    ap.add_argument("--outcomes", help="CSV: company,signal_type,replied (1/0) from past outreach")
    ap.add_argument("--mock", help="folder of fixture files (for testing)")
    ap.add_argument("--skip", default="", help="comma list of sources to skip: hn,news,hf,github,arxiv,sdk")
    a = ap.parse_args(argv)

    m = (lambda n, kind="json": (json.load(open(os.path.join(a.mock, n), encoding="utf-8")) if kind == "json"
         else open(os.path.join(a.mock, n), encoding="utf-8").read())) if a.mock else (lambda *x, **k: None)
    skip = set(a.skip.split(",")) - {""}
    runs = [("hn", lambda: hn_hiring(a.days, m("hn.json"))),
            ("news", lambda: news(a.days, [open(f, encoding="utf-8").read() for f in sorted(__import__("glob").glob(os.path.join(a.mock, "news*.xml")))] if a.mock else None)),
            ("hf", lambda: hf_datasets(a.days, m("hf.json"))),
            ("github", lambda: github_repos(a.days, m("github.json"))),
            ("sdk", lambda: sdk_users(m("sdk.json")))]
    signals = []
    for name, fn in runs:
        if name in skip:
            continue
        got = fn()
        print(f"  {name:7s} {len(got):4d} signals")
        signals += got
    papers = [] if "arxiv" in skip else arxiv_papers(a.days, m("arxiv.xml", "text") if a.mock else None)
    print(f"  arxiv   {len(papers):4d} papers (separate list)")

    exclude = set()
    if a.exclude and os.path.exists(a.exclude):
        exclude = {key(l.strip()) for l in open(a.exclude, encoding="utf-8") if l.strip()}
    weights, note = load_learned_weights(a.outcomes)
    rows = score(signals, weights, exclude)
    write(rows, papers, a.out, note)
    print(f"\n{len(rows)} companies ranked -> {os.path.join(a.out, 'buyer_targets.csv')}"
          + (f"\n{note}" if note else ""))
    for r in rows[:10]:
        print(f"  {r['score']:5.1f}  {r['company'][:28]:28s} {r['tier'][:26]:26s} {r['signals']}")
    return rows


if __name__ == "__main__":
    main()
