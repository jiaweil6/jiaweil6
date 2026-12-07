"""Turn a GitHub contribution calendar into a piano roll (SVG) for the profile README, and the
grid as JSON for davidliu.io/listen, which plays it through Piano Genie.

Each week is one eighth-note step and each weekday one of Piano Genie's buttons (Sunday lowest);
the contribution level (1-4) sets the cell's brightness.

Usage: GITHUB_TOKEN=... python contrib_synth.py [user] [out_dir]
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

USER = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GITHUB_REPOSITORY_OWNER", "jiaweil6")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent)

BPM = 110
STEP = 60 / BPM / 2  # eighth notes
LEVELS = {"NONE": 0, "FIRST_QUARTILE": 1, "SECOND_QUARTILE": 2, "THIRD_QUARTILE": 3, "FOURTH_QUARTILE": 4}
AMBER, GREEN = "#ffb000", "#39ff14"


def fetch_weeks(user):
    query = """query($u:String!){user(login:$u){contributionsCollection{contributionCalendar{
      totalContributions weeks{contributionDays{date weekday contributionLevel}}}}}}"""
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": {"u": user}}).encode(),
        headers={"Authorization": f"bearer {os.environ['GITHUB_TOKEN']}", "User-Agent": "contrib-synth"},
    )
    body = json.load(urllib.request.urlopen(req))
    if "errors" in body:
        raise SystemExit(body["errors"])
    cal = body["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    return cal["weeks"], cal["totalContributions"]


def render_svg(grid, first, last, total, dur):
    n = len(grid)
    cw, ch, x0, y0 = 15, 14, 78, 62
    W, H = x0 + n * cw + 30, y0 + 7 * ch + 62
    fills = {1: "#5c3d00", 2: "#9a6600", 3: "#d18c00", 4: AMBER}
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">',
        '<defs><linearGradient id="panel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1c1c1c"/><stop offset="1" stop-color="#0a0a0a"/></linearGradient>'
        f'<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>',
        f'<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="8" fill="url(#panel)" stroke="#333"/>',
    ]
    for sx, sy in [(16, 16), (W - 16, 16), (16, H - 16), (W - 16, H - 16)]:  # rack screws
        p.append(f'<circle cx="{sx}" cy="{sy}" r="6" fill="#2a2a2a" stroke="#444"/><path d="M{sx-4} {sy}h8" stroke="#111" stroke-width="1.6"/>')
    p.append(f'<circle cx="40" cy="36" r="4" fill="{GREEN}" filter="url(#glow)"><animate attributeName="opacity" values="1;.25;1" dur="{60/BPM*2:.3f}s" repeatCount="indefinite"/></circle>')
    p.append(f'<text x="52" y="41" fill="{AMBER}" font-size="15" font-weight="700" letter-spacing="3" filter="url(#glow)">CONTRIB-SYNTH</text>')
    p.append(f'<text x="{W-36}" y="41" fill="#888" font-size="11" text-anchor="end">{BPM} BPM · PIANO GENIE JAZZ · {total} CONTRIBUTIONS</text>')
    for day, lab in enumerate("SMTWTFS"):
        y = y0 + (6 - day) * ch
        p.append(f'<text x="{x0-14}" y="{y+11}" fill="#777" font-size="10" text-anchor="middle">{lab}</text>')
    notes = 0
    for s, week in enumerate(grid):
        for day, level in enumerate(week):
            x, y = x0 + s * cw, y0 + (6 - day) * ch
            if not level:
                p.append(f'<rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" rx="2" fill="#191919"/>')
                continue
            notes += 1
            k0 = s * STEP / dur
            k1, k2 = min(k0 + 0.002, 1), min(k0 + 0.35 / dur, 1)
            p.append(
                f'<rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" rx="2" fill="{fills[level]}"'
                + (' filter="url(#glow)"' if level == 4 else "")
                + f'><animate attributeName="fill" values="{fills[level]};{fills[level]};#fff6d5;{fills[level]};{fills[level]}"'
                f' keyTimes="0;{k0:.4f};{k1:.4f};{k2:.4f};1" dur="{dur:.3f}s" repeatCount="indefinite"/></rect>'
            )
    gx1 = x0 + n * cw
    p.append(
        f'<rect x="{x0}" y="{y0-6}" width="2" height="{7*ch+12}" fill="{GREEN}" filter="url(#glow)">'
        f'<animate attributeName="x" values="{x0};{gx1};{gx1}" keyTimes="0;{n*STEP/dur:.4f};1" dur="{dur:.3f}s" repeatCount="indefinite"/></rect>'
    )
    p.append(f'<text x="{x0}" y="{H-24}" fill="#777" font-size="10">{first}</text>')
    p.append(f'<text x="{gx1}" y="{H-24}" fill="#777" font-size="10" text-anchor="end">{last}</text>')
    p.append(f'<text x="{(x0+gx1)/2}" y="{H-24}" fill="#555" font-size="10" text-anchor="middle">one column = one week = one eighth note</text>')
    p.append("</svg>")
    return "\n".join(p), notes


if __name__ == "__main__":
    weeks, total = fetch_weeks(USER)
    grid, days = [], []
    for w in weeks:
        col = [0] * 7
        for d in w["contributionDays"]:
            col[d["weekday"]] = LEVELS[d["contributionLevel"]]
            days.append(d)
        grid.append(col)

    dur = len(grid) * STEP + 2.5  # one pass of the playhead, then a short pause
    svg, notes = render_svg(grid, days[0]["date"], days[-1]["date"], total, dur)

    active = sum(LEVELS[d["contributionLevel"]] > 0 for d in days)
    assert notes == active, (notes, active)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pianoroll.svg").write_text(svg)
    # for the davidliu.io/listen page, which plays the same grid through Piano Genie
    (OUT / "contrib.json").write_text(json.dumps({
        "user": USER, "total": total, "bpm": BPM, "step": STEP,
        "first": days[0]["date"], "last": days[-1]["date"], "grid": grid,
    }))
    print(f"{USER}: {len(grid)} weeks, {notes} notes, {total} contributions, {dur:.1f}s -> {OUT}")
