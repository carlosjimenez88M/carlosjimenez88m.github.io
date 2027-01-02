"""Fetch the lyrics of the two albums from LRCLIB into .research-cache (never committed)."""
import json, re, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".research-cache/attention-windows/lyrics.json"
ALBUMS = {
    ("The Beatles", "Abbey Road"): [
        ("Come Together", 259), ("Something", 182), ("Maxwell's Silver Hammer", 207), ("Oh! Darling", 207),
        ("Octopus's Garden", 170), ("I Want You (She's So Heavy)", 467), ("Here Comes the Sun", 185), ("Because", 165),
        ("You Never Give Me Your Money", 242), ("Sun King", 146), ("Mean Mr. Mustard", 66), ("Polythene Pam", 73),
        ("She Came In Through the Bathroom Window", 118), ("Golden Slumbers", 91), ("Carry That Weight", 96),
        ("The End", 141), ("Her Majesty", 25)],
    ("Pink Floyd", "The Dark Side of the Moon"): [
        ("Breathe (In the Air)", 169), ("Time", 413), ("The Great Gig in the Sky", 284), ("Money", 382),
        ("Us and Them", 462), ("Brain Damage", 226), ("Eclipse", 130)],
}

def lines(text):
    out = [l.strip() for l in (text or "").splitlines()]
    return [l for l in out if l and not re.fullmatch(r"\[.*\]|\(instrumental\)|♪", l, re.I)]

def norm(s):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(.*?\)", "", s.lower()))

def fetch(job):
    artist, album, title, seconds = job
    short = re.sub(r"\s*\(.*?\)", "", title)
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"track_name": short, "artist_name": artist})
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lyrics-research-script/1.0"})
            found = json.load(urllib.request.urlopen(req, timeout=25)); break
        except Exception as error:
            if attempt == 3: raise
            time.sleep(2 * (attempt + 1))
    ok = [x for x in found if lines(x["plainLyrics"]) and norm(x["trackName"]).startswith(norm(short))
          and norm(x["artistName"]) == norm(artist)]
    same = [x for x in ok if norm(album) in norm(x["albumName"] or "")] or ok
    if not same: return {"artist": artist, "album": album, "song": title, "lines": []}
    best = min(same, key=lambda x: (abs(x["duration"] - seconds), x["id"]))
    return {"artist": artist, "album": album, "song": title, "lrclib_id": best["id"], "edition": best["albumName"],
            "duration": best["duration"], "expected": seconds, "lines": lines(best["plainLyrics"])}

jobs = [(a, b, t, s) for (a, b), tracks in ALBUMS.items() for t, s in tracks]
with ThreadPoolExecutor(3) as pool:
    songs = list(pool.map(fetch, jobs))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(songs, ensure_ascii=False, indent=1))
for s in songs:
    print(f"{s['song'][:36]:38}{len(s['lines']):4} {len(set(s['lines'])):4} {s.get('duration')} / {s.get('expected')}  {s.get('edition')}")
