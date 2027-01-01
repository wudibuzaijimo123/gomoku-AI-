"""
Download real professional & human Gomoku/Renju datasets:
1. Official RIF RenjuNet Database (renjunet_v10_*.rif.gz, ~8.1 MB gzipped -> 150K+ pro tournament games)
2. GomokuParty Open SGF Database (monthly Freestyle / Swap2 / Renju human games)
3. Check Gomocup 2024/2025 Freestyle 15x15 tournament game archives
"""
import os
import json
import gzip
import re
import ssl
import time
import urllib.request

BASE_DIR = r"e:\抖音游戏\五子棋\training\datasets"
os.makedirs(BASE_DIR, exist_ok=True)
ctx = ssl.create_default_context()

def download(url, dest, desc=""):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"[SKIP] {desc or os.path.basename(dest)} already exists ({os.path.getsize(dest):,} bytes)")
        return True
    print(f"[DL] {desc or url} -> {dest}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    print(f"     Done: {total:,} bytes in {time.time()-t0:.1f}s")
    return True

# 1. Official RIF RenjuNet full database (.rif.gz)
rif_gz = os.path.join(BASE_DIR, "renjunet.rif.gz")
download("https://www.renju.net/game/download/", rif_gz, "RIF RenjuNet Official Tournament Database")

# 2. GomokuParty monthly SGF archives
gp_dir = os.path.join(BASE_DIR, "gomokuparty")
os.makedirs(gp_dir, exist_ok=True)
req = urllib.request.Request("https://gomokuparty.com/api/v1/database/manifest.json", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=20, context=ctx) as r:
    manifest = json.loads(r.read().decode("utf-8"))
with open(os.path.join(gp_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

for m in manifest.get("months", []):
    url = "https://gomokuparty.com" + m["downloadUrl"]
    dest = os.path.join(gp_dir, m["file"])
    download(url, dest, f"GomokuParty {m['month']} ({m['games']} games)")

# 3. Inspect Gomocup 2025/2024 pages for game archive links (e.g. Google Drive / GitHub / static)
for yr in [2025, 2024, 2023]:
    try:
        req = urllib.request.Request(f"https://gomocup.org/results/gomocup-result-{yr}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15, context=ctx) as r:
            html = r.read().decode("utf-8", errors="ignore")
        links = re.findall(r'href=["\']([^"\']+)["\']', html, re.I)
        game_links = [l for l in sorted(set(links)) if any(k in l.lower() for k in ["game", "github", "zip", "7z", "freestyle", "standard", "download", "drive"]) and not l.endswith(".png")]
        print(f"\n[GOMOCUP {yr}] candidate links:")
        for l in game_links[:15]:
            print(" ", l)
    except Exception as e:
        print(f"[GOMOCUP {yr}] ERR: {e}")

# 4. Peek inside renjunet.rif.gz structure
print("\n=== PEEK RENJUNET XML ===")
with gzip.open(rif_gz, "rt", encoding="utf-8", errors="ignore") as f:
    head = f.read(3000)
print(head[:2500])
