"""
Download Gomocup 2025 & 2024 World AI Championship game archives (.zip),
and inspect exact contents of RenjuNet XML (<rules>, <openings>, sample <games>)
and Gomocup ZIP (.psq Freestyle 15x15 games) and GomokuParty SGF!
"""
import os, gzip, zipfile, ssl, time, urllib.request, re

BASE_DIR = r"e:\抖音游戏\五子棋\training\datasets"
ctx = ssl.create_default_context()

def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10000:
        print(f"[SKIP] {os.path.basename(dest)} ({os.path.getsize(dest):,} bytes)")
        return
    print(f"[DL] {url}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open(dest, "wb") as f:
        tot = 0
        while True:
            b = r.read(65536)
            if not b: break
            f.write(b); tot += len(b)
    print(f"     Done: {tot:,} bytes in {time.time()-t0:.1f}s")

for yr in [2025, 2024]:
    url = f"https://gomocup.org/static/tournaments/{yr}/results/gomocup{yr}results.zip"
    dest = os.path.join(BASE_DIR, f"gomocup{yr}results.zip")
    try:
        download(url, dest)
        with zipfile.ZipFile(dest) as zf:
            names = zf.namelist()
            psqs = [n for n in names if n.lower().endswith(".psq")]
            zips = [n for n in names if n.lower().endswith(".zip")]
            print(f"  Gomocup {yr}: {len(names)} entries, {len(psqs)} .psq, {len(zips)} inner .zip")
            print("  Sample entries:", names[:15])
            if psqs:
                print("  Sample .psq content:")
                print(zf.read(psqs[0]).decode("utf-8", errors="ignore")[:400])
    except Exception as e:
        print(f"  Gomocup {yr} ERR:", e)

print("\n=== INSPECT RENJUNET XML SECTIONS ===")
rif_gz = os.path.join(BASE_DIR, "renjunet.rif.gz")
with gzip.open(rif_gz, "rt", encoding="utf-8", errors="ignore") as f:
    in_sec = None
    game_samples = []
    game_count = 0
    for line in f:
        s = line.strip()
        if s.startswith("<rules>") or s.startswith("<openings>"):
            in_sec = s
            print(s)
        elif s.startswith("</rules>") or s.startswith("</openings>"):
            print(s)
            in_sec = None
        elif in_sec:
            print(" ", s)
        elif s.startswith("<game "):
            game_count += 1
            if len(game_samples) < 5:
                game_samples.append(s)
        elif s.startswith("<move>") and len(game_samples) <= 5 and game_count <= 5:
            game_samples.append("  " + s[:120])
    print(f"Total RenjuNet <game> records: {game_count:,}")
    for gs in game_samples:
        print(" ", gs)

print("\n=== INSPECT GOMOKUPARTY SGF SAMPLE ===")
gp_file = os.path.join(BASE_DIR, "gomokuparty", "gomokuparty-games-2026-12-d4c7f7c47a42debf.sgf.gz")
with gzip.open(gp_file, "rt", encoding="utf-8", errors="ignore") as f:
    print(f.read(1200))
