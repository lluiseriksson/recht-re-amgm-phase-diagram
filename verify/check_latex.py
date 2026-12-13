#!/usr/bin/env python3
import re, sys
log = open(sys.argv[1], errors="replace").read()
tex = open(sys.argv[2], encoding="utf-8").read()
bad = [l for l in log.splitlines() if re.search(r"(?i)warning|overfull|underfull", l) and "infwarerr" not in l]
dashes = tex.count("--") + tex.count("—") + tex.count("–")
print("latex warnings/boxes:", len(bad), "dashes:", dashes)
for l in bad:
    print("  ", l)
sys.exit(0 if not bad and dashes == 0 else 1)
