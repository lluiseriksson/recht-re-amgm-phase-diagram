#!/usr/bin/env python3
"""Check Lean '#print axioms' output: every theorem uses only propext / Quot.sound, and none is missing."""
import re, sys
txt = open(sys.argv[1]).read()
if "error" in txt.lower():
    print("lean reported an error"); sys.exit(1)
allowed = {"propext", "Quot.sound"}
names = re.findall(r"#print axioms (\S+)", open(sys.argv[2]).read())
bad = []
seen = set()
for line in txt.splitlines():
    m = re.match(r"'(\S+)' depends on axioms: \[(.*)\]", line)
    if m:
        seen.add(m.group(1))
        ax = {a.strip() for a in m.group(2).split(",") if a.strip()}
        if not ax <= allowed:
            bad.append((m.group(1), ax))
    m2 = re.match(r"'(\S+)' does not depend on any axioms", line)
    if m2:
        seen.add(m2.group(1))
missing = [n for n in names if n not in seen]
print("theorems checked:", len(seen), "bad:", bad, "missing:", missing)
sys.exit(0 if (not bad and not missing and seen) else 1)
