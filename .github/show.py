import json, sys
for k, l in enumerate(open(sys.argv[1])):
    r = json.loads(l); p = [x for x in r["log"] if x[0] == "push"]; sq = sum(1 for a, b in zip(p, p[1:]) if b[3] - a[3] not in (0, a[2]))
    print("TAKE", k, "total", r["n_total"], "silence", r["silence"], "pushes", len(p), "bent", sq, "ticks", [x for x in r["log"] if x[0] != "push"][:5])
    last = None
    for i, x in enumerate(p):
        if i < 3 or (i % 20 == 0 and i < 400) or (last and abs(x[4] - last[4]) > 700):
            print("   ", i, x[1:])
        last = x
