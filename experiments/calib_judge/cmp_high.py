from experiments.calib_judge import evaluate, analyse
items = evaluate.load_items("dev")
hi = analyse.load("v2", "zoom", "__high"); med = analyse.load("v2", "zoom")
sub = [i for i in items if i["key"] in hi]
for n, r in (("medium", med), ("high", hi)):
    m = evaluate.metrics(sub, r)
    print(n, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items() if k != "rows"})
