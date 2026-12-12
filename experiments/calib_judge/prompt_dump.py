import json
from experiments.calib_judge.prompts import v2 as P
print("### SYSTEM (zoom view)\n"); print(P.SYSTEM_ZOOM); print("\n### INTRO (user turn preamble)\n"); print(P.INTRO)
print("\n### FEW-SHOTS (image, verdict, rationale)\n")
for n, (f, v, w) in enumerate(P.FEWSHOTS, 1): print(f"{n}. [{f}] {v.upper()}: {w}\n")
print("### OUTPUT SCHEMA\n"); print(json.dumps(P.SCHEMA, indent=1))
