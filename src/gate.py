"""Règle de validation CT : le nouveau modèle est accepté si son Recall (classe phone_in_hand)
est >= seuil minimal ET supérieur au modèle actuel (reports/baseline_metrics.json)."""
import json, sys
from pathlib import Path

MIN_RECALL = 0.90
new = json.load(open("reports/metrics.json"))
base_f = Path("reports/baseline_metrics.json")
base = json.load(open(base_f)) if base_f.exists() else {}
ok = True
for ctx, m in new.items():
    cur = base.get(ctx, {}).get("recall", 0)
    print(f"{ctx}: nouveau recall={m['recall']:.3f} / actuel={cur:.3f}")
    ok &= m["recall"] >= MIN_RECALL and m["recall"] > cur
print("Nouveau modèle accepté pour revue" if ok else "Nouveau modèle rejeté")
sys.exit(0 if ok else 1)
