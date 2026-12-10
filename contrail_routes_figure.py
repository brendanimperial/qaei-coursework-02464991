# contrail_routes_figure.py
# QAEI coursework - report figure (Appendix): contrail energy forcing on the three pre-calculated routes.
# Written with assistance from Claude (Anthropic), from pseudo-code by B. Frain; checked and verified by B. Frain.
# Uses the pre-calculated QAEI_Contrails data only. Run with: python3 contrail_routes_figure.py path/to/data

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

data_dir = sys.argv[1] if len(sys.argv) > 1 else "."
routes = {"ATLANTIC": ("Legacy, LHR-BOS", "#257de0"),           # data name: (label, colour)
          "EUR": ("Budget, STN-BER", "#e0a125"),
          "LONG": ("Premium, LAX-JMK", "#d1495b")}


def load_route(name):
    """Return EF per flight [J], take-off times [datetime64] and route distance [km] for one route (all 12 monthly files)."""
    ef, t = [], []
    for m in range(1, 13):
        d = np.load(os.path.join(data_dir, "QAEI_Contrails", f"{name}_{m:02d}.npz"))
        ef.append(d["ef"])
        t.append(d["time"])
    return np.concatenate(ef), np.concatenate(t), float(d["distance_in_km"])


months = np.arange(1, 13)
f, ax = plt.subplots(figsize=(8, 4.5))
for name, (label, colour) in routes.items():
    ef, t, km = load_route(name)
    month = t.astype("datetime64[M]").astype(int) % 12 + 1                 # calendar month 1-12 [-]
    ef_km = np.array([ef[month == m].mean() for m in months]) / km / 1e9    # monthly mean EF per km [GJ/km]
    ef_mean = ef.mean() / km / 1e9                                          # annual mean EF per km [GJ/km]
    ax.plot(months, ef_km, marker="o", color=colour, label=f"{label} (annual mean {ef_mean:.1f})")
    ax.axhline(ef_mean, color=colour, lw=1, ls="--")                        # annual mean as dashed line
    print(f"{label}: annual mean EF {ef_mean:.2f} GJ/km, warming {100 * np.mean(ef > 0):.0f}%, "
          f"cooling {100 * np.mean(ef < 0):.0f}%, none {100 * np.mean(ef == 0):.0f}%")

ax.axhline(0, color="#666666", lw=1)
ax.set_yscale("symlog", linthresh=5)                                        # linear near zero, log for the large LONG values
ax.set_xticks(months)
ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.set_xlabel("Month (2019)")
ax.set_ylabel("Mean contrail energy forcing (GJ km$^{-1}$ per flight)")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.25), fontsize=8)
os.makedirs("Figures", exist_ok=True)
f.savefig(os.path.join("Figures", "Contrails_routes.png"), dpi=200, bbox_inches="tight")
print("Saved Figures/Contrails_routes.png")
