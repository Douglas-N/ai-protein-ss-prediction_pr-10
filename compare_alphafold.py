import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

af = pd.read_csv(
    "results/alphafold_p53_reference.csv"
).rename(columns={"Q3": "AF_Q3"})

pred = pd.read_csv(
    "results/p53_residue_predictions.csv"
)

assert pred.groupby("position").wt_Q3.nunique().max() == 1

wt = pred.drop_duplicates("position")[
    ["position", "wt_residue", "wt_Q3"]
]

data = wt.merge(
    af, on="position", validate="one_to_one"
)

assert len(data) == 219
assert (
    data.wt_residue == data.amino_acid
).all()

data["agreement"] = (
    data.wt_Q3 == data.AF_Q3
)

data.to_csv(
    "results/p53_alphafold_comparison.csv",
    index=False
)

def agreement(frame):
    return {
        "residues": len(frame),
        "agreement_pct": round(
            100 * frame.agreement.mean(), 2
        ) if len(frame) else None
    }

summary = {
    "all_domain_residues": agreement(data),
    "pLDDT_above_70": agreement(
        data[data.pLDDT > 70]
    ),
    "pLDDT_above_90": agreement(
        data[data.pLDDT > 90]
    ),
    "mutation_sites": data[
        data.position.isin([175, 220, 273])
    ][[
        "position", "wt_residue", "wt_Q3",
        "AF_Q3", "pLDDT", "accessible_surface_A2"
    ]].to_dict(orient="records")
}

Path(
    "results/alphafold_comparison.json"
).write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2))

fig, ax = plt.subplots(
    3, 1, figsize=(12, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1, 3]}
)

ax[0].plot(
    data.position, data.pLDDT,
    color="#246B91", linewidth=1.6
)

ax[0].axhline(
    70, linestyle="--", color="gray"
)

ax[0].set_ylabel("AlphaFold pLDDT")
ax[0].set_ylim(0, 105)

encoding = {"H": 0, "E": 1, "C": 2}

ax[1].imshow(
    [
        data.AF_Q3.map(encoding),
        data.wt_Q3.map(encoding)
    ],
    aspect="auto",
    interpolation="nearest",
    cmap=ListedColormap([
        "#D95D5D", "#E9B949", "#7A9CB8"
    ]),
    vmin=0, vmax=2,
    extent=[93.5, 312.5, 1.5, -0.5]
)

ax[1].set_yticks(
    [0, 1], ["AlphaFold/DSSP", "BiLSTM"]
)

ax[1].set_title(
    "Secondary structure: H (red), E (gold), C (blue)",
    fontsize=10
)

for variant, group in pred.groupby("variant"):
    ax[2].plot(
        group.position,
        group.probability_shift,
        label=variant
    )

ax[2].set_ylabel("Q3 probability shift")
ax[2].set_xlabel("p53 residue position")
ax[2].legend(frameon=False)

for axis in ax:
    for position in [175, 220, 273]:
        axis.axvline(
            position, color="gray",
            linestyle=":", alpha=0.6
        )

ax[2].set_xlim(94, 312)

fig.suptitle(
    "p53: integrated structural context "
    "and mutation-associated predictions",
    fontsize=14
)

fig.tight_layout()

Path("figures").mkdir(exist_ok=True)

fig.savefig(
    "figures/p53_alphafold_comparison.png",
    dpi=220, bbox_inches="tight"
)

print("Integrated figure saved.")
