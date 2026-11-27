import os
import matplotlib.pyplot as plt

data = [
    [
        "Core Architecture",
        "0.976",
        "0.988",
        "0.892",
        "Validated module decomposition & processing sequence without"
        " hallucination",
    ],
    [
        "Linguistics & Semantics",
        "0.990",
        "1.000",
        "0.910",
        (
            "High precision on Paninian root extraction, Sandhi, and Karaka"
            " relations"
        ),
    ],
    [
        "UMV & Multilingual",
        "0.994",
        "0.982",
        "0.862",
        (
            "High semantic fidelity across languages; lower context score"
            " reflects patent boilerplate"
        ),
    ],
    [
        "Validation & Claims",
        "0.960",
        "0.996",
        "0.898",
        (
            "Differentiates distinct patent claims (Claims 3, 4, 5) without"
            " conflation"
        ),
    ],
    [
        "Adversarial & Abstention",
        "0.980",
        "0.980",
        "0.870",
        (
            "Successfully abstained on non-existent data & routed external"
            " queries"
        ),
    ],
    [
        "Overall Mean (N=25)",
        "0.980",
        "0.989",
        "0.886",
        (
            "Stateful CRAG demonstrates verifiable grounding across all"
            " categories"
        ),
    ],
]

headers = [
    "Category",
    "Faithfulness",
    "Answer\nRelevance",
    "Context\nRelevance",
    "Observations & Verification Scope",
]

fig, ax = plt.subplots(figsize=(12, 4.5), dpi=300)
ax.axis("off")

table = ax.table(
    cellText=data,
    colLabels=headers,
    loc="center",
    cellLoc="left",
    colWidths=[0.24, 0.12, 0.12, 0.12, 0.40],
)

table.auto_set_font_size(False)
table.set_fontsize(9.5)

# Style cells according to academic booktabs standards (no vertical rules)
for (row, col), cell in table.get_celld().items():
  cell.set_edgecolor("none")
  cell.set_height(0.12 if row == 0 else 0.11)
  if row == 0:
    cell.get_text().set_weight("bold")
    cell.get_text().set_ha("center" if col in [1, 2, 3] else "left")
  elif row == len(data):
    cell.get_text().set_weight("bold")
    if col in [1, 2, 3]:
      cell.get_text().set_ha("center")
  else:
    if col in [1, 2, 3]:
      cell.get_text().set_ha("center")

# Draw horizontal booktabs rules
ax.plot([0.02, 0.98], [0.86, 0.86], color="black", lw=1.6, transform=ax.transAxes)
ax.plot([0.02, 0.98], [0.73, 0.73], color="black", lw=0.9, transform=ax.transAxes)
ax.plot([0.02, 0.98], [0.18, 0.18], color="black", lw=0.8, transform=ax.transAxes)
ax.plot([0.02, 0.98], [0.06, 0.06], color="black", lw=1.6, transform=ax.transAxes)

plt.title(
    "Table 1: Comprehensive Multi-Metric Evaluation across Functional"
    " Dimensions (N=25)",
    fontsize=11.5,
    weight="bold",
    pad=16,
    loc="left",
)

plt.tight_layout()
output_img = os.path.join(
    os.path.dirname(__file__), "..", "data", "table1_n25_results.png"
)
plt.savefig(output_img, bbox_inches="tight", dpi=300)
print(f"Table figure saved successfully at: {output_img}")