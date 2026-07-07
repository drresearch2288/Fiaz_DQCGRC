import pandas as pd
import matplotlib.pyplot as plt
import os

"""
Comparative Outcomes Table Generator
Author: Senior Research Data Scientist
Description: Renders a publication-quality static image of the comparative results 
             between the proposed DQCGRC framework and benchmark baselines.
"""

def generate_comparative_table():
    # 1. Define Data
    data = {
        "Model": [
            "Experience Replay (ER)",
            "Elastic Weight Consolidation (EWC)",
            "DGM-GNN",
            "Fed-QAOA",
            "Proposed: MR-GSL (Work 1)",
            "Proposed: DQCGRC (Work 2)"
        ],
        "Architecture": [
            "CNN + Buffer",
            "CNN + EWC",
            "Dynamic GNN",
            "Federated QC",
            "Static Graph + QAOA",
            "Graph Reservoir + Warm-Start"
        ],
        "Avg Accuracy": ["0.72", "0.68", "0.78", "0.75", "0.94", "0.91"],
        "BWT ↑": ["-0.15", "-0.22", "-0.08", "-0.12", "N/A", "+0.03"],
        "FWT ↑": ["0.08", "0.05", "0.12", "0.09", "N/A", "0.22"],
        "PVC Recall": ["0.61", "0.58", "0.71", "0.65", "0.92", "0.89"],
        "Quantum Speedup": ["N/A", "N/A", "N/A", "1.0×", "1.0×", "3.3×"],
        "Feature Compression": ["None", "None", "None", "128→32", "128→32", "128→32 (75%)"]
    }

    df = pd.DataFrame(data)

    # 2. Setup Figure
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')

    # 3. Create Table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center'
    )

    # 4. Styling
    table.auto_set_font_size(False)
    table.set_fontsize(9) # Reduced slightly for better fit
    table.scale(1.0, 2.2) # Increased vertical scale for multi-line or tall cells
    table.auto_set_column_width(col=list(range(len(df.columns)))) # Critical for fixing overflow

    # Style Header
    for j, col_name in enumerate(df.columns):
        cell = table[0, j]
        cell.get_text().set_weight('bold')
        cell.set_facecolor('#E0E0E0')  # Light Gray
        cell.set_height(0.12)

    # Style Rows & Highlight Proposed
    n_rows = len(df)
    n_cols = len(df.columns)

    for i in range(1, n_rows + 1):
        for j in range(n_cols):
            cell = table[i, j]
            # Highlight the last row (Proposed: DQCGRC)
            if i == n_rows:
                cell.set_facecolor('#E8F8F5')  # Very light mint/green
                cell.get_text().set_weight('bold')
            
            # Center text and set height
            cell.set_height(0.1)

    # 5. Add Footnote
    plt.text(0.5, 0.05, 
             "* ↑ Positive BWT indicates backward knowledge transfer (no catastrophic forgetting)", 
             ha='center', va='center', fontsize=10, fontstyle='italic', transform=ax.transAxes)

    # 6. Save Output
    save_path = "results/figures/comparative_outcomes_table.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Comparative Outcomes Table saved to: {save_path}")

if __name__ == "__main__":
    generate_comparative_table()
