from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 1. GLOBÁLNÍ NASTAVENÍ STYLU
# =========================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 18,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
    "figure.dpi": 150
})

# =========================================================
# 2. CESTY A KONFIGURACE
# =========================================================
base_dir = Path(r"D:\škola\bc\neutrina-from-RSG\HRD Track\z=0.01")
# Cesta pro uložení výsledků
save_dir = Path(r"D:\škola\bc\1\2")
save_dir.mkdir(parents=True, exist_ok=True) # Vytvoří složky, pokud neexistují

scatter_size = 4
phase_marker_size = 6 
line_width = 1.0

phase_colors = {
    "ZAMS": "gray",
    "TAMS": "blue",
    "C-burn start": "green",
    "Final": "red"
}

# =========================================================
# 3. FUNKCE
# =========================================================

def load_track(path: Path) -> pd.DataFrame:
    print(f"[Načítám] {path.name} ...", end="")
    df = pd.read_csv(path, sep=r'\s+', header=0, comment="#", engine='python')
    print(f" hotovo")
    return df

def find_phase_indices(df: pd.DataFrame):
    Hc = df.get("XCEN")
    He = df.get("YCEN")
    Cc = df.get("XC_CEN")
    logTc = df.get("LOG_Tc")
    i_zams = 0
    i_tams = None
    if Hc is not None:
        tams = np.where(Hc <= 1e-4)[0]
        if tams.size > 0: i_tams = int(tams[0])
    i_cstart = None
    if Cc is not None:
        start_idx = 0
        if He is not None:
            he_done = np.where(He <= 1e-4)[0]
            if he_done.size > 0: start_idx = int(he_done[0])
        C_seg = Cc[start_idx:]
        if C_seg.size > 5:
            Cmax = np.maximum.accumulate(C_seg)
            drop = (Cmax - C_seg) / np.maximum(Cmax, 1e-12)
            rel_drop_idx = np.where(drop > 0.01)[0]
            if rel_drop_idx.size > 0: i_cstart = start_idx + int(rel_drop_idx[0])
    if i_cstart is None and logTc is not None:
        hot = np.where(logTc >= 8.65)[0]
        if hot.size > 0: i_cstart = int(hot[0])
    i_final = len(df) - 1
    return i_zams, i_tams, i_cstart, i_final

# =========================================================
# 4. HLAVNÍ VÝPOČET A VYKRESLOVÁNÍ
# =========================================================

if not base_dir.exists():
    print(f"KRITICKÁ CHYBA: Adresář nebyl nalezen: {base_dir}")
else:
    soubor_list = sorted(list(base_dir.glob("*.TAB")))
    
    # Velikost nastavena na A4 na výšku (v palcích)
    plt.figure(figsize=(6.57, 7.20))
    results = []
    phase_handles = {}

    for path in soubor_list:
        mm = re.search(r"_M([0-9.]+)\.TAB$", path.name)
        mass = float(mm.group(1)) if mm else 0
        if mass < 12 or mass > 35:
            continue

        df = load_track(path)
        i_z, i_t, i_c, i_f = find_phase_indices(df)

        logage = np.log10(df["AGE"])
        logT = df["LOG_TE"].to_numpy()
        logL = df["LOG_L"].to_numpy()

        # Barevná mapa 'magma' a vyšší alpha pro sytost
        sc = plt.scatter(logT, logL, c=logage, s=scatter_size, cmap="viridis", alpha=0.9, edgecolors='none')

        plt.text(logT[i_z] + 0.005, logL[i_z], f"{mass} M$_\\odot$", fontsize=14, va="center")

        phase_map = {"ZAMS": i_z, "TAMS": i_t, "C-burn start": i_c, "Final": i_f}
        for name, idx in phase_map.items():
            if idx is not None:
                h, = plt.plot(logT[idx], logL[idx], marker="o", color=phase_colors[name],
                             markersize=phase_marker_size, linestyle='None', markeredgecolor='black', markeredgewidth=0.5)
                if name not in phase_handles:
                    phase_handles[name] = h

    plt.gca().invert_xaxis()
    plt.xlabel(r"$\log_{10}(T_{\mathrm{eff}} / \mathrm{K})$")
    plt.ylabel(r"$\log_{10}(L / L_{\odot})$")
    plt.title("Evolutionary Tracks — Key Phases", pad=20)
    
    cbar = plt.colorbar(sc, pad=0.02, shrink=0.8)
    cbar.set_label(r"$\log_{10}(\mathrm{Age} / \mathrm{yr})$", size=14)

    plt.legend(phase_handles.values(), phase_handles.keys(), 
               loc="lower left", frameon=True, shadow=True, borderpad=1)

    plt.tight_layout()
    
  
    output_pdf = save_dir / "hrdiagram.pdf"
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    print(f"\nGraf uložen jako: {output_pdf}")
    
    plt.show()

    
    if results:
        df_res = pd.DataFrame(results).sort_values("Mass (M_sun)")
        df_res.to_csv(save_dir / "carbon_burning_results.csv", index=False)
        print(f"Tabulka uložena do: {save_dir}")