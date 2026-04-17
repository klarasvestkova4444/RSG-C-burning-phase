import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# --------------------------
# Globální nastavení fontu (Times New Roman)
# --------------------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams["mathtext.fontset"] = "stix"  # Sjednotí vzhled matematiky s Times

# --------------------------
# Definice IMF 
# --------------------------
def custom_imf_unnormalized(mass, alpha3):
    if mass < 0.08:
        return 0
    elif mass < 0.5:
        return 2 * mass**(-1.3)
    elif mass < 1:
        return mass**(-2.3)
    elif mass < 150:
        return mass**(-alpha3)
    else:
        return 0

def mass_function(mass, alpha3):
    return custom_imf_unnormalized(mass, alpha3) * mass

def custom_imf(mass, alpha3, integrated_mass):
    if mass < 0.08:
        return 0
    elif mass < 0.5:
        return 2 * mass**(-1.3) / integrated_mass
    elif mass < 1:
        return mass**(-2.3) / integrated_mass
    elif mass < 150:
        return mass**(-alpha3) / integrated_mass
    else:
        return 0

# --------------------------
# Interval pro integraci počtu hvězd
# --------------------------
mass_min = 12
mass_max = 35

# --------------------------
# Různé alfa3 a jejich pojmenování
# --------------------------
alphas = {
    "Kroupa / standard": 2.3,
    "Top-heavy": 1.7,
    "Top-light": 2.8
}

colors = {
    "Kroupa / standard": 'darkblue',
    "Top-heavy": 'red',
    "Top-light": 'green'
}

# --------------------------
# Výpočet a vykreslení
# --------------------------
masses = np.logspace(np.log10(0.08), np.log10(150), 500)
plt.figure(figsize=(9, 6))

for name, alpha3 in alphas.items():
    # Normalizace (celková hmotnost = 1 M_sun)
    integrated_mass = quad(lambda m: mass_function(m, alpha3), 0.08, 150, limit=50)[0]
    
    # Počet hvězd v intervalu
    number_in_interval = quad(lambda m: custom_imf(m, alpha3, integrated_mass), mass_min, mass_max, limit=50)[0]
    print(f"{name}: Počet hvězd v intervalu {mass_min}-{mass_max} M☉ = {number_in_interval:.4f}")
    
    # Hodnoty pro graf
    imf_values = [custom_imf(m, alpha3, integrated_mass) for m in masses]
    plt.loglog(masses, imf_values, label=f'{name} ($N$={number_in_interval:.4f})', color=colors[name])

# --------------------------
# Formátování grafu
# --------------------------
fontsize_labels = 17
fontsize_title = 17
fontsize_legend = 15
fontsize_ticks = 15
title_pad = 15

# Nastavení ticků (značek na osách)
plt.tick_params(axis='both', which='major', length=8, width=2, labelsize=fontsize_ticks)
plt.tick_params(axis='both', which='minor', length=4, width=1, labelsize=fontsize_ticks)

# Zvýraznění integračního intervalu
# plt.axvspan(mass_min, mass_max, color='orange', alpha=0.15, label='Integration interval')

# Popisky os a nadpis
plt.xlabel('Mass [$M_\\odot$]', fontsize=fontsize_labels)
plt.ylabel('$dN/dm$ (normalized to 1 $M_\\odot$)', fontsize=fontsize_labels)
plt.title('Comparison of IMF shapes and star counts in 12–35 $M_\\odot$ range',
          fontsize=fontsize_title, pad=title_pad)

plt.legend(fontsize=fontsize_legend, frameon=True)
plt.grid(False)
plt.minorticks_on()
plt.tight_layout()

# Zobrazení
plt.show()