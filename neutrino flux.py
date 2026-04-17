import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# Nastavení fontu na Times New Roman
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

# Data
r_kpc = np.array([1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 
                  0.12, 0.18, 0.19, 0.22, 0.24, 0.26, 0.28, 0.38, 
                  0.34, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])

flux = np.array([4.00e03, 4.94e03, 6.25e03, 8.16e03, 1.11e04, 1.60e04, 2.50e04, 4.44e04, 1.00e05, 4.00e05,
                 2.78e05, 1.23e05, 1.11e05, 8.26e04, 6.94e04, 5.92e04, 5.10e04, 2.77e04,
                 3.46e04, 1.98e04, 1.32e04, 9.47e03, 7.11e03, 5.54e03, 4.43e03])

# 1. Numericky stabilní proklad v kpc
def fit_func(r, k):
    return k / r**2

popt, _ = curve_fit(fit_func, r_kpc, flux)
k_fitted = popt[0]

# 2. Přepočet na fyzikální svítivost L [s^-1]
kpc_to_cm = 3.086e21
L_phys = k_fitted * (4 * np.pi * kpc_to_cm**2)

# Příprava hladké křivky
r_smooth = np.linspace(min(r_kpc), max(r_kpc), 500)
flux_smooth = fit_func(r_smooth, k_fitted)

# --- Vykreslení grafu ---
plt.figure(figsize=(10, 7))

# Černé body (Observed Data)
plt.scatter(r_kpc, flux, color='black', label='Observed Data', zorder=5)

# Oranžový proklad (Inverse Square Law)
# Popisek obsahuje vzorec a vypočtenou hodnotu L
label_text = f'$F(r) = \\frac{{L}}{{4\\pi r^2}}$ ($L = {L_phys:.2e}$ s$^{{-1}}$)'
plt.plot(r_smooth, flux_smooth, color='red', linewidth=2.5, label=label_text)

# --- Anglické popisky (English Labels) ---
plt.title('Radiation Flux vs. Distance Dependency', fontsize=18)
plt.xlabel('Distance $r$ [kpc]', fontsize=16)
plt.ylabel('Flux $F$ [cm$^{-2}$ s$^{-1}$]', fontsize=16)

# Formátování os a legendy
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(fontsize=14)
plt.grid(False)

plt.tight_layout()
plt.show()