import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams["mathtext.fontset"] = "stix"  # Sjednotí vzhled matematiky s Times

# Parametr pro Kroupa IMF
alpha3 = 2.3

# Kroupa IMF unnormalized (z tvého kódu)
def custom_imf_unnormalized(mass):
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

# Funkce pro integraci celkové hmotnosti populace
def mass_function(mass):
    return custom_imf_unnormalized(mass) * mass

# Integrace pro normalizaci Kroupa IMF
integrated_mass = quad(mass_function, 0.08, 150, limit=50)[0]

# Kroupa IMF normalized
def custom_imf(mass):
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

# Salpeter IMF normalized (jednoduchý power-law s α=2.35)
def salpeter_imf(mass):
    alpha = 2.35
    if mass < 0.08 or mass > 150:
        return 0
    return mass**(-alpha)

# Normalizace Salpeterovy IMF přes integraci (hmotnostní váha)
def salpeter_mass_function(mass):
    return salpeter_imf(mass) * mass

integrated_mass_salpeter = quad(salpeter_mass_function, 0.08, 150, limit=50)[0]

def salpeter_imf_normalized(mass):
    if mass < 0.08 or mass > 150:
        return 0
    return salpeter_imf(mass) / integrated_mass_salpeter



# Vektorové výpočty pro graf
mass = np.logspace(np.log10(0.08), np.log10(150), 500)
kroupa_values = np.array([custom_imf(m) for m in mass])
salpeter_values = np.array([salpeter_imf_normalized(m) for m in mass])

# Parametry ticků
tick_length_major = 8    # délka hlavních čárek
tick_length_minor = 5    # délka vedlejších čárek
tick_width_major = 1     # tloušťka hlavních čárek
tick_width_minor = 0.5   # tloušťka vedlejších čárek

# Graf
plt.figure(figsize=(8,6))
plt.loglog(mass, kroupa_values, color='red', label='Kroupa IMF (normalized)', linewidth=2)
plt.loglog(mass, salpeter_values, color='blue', label='Salpeter IMF (normalized)', linewidth=2)

plt.xlabel('Mass [$M_\\odot$]', fontsize=16)
plt.ylabel('$dN/dm$ (per 1 M$_\\odot$ total mass)', fontsize=16)
plt.title('Comparison of Kroupa and Salpeter Initial Mass Functions', fontsize=16)
plt.legend(fontsize=17)

# Nastavení velikosti čísel a čárek
plt.tick_params(axis='both', which='major',
                length=tick_length_major, width=tick_width_major,
                labelsize=14)
plt.tick_params(axis='both', which='minor',
                length=tick_length_minor, width=tick_width_minor,
                labelsize=12)

plt.grid(False)
plt.show()




