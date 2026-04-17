import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# -------------------------------------------------
# PARAMETRY MODELU MLÉČNÉ DRÁHY
# -------------------------------------------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams["mathtext.fontset"] = "stix"

# VELIKOSTI TEXTŮ
plt.rcParams["axes.titlesize"] = 22     # Velikost hlavního nadpisu
plt.rcParams["axes.labelsize"] = 18     # Velikost popisků os (x, y)
plt.rcParams["xtick.labelsize"] = 16    # Velikost čísel na ose x
plt.rcParams["ytick.labelsize"] = 16    # Velikost čísel na ose y
plt.rcParams["legend.fontsize"] = 13    # Velikost textu v legendě
plt.rcParams["figure.titlesize"] = 22   # Pro suptitle, pokud byste ho použili

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]
plt.rcParams["mathtext.fontset"] = "stix"  # Zajistí, že i matematické symboly vypadají jako Times

@dataclass
class MWYoungSFParams:

    R_scale: float = 1.8
    R_min: float = 0.5
    R_max: float = 15.0

    m_arms: int = 4
    pitch_deg: float = 12.0
    sigma_arm: float = 0.30
    f_arm: float = 0.65

    R_ref: float = 5.0
    phi0_deg: float = 20.0

    arm_R_min: float = 3.0
    arm_R_max: float = 13.0

    ring_R0: float = 4.5
    ring_sigma: float = 0.5
    f_ring: float = 0.10


# -------------------------------------------------
# EXPONENCIÁLNÍ DISK
# -------------------------------------------------

def sample_exponential_R(n, R_scale, R_min, R_max, rng):

    R = np.empty(n)

    i = 0

    env_norm = 1 - np.exp(-(R_max - R_min)/R_scale)

    while i < n:

        u1, u2 = rng.random(2)

        R_prop = R_min - R_scale*np.log(1 - u1*env_norm)

        acc = R_prop/R_max

        if (R_prop <= R_max) and (u2 < acc):

            R[i] = R_prop
            i += 1

    return R


# -------------------------------------------------
# GENERACE POZIC HVĚZD
# -------------------------------------------------

def sample_mw_young_xy(n, rng, p):

    pitch = np.deg2rad(p.pitch_deg)

    phi0 = np.deg2rad(p.phi0_deg)

    n_arm = int(p.f_arm*n)
    n_ring = int(p.f_ring*n)
    n_disk = n - n_arm - n_ring

    x = np.zeros(n)
    y = np.zeros(n)

    idx = 0

    # disk

    if n_disk > 0:

        R = sample_exponential_R(n_disk,p.R_scale,p.R_min,p.R_max,rng)

        phi = rng.uniform(0,2*np.pi,n_disk)

        x[idx:idx+n_disk] = R*np.cos(phi)
        y[idx:idx+n_disk] = R*np.sin(phi)

        idx += n_disk

    # ring

    if n_ring > 0:

        R = rng.normal(p.ring_R0,p.ring_sigma,n_ring)

        phi = rng.uniform(0,2*np.pi,n_ring)

        x[idx:idx+n_ring] = R*np.cos(phi)
        y[idx:idx+n_ring] = R*np.sin(phi)

        idx += n_ring

    # spiral arms

    if n_arm > 0:

        arm_index = rng.integers(0,p.m_arms,n_arm)

        R_center = sample_exponential_R(n_arm,p.R_scale,p.arm_R_min,p.arm_R_max,rng)

        phi_arm0 = phi0 + 2*np.pi*arm_index/p.m_arms

        phi = phi_arm0 + (1/np.tan(pitch))*np.log(R_center/p.R_ref)

        R = R_center + rng.normal(0,p.sigma_arm,n_arm)

        x[idx:idx+n_arm] = R*np.cos(phi)
        y[idx:idx+n_arm] = R*np.sin(phi)

    perm = rng.permutation(n)

    return x[perm],y[perm]


# -------------------------------------------------
# VIZUALIZACE
# -------------------------------------------------

rng = np.random.default_rng(1)

params = MWYoungSFParams()

N = 60000

x,y = sample_mw_young_xy(N,rng,params)

sun = (-8.2,0)

radius = 1.0


# -------------------------------------------------
# 1) MAPA MLÉČNÉ DRÁHY
# -------------------------------------------------

plt.figure(figsize=(8,8))

plt.scatter(x,y,s=1,alpha=0.3)

plt.scatter(sun[0],sun[1],color="yellow",s=150,label="Sun")

circle = plt.Circle(sun,radius,color="red",fill=False)

plt.gca().add_patch(circle)

plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")

plt.title("Toy Milky Way model")

plt.axis("equal")

plt.legend()

plt.show()


# -------------------------------------------------
# 2) EXPONENCIÁLNÍ DISK
# -------------------------------------------------

R = np.linspace(0,15,400)

Sigma = np.exp(-R/params.R_scale)

plt.figure()

plt.plot(R,Sigma)

plt.xlabel("R (kpc)")
plt.ylabel("Surface density")

plt.title("Exponential disk profile")

plt.show()


# -------------------------------------------------
# 3) SPIRÁLNÍ RAMENA
# -------------------------------------------------

phi = np.linspace(0,4*np.pi,2000)

pitch = np.deg2rad(params.pitch_deg)

plt.figure(figsize=(7,7))

for i in range(params.m_arms):

    phi0 = np.deg2rad(params.phi0_deg) + 2*np.pi*i/params.m_arms

    R = params.R_ref*np.exp((phi-phi0)*np.tan(pitch))

    mask = (R>params.arm_R_min) & (R<params.arm_R_max)

    x_arm = R[mask]*np.cos(phi[mask])
    y_arm = R[mask]*np.sin(phi[mask])

    plt.plot(x_arm,y_arm)

plt.axis("equal")

plt.title("Logarithmic spiral arms")

plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")

plt.show()


# -------------------------------------------------
# 4) MOLEKULÁRNÍ RING
# -------------------------------------------------

phi = np.linspace(0,2*np.pi,400)

R = params.ring_R0

x_ring = R*np.cos(phi)
y_ring = R*np.sin(phi)

plt.figure(figsize=(6,6))

plt.plot(x_ring,y_ring)

plt.axis("equal")

plt.title("Molecular ring")

plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")

plt.show()




# -------------------------------------------------
# 5) KOMPLETNÍ MODEL NA JEDNOM GRAFU
# -------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt


plt.figure(figsize=(9, 9))
phi = np.linspace(0, 4 * np.pi, 2000)
pitch = np.deg2rad(params.pitch_deg)
colors = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00"] 

# 1. Spirální ramena
for i in range(params.m_arms):
    phi0 = np.deg2rad(params.phi0_deg) + 2 * np.pi * i / params.m_arms
    R = params.R_ref * np.exp((phi - phi0) * np.tan(pitch))
    
   
    mask = (R > params.arm_R_min) & (R < params.arm_R_max)
    x_arm = R[mask] * np.cos(phi[mask])
    y_arm = R[mask] * np.sin(phi[mask])

    plt.plot(x_arm, y_arm, linewidth=2.5, color=colors[i], label=f"Spiral arm {i+1}")

# 2. Molekulární prstenec
phi_ring = np.linspace(0, 2 * np.pi, 500)
R_ring = params.ring_R0
x_ring = R_ring * np.cos(phi_ring)
y_ring = R_ring * np.sin(phi_ring)

plt.plot(x_ring, y_ring, color="purple", linewidth=3, linestyle='--', label="Molecular ring (4.5 kpc)")

# 3. Galaktické centrum a Slunce
plt.scatter(0, 0, color="black", s=100, marker='P', label="Galactic Center", zorder=5)
plt.scatter(sun[0], sun[1], color="gold", edgecolors="black", s=100, label="Sun", zorder=5)

# 4. (1 kpc)
det_circle = plt.Circle((sun[0], sun[1]), 1.0, color='black', fill=False, 
                        linestyle=':', linewidth=1.5, label='1 kpc horizon')
plt.gca().add_patch(det_circle)


plt.axis("equal")
plt.xlim(-15, 15)
plt.ylim(-15, 15)
plt.xlabel("x (kpc)")
plt.ylabel("y (kpc)")
plt.title("Structural Components of the Milky Way Toy Model", fontsize=18, pad=20)
plt.legend(loc='upper right', frameon=True, fontsize=14)
plt.show()

from scipy.stats import gaussian_kde

plt.figure(figsize=(14, 14))


xy = np.vstack([x, y])
kde = gaussian_kde(xy)


grid_size = 200
grid_lim = 15
grid_lin = np.linspace(-grid_lim, grid_lim, grid_size)
X, Y = np.meshgrid(grid_lin, grid_lin)
positions = np.vstack([X.ravel(), Y.ravel()])


Z = kde(positions).reshape(X.shape)


im = plt.imshow(Z, origin="lower", extent=[-grid_lim, grid_lim, -grid_lim, grid_lim],
                cmap="magma", aspect='equal')


cbar = plt.colorbar(im)
cbar.set_label("Relative Stellar Density (KDE)", fontsize=12)


plt.scatter(sun[0], sun[1], color="cyan", s=80, edgecolors="white", label="Sun")
sun_circle = plt.Circle((sun[0], sun[1]), 1.0, color='white', fill=False, 
                        linestyle='--', linewidth=1.2, label='1 kpc horizon')
plt.gca().add_patch(sun_circle)


plt.xlabel("x (kpc)", fontsize=16)
plt.ylabel("y (kpc)", fontsize=16)
plt.title("Simulated RSG Population Density in the Milky Way", fontsize=18, pad=20)
plt.legend(loc='upper right', labelcolor='white', frameon=False)

plt.show()