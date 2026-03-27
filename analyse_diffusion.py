#!/usr/bin/env python3

# Commande: data/data3.csv --output results

import argparse
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress


parser = argparse.ArgumentParser()
parser.add_argument("file", help="Fichier CSV")
parser.add_argument("--dt", type=float, default=0.05, help="Pas de temps entre deux frames")
parser.add_argument("--px-to-d", type=float, default=0.11, help="Convertion 1 pixel distance en micro metre")
parser.add_argument("--frame-hist", type=int, default=None, help="Frame pour la methode 1")
parser.add_argument("--bins", type=int, default=80, help="Nombre de bins pour l'histogramme")
parser.add_argument("--output", default="resultats_diffusion", help="Dossier de sortie")
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

# ========================= Extraire du fichier les trucs =========================

df0 = pd.read_csv(args.file, decimal=",")
df0.columns = [str(c).strip() for c in df0.columns]

if "Frame" not in df0.columns:
    raise ValueError("Le fichier doit contenir une colonne 'Frame'.")

# On cherche automatiquement les particules disponibles : X1,Y1,X2,Y2,...
nums_x = []
nums_y = []

for col in df0.columns:
    m = re.match(r"X(\d+)$", col, re.IGNORECASE)
    if m:
        nums_x.append(int(m.group(1)))
    m = re.match(r"Y(\d+)$", col, re.IGNORECASE)
    if m:
        nums_y.append(int(m.group(1)))

particles = sorted(list(set(nums_x).intersection(set(nums_y))))

if len(particles) == 0:
    raise ValueError("Aucune paire Xn/Yn trouvee.")

# ============== Faire les tableaux compliqués  =========================

all_parts = []

for p in particles:
    temp = df0[["Frame", f"X{p}", f"Y{p}"]].copy()
    temp.columns = ["frame", "x", "y"]
    temp["particle"] = p
    temp = temp.dropna()
    all_parts.append(temp)

traj = pd.concat(all_parts, ignore_index=True)
traj = traj[["particle", "frame", "x", "y"]]
traj = traj.sort_values(["particle", "frame"])

# Position initiale de chaque particule
first = traj.groupby("particle").first().reset_index()
first = first[["particle", "frame", "x", "y"]]
first.columns = ["particle", "frame0", "x0", "y0"]

traj = traj.merge(first, on="particle")
traj["t"] = (traj["frame"] - traj["frame0"]) * args.dt
traj["dx"] = (traj["x"] - traj["x0"]) * args.px_to_d
traj["dy"] = (traj["y"] - traj["y0"]) * args.px_to_d
traj["msd"] = (traj["dx"]**2 + traj["dy"]**2)

# ========================= Methode 1 =========================

frames = sorted(traj["frame"].unique())

if args.frame_hist is None:
    frame_hist = int(frames[-1])
else:
    frame_hist = args.frame_hist

m1 = traj[traj["frame"] == frame_hist].copy()

if len(m1) == 0:
    raise ValueError("Frame demande introuvable.")

# Toutes les particules doivent etre au meme temps pour ce frame
if not np.allclose(m1["t"].values, m1["t"].values[0]):
    raise ValueError("Le frame choisi ne correspond pas au meme temps pour toutes les particules.")

t_analyse = float(m1["t"].values[0])
if t_analyse <= 0:
    raise ValueError("Le temps choisi vaut 0. Il faut un frame apres la position initiale.")

dx = traj["dx"].values #m1 est le tab avec pour la frame n°, le delta pour chq particule (= p lignes). Si on veut le delta à chq frame alors faut écrire traj.
dy = traj["dy"].values

if len(dx) > 1:
    var_x = np.var(dx, ddof=1)
    var_y = np.var(dy, ddof=1)
else:
    var_x = np.var(dx)
    var_y = np.var(dy)

D_x = var_x / (2 * t_analyse)
D_y = var_y / (2 * t_analyse)
D_moyen = (D_x + D_y) / 2

plt.figure(figsize=(9, 5))
plt.hist(dx, bins=args.bins, alpha=0.6, label="Δx = x - x0")
plt.hist(dy, bins=args.bins, alpha=0.6, label="Δy = y - y0")
plt.axvline(0, linestyle="--", linewidth=1)
plt.xlabel("Deplacement algebrique")
plt.ylabel("Nombre de particules")
plt.title(f"Methode 1 - Histogrammes au frame {frame_hist} (t = {t_analyse:g})")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.output, "methode1_histogrammes.png"), dpi=200)
plt.close()

res1 = pd.DataFrame({
    "frame_analyse": [frame_hist],
    "t_analyse": [t_analyse],
    "N_particules": [len(m1)],
    "variance_dx": [var_x],
    "variance_dy": [var_y],
    "D_x": [D_x],
    "D_y": [D_y],
    "D_moyen": [D_moyen],
})
res1.to_csv(os.path.join(args.output, "methode1_resultats.csv"), index=False)


# ========================= Methode 2 =========================

plt.figure(figsize=(9, 6))
res_particles = []

for p in particles:
    part = traj[traj["particle"] == p].copy()
    part = part.sort_values("t")

    t = part["t"].values.astype(float)
    msd = part["msd"].values.astype(float)

    plt.plot(t, msd, marker="o", markersize=3, linewidth=1.5, label=f"Particule {p}")

    if len(t) < 2 or np.allclose(t, t[0]):
        pente = np.nan
        inter = np.nan
        r = np.nan
        pvalue = np.nan
        stderr = np.nan
        D = np.nan
    else:
        fit = linregress(t, msd)
        pente = fit.slope
        inter = fit.intercept
        r = fit.rvalue
        pvalue = fit.pvalue
        stderr = fit.stderr
        D = pente / 4

    res_particles.append({
        "particle": p,
        "n_points": len(part),
        "slope": pente,
        "intercept": inter,
        "rvalue": r,
        "pvalue": pvalue,
        "stderr": stderr,
        "D": D,
    })

# MSD moyen
msd_moyen = traj.groupby("t")["msd"].mean().reset_index()
msd_moyen.columns = ["t", "msd_mean"]

if len(msd_moyen) >= 2:
    fit_moy = linregress(msd_moyen["t"], msd_moyen["msd_mean"])
    pente_moy = fit_moy.slope
    inter_moy = fit_moy.intercept
    r_moy = fit_moy.rvalue
    D_fit_moy = pente_moy / 4

    yfit = pente_moy * msd_moyen["t"] + inter_moy
    #plt.ylim(0, 0.2)
    plt.plot(msd_moyen["t"], msd_moyen["msd_mean"], linewidth=3, label="MSD moyen")
    plt.plot(msd_moyen["t"], yfit, linestyle="--", linewidth=2, label=f"Fit moyen : D = {D_fit_moy:.4g}")
else:
    pente_moy = np.nan
    inter_moy = np.nan
    r_moy = np.nan
    D_fit_moy = np.nan
    plt.plot(msd_moyen["t"], msd_moyen["msd_mean"], linewidth=3, label="MSD moyen")

plt.xlabel("Temps")
plt.ylabel("MSD = (x-x0)^2 + (y-y0)^2")
plt.title("Methode 2 - Evolution du MSD des particules")
plt.grid(True, alpha=0.3)
plt.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(args.output, "methode2_msd.png"), dpi=200)
plt.close()

res2_particles = pd.DataFrame(res_particles)
res2_particles.to_csv(os.path.join(args.output, "methode2_resultats_par_particule.csv"), index=False)

res2_resume = pd.DataFrame({
    "D_moyen_sur_particules": [res2_particles["D"].mean(skipna=True)],
    "D_mediane_sur_particules": [res2_particles["D"].median(skipna=True)],
    "D_fit_MSD_moyen": [D_fit_moy],
    "slope_fit_MSD_moyen": [pente_moy],
    "intercept_fit_MSD_moyen": [inter_moy],
    "r_fit_MSD_moyen": [r_moy],
    "n_particules": [traj["particle"].nunique()],
    "n_instants": [traj["t"].nunique()],
})
res2_resume.to_csv(os.path.join(args.output, "methode2_resume.csv"), index=False)

# ========================== Mini résumé =====================

with open(os.path.join(args.output, "resume.txt"), "w", encoding="utf-8") as f:
    f.write("Analyse terminee\n")
    f.write(f"Fichier analyse : {args.file}\n")
    f.write(f"Nombre de particules detectees : {len(particles)}\n")
    f.write(f"IDs detectes : {particles}\n")
    f.write(f"Nombre total de frames : {df0['Frame'].nunique()}\n\n")

    f.write("Methode 1\n")
    f.write(res1.to_string(index=False))
    f.write("\n\n")

    f.write("Methode 2 - Resume\n")
    f.write(res2_resume.to_string(index=False))
    f.write("\n\n")

    f.write("Methode 2 - Par particule\n")
    f.write(res2_particles.to_string(index=False))
    f.write("\n")

print("Analyse terminee.")
print(f"Particules detectees : {particles}")
print(f"Resultats ecrits dans : {os.path.abspath(args.output)}")
print("Methode 1 :")
print(res1.to_string(index=False))
print("\nMethode 2 - Par particules :")
print(res2_particles.to_string(index=False))
print("\nMethode 2 - Resume :")
print(res2_resume.to_string(index=False))
