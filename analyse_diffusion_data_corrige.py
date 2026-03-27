#!/usr/bin/env python3

import argparse
import os
import re
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

#python analyse_diffusion_data.py --data-dir data --dt 1 --output results

parser = argparse.ArgumentParser()
parser.add_argument("--data-dir", default="data", help="Dossier qui contient tous les CSV")
parser.add_argument("--dt", type=float, default=0.05, help="Pas de temps entre deux frames")
parser.add_argument("--px-to-d", type=float, default=0.11, help="Convertion 1 pixel distance en mm")
parser.add_argument("--frame-hist", type=int, default=None, help="Frame relative pour la methode 1")
parser.add_argument("--bins", type=int, default=80, help="Nombre de bins pour l'histogramme")
parser.add_argument("--output", default="results", help="Dossier de sortie")
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

# ========================= Glob les fichiers ===============================

csv_files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))

if len(csv_files) == 0:
    raise ValueError(f"Aucun fichier CSV trouve dans le dossier : {args.data_dir}")

all_parts = []
all_particle_names = []
info_fichiers = []

for csv_file in csv_files:
    df = pd.read_csv(
        csv_file,
        decimal=",",
        skipinitialspace=True,
        na_values=["", " "]
    )
    df.columns = [str(c).strip() for c in df.columns]

    if "Frame" not in df.columns:
        continue

    for col in df.columns:
        if col == "Frame":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.to_numeric(
                df[col].astype(str).str.strip().str.replace(",", ".", regex=False),
                errors="coerce"
            )

    df = df.dropna(subset=["Frame"]).copy()

    nums_x = []
    nums_y = []

    for col in df.columns:
        m = re.match(r"X(\d+)$", col, re.IGNORECASE)
        if m:
            nums_x.append(int(m.group(1)))

        m = re.match(r"Y(\d+)$", col, re.IGNORECASE)
        if m:
            nums_y.append(int(m.group(1)))

    particles = sorted(list(set(nums_x).intersection(set(nums_y))))

    if len(particles) == 0:
        continue

    info_fichiers.append({
        "fichier": os.path.basename(csv_file),
        "n_frames": df["Frame"].nunique(),
        "n_particules": len(particles),
    })

    base = os.path.splitext(os.path.basename(csv_file))[0]

    for p in particles:
        temp = df[["Frame", f"X{p}", f"Y{p}"]].copy()
        temp.columns = ["frame", "x", "y"]
        temp = temp.dropna()

        if len(temp) == 0:
            continue

        nom = base + "_P" + str(p)
        temp["particle"] = nom
        temp["particle_num"] = p
        temp["source_file"] = os.path.basename(csv_file)
        temp = temp.sort_values("frame").reset_index(drop=True)

        all_particle_names.append(nom)
        all_parts.append(temp)

if len(all_parts) == 0:
    raise ValueError("Aucune trajectoire exploitable trouvee dans les CSV.")

traj = pd.concat(all_parts, ignore_index=True)
traj = traj[["source_file", "particle", "particle_num", "frame", "x", "y"]]
traj = traj.sort_values(["particle", "frame"]).reset_index(drop=True)

#============================ Faire les tableaux compliqués zebi ===========================

first = traj.groupby("particle").first().reset_index()
first = first[["particle", "frame", "x", "y"]]
first.columns = ["particle", "frame0", "x0", "y0"]

traj = traj.merge(first, on="particle")
traj["frame_rel"] = traj["frame"] - traj["frame0"]
traj["t"] = traj["frame_rel"] * args.dt
traj["dx"] = (traj["x"] - traj["x0"]) * args.px_to_d
traj["dy"] = (traj["y"] - traj["y0"]) * args.px_to_d
traj["msd"] = traj["dx"]**2 + traj["dy"]**2

particles = sorted(traj["particle"].unique())

# ========================= Méthode 1 ===========================

max_frames_rel = traj.groupby("particle")["frame_rel"].max()
frame_hist_auto = int(max_frames_rel.min())

if args.frame_hist is None:
    frame_hist = frame_hist_auto
else:
    frame_hist = args.frame_hist

m1 = traj[traj["frame_rel"] == frame_hist].copy()

if len(m1) == 0:
    raise ValueError("Frame relative demandee introuvable.")

# On garde seulement les particules qui ont bien ce temps-la
m1 = m1.groupby("particle").head(1).copy()

if len(m1) == 0:
    raise ValueError("Aucune particule n'a ce frame relatif.")

if not np.allclose(m1["t"].values, m1["t"].values[0]):
    raise ValueError("Le temps choisi n'est pas le meme pour toutes les particules retenues.")

t_analyse = float(m1["t"].values[0])
if t_analyse <= 0:
    raise ValueError("Le temps choisi vaut 0. Il faut au moins une frame apres la position initiale.")

dx = traj["dx"].values #traj ou m1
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
plt.title(f"Methode 1 - Histogrammes au frame relatif {frame_hist} (t = {t_analyse:g})")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.output, "methode1_histogrammes.png"), dpi=200)
plt.close()

res1 = pd.DataFrame({
    "frame_relatif_analyse": [frame_hist],
    "t_analyse": [t_analyse],
    "N_particules": [len(m1)],
    "variance_dx": [var_x],
    "variance_dy": [var_y],
    "D_x": [D_x],
    "D_y": [D_y],
    "D_moyen": [D_moyen],
})
res1.to_csv(os.path.join(args.output, "methode1_resultats.csv"), index=False)

# ========================= Méthode 2 ========================

plt.figure(figsize=(9, 6))
res_particles = []

for p in particles:
    part = traj[traj["particle"] == p].copy()
    part = part.sort_values("t")

    t = part["t"].values.astype(float)
    msd = part["msd"].values.astype(float)

    plt.plot(t, msd, marker="o", markersize=3, linewidth=1.2, label=p)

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
        "source_file": part["source_file"].iloc[0],
        "n_points": len(part),
        "slope": pente,
        "intercept": inter,
        "rvalue": r,
        "pvalue": pvalue,
        "stderr": stderr,
        "D": D,
    })

msd_moyen = traj.groupby("t")["msd"].mean().reset_index()
msd_moyen.columns = ["t", "msd_mean"]

if len(msd_moyen) >= 2:
    fit_moy = linregress(msd_moyen["t"], msd_moyen["msd_mean"])
    pente_moy = fit_moy.slope
    inter_moy = fit_moy.intercept
    r_moy = fit_moy.rvalue
    D_fit_moy = pente_moy / 4

    yfit = pente_moy * msd_moyen["t"] + inter_moy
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
plt.legend(ncol=2, fontsize=8)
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
    "n_fichiers": [len(csv_files)],
})
res2_resume.to_csv(os.path.join(args.output, "methode2_resume.csv"), index=False)

# ============================= Résumé ==================================

with open(os.path.join(args.output, "resume.txt"), "w", encoding="utf-8") as f:
    f.write("Analyse terminee\n")
    f.write(f"Dossier analyse : {args.data_dir}\n")
    f.write(f"Nombre de fichiers CSV trouves : {len(csv_files)}\n")
    f.write(f"Nombre total de particules detectees : {len(particles)}\n")
    f.write(f"Nombre total de points : {len(traj)}\n\n")

    f.write("Details par fichier\n")
    if len(info_fichiers) > 0:
        f.write(pd.DataFrame(info_fichiers).to_string(index=False))
    else:
        f.write("Aucun fichier exploitable")
    f.write("\n\n")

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
print(f"Dossier analyse : {os.path.abspath(args.data_dir)}")
print(f"Nombre de fichiers CSV trouves : {len(csv_files)}")
print(f"Particules detectees : {len(particles)}")
print(f"Resultats ecrits dans : {os.path.abspath(args.output)}")
print("Methode 1 :")
print(res1.to_string(index=False))
print("\nMethode 2 - Resume :")
print(res2_resume.to_string(index=False))
