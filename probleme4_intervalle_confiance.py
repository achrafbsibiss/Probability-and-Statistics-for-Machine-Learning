"""
Probleme 4 - Estimation de la moyenne et intervalle de confiance (abeilles)
===========================================================================

Echantillon de n = 100 abeilles, longueurs regroupees en classes :

   Classe      [3.5,4.5[ [4.5,5.5[ [5.5,6.5[ [6.5,7.5[ [7.5,8.5[ [8.5,9.5[ [9.5,10.5[
   Centre         4         5         6         7         8         9        10
   Effectif       1         2        23        46        24         3         1

Partie theorique
----------------
1) Echantillon complet = reconstruit a partir des centres repetes par effectif.
2) Moyenne empirique m_e = (1/n) sum n_i c_i ;
   Variance empirique V_e = (1/n) sum n_i (c_i - m_e)^2 ; ecart-type = sqrt(V_e).
3) Bons estimateurs (sans biais) :
       moyenne population : m_e (inchangee)
       variance population : s^2 = n/(n-1) * V_e  (variance corrigee)
4) IC 95% de la moyenne : m_e +/- z * s/sqrt(n), z = 1.96 (n grand).
5) Taille minimale n pour amplitude A = 2*z*s/sqrt(n) < 0.1 mm :
       n > (2*z*s / 0.1)^2
"""

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


def main():
    # 1) Listes : centres des classes et effectifs
    centres = [4, 5, 6, 7, 8, 9, 10]
    effectifs = [1, 2, 23, 46, 24, 3, 1]
    n = sum(effectifs)
    print(f"Effectif total n = {n}")

    # Echantillon complet reconstruit
    echantillon = np.repeat(centres, effectifs).astype(float)
    print(f"Taille de l'echantillon reconstruit : {echantillon.size}\n")

    # 2) Moyenne, variance, ecart-type empiriques (calcul numerique direct)
    m_e = np.mean(echantillon)
    V_e = np.var(echantillon)            # variance empirique (diviseur n)
    sigma_e = np.std(echantillon)
    print("=== Q2 : statistiques empiriques ===")
    print(f"moyenne empirique  m_e     = {m_e:.4f} mm")
    print(f"variance empirique V_e     = {V_e:.4f}")
    print(f"ecart-type empirique       = {sigma_e:.4f} mm\n")

    # 3) Bons estimateurs de la population
    var_pop = echantillon.var(ddof=1)    # = n/(n-1) * V_e
    s = np.sqrt(var_pop)
    print("=== Q3 : estimateurs de la population ===")
    print(f"estimateur moyenne population  = {m_e:.4f} mm")
    print(f"estimateur variance population = {var_pop:.4f}  (= n/(n-1)*V_e)")
    print(f"ecart-type corrige s           = {s:.4f} mm\n")

    # 4) Intervalle de confiance a 95% de la moyenne
    z = norm.ppf(0.975)                  # = 1.96
    erreur = z * s / np.sqrt(n)
    ic_bas, ic_haut = m_e - erreur, m_e + erreur
    amplitude = 2 * erreur
    print("=== Q4 : intervalle de confiance a 95% ===")
    print(f"z = {z:.4f}")
    print(f"IC 95% = [{ic_bas:.4f} ; {ic_haut:.4f}] mm")
    print(f"amplitude de l'IC = {amplitude:.4f} mm\n")

    # 7) Verification amplitude < 0.1 mm
    print("=== Q7 : amplitude < 0.1 mm ? ===")
    print(f"amplitude = {amplitude:.4f} mm -> {'OUI' if amplitude < 0.1 else 'NON'} (< 0.1 mm)\n")

    # 5 & 8) Taille minimale n pour amplitude < 0.1 mm
    A_cible = 0.1
    n_min_exact = (2 * z * s / A_cible) ** 2
    n_min = int(np.ceil(n_min_exact))
    print("=== Q5/Q8 : taille minimale de l'echantillon ===")
    print(f"n > (2*z*s / 0.1)^2 = {n_min_exact:.2f}")
    print(f"-> n_min = {n_min} abeilles")
    # verification
    amp_check = 2 * z * s / np.sqrt(n_min)
    print(f"   verification : amplitude avec n={n_min} -> {amp_check:.5f} mm (< 0.1)\n")

    # 9) Interpretation
    print("=== Q9 : interpretation statistique ===")
    print(f"La longueur moyenne des abeilles est estimee a {m_e:.2f} mm. Avec 95% de")
    print("confiance la vraie moyenne est dans l'IC ci-dessus. Pour une amplitude")
    print(f"< 0.1 mm (estimation plus precise) il faudrait ~{n_min} abeilles : plus")
    print("l'echantillon est grand, plus l'intervalle se resserre (precision ~ 1/sqrt(n)).")

    # 4) Histogramme : distribution des longueurs + moyenne empirique
    plt.figure(figsize=(9, 6))
    bins = np.arange(3.5, 11.5, 1.0)
    plt.hist(echantillon, bins=bins, color="gold", edgecolor="black",
             alpha=0.85, label="Distribution des longueurs")
    plt.axvline(m_e, color="red", linestyle="--", linewidth=2,
                label=f"Moyenne empirique = {m_e:.2f} mm")
    plt.title("Probleme 4 - Distribution des longueurs des abeilles")
    plt.xlabel("Longueur (mm)")
    plt.ylabel("Effectif")
    plt.legend()
    plt.tight_layout()
    plt.savefig("p4_histogramme.png", dpi=120)
    print("\n-> graphique enregistre : p4_histogramme.png")
    plt.show()


if __name__ == "__main__":
    main()
