"""
Probleme 2 - Authentification biometrique et modelisation probabiliste
======================================================================

Un systeme biometrique reconnait correctement un utilisateur avec p = 0.95.
On effectue n = 20 connexions independantes.
X = nombre de connexions correctement reconnues.

Partie theorique
----------------
1) X compte le nombre de succes (reconnaissance correcte) sur n epreuves
   independantes, chacune a deux issues (reconnu / non reconnu) avec une
   probabilite de succes constante p. -> schema de Bernoulli repete.
2) X suit une loi BINOMIALE :  X ~ B(n=20, p=0.95)
       P(X=k) = C(n,k) p^k (1-p)^(n-k),  k = 0..20
3) P(X=18) et P(X>=19) (calcul ci-dessous).
4) E(X) = n*p = 19 ;  Var(X) = n*p*(1-p) = 0.95 ;  ecart-type = sqrt(0.95).
5) Le modele binomial est adapte : connexions independantes, meme proba de
   succes a chaque essai, nombre fixe d'essais, variable = nombre de succes.

Approximation normale (n = 200)
-------------------------------
Pour n = 200, X ~ approx N(mu, sigma^2) avec
   mu = n*p = 190 ,  sigma^2 = n*p*(1-p) = 9.5
"""

import numpy as np
from scipy.stats import binom, norm
import matplotlib.pyplot as plt


def partie_theorique():
    n, p = 20, 0.95
    print("=========== PARTIE THEORIQUE (n=20, p=0.95) ===========")
    print("1) X = nb de connexions correctes sur 20 essais independants -> schema de Bernoulli repete.")
    print(f"2) X suit une loi binomiale B(n={n}, p={p}).")

    # 3) P(X=18) et P(X>=19)
    P_X_18 = binom.pmf(18, n, p)
    P_X_sup19 = binom.pmf(19, n, p) + binom.pmf(20, n, p)  # = P(X>=19)
    print(f"3) P(X=18)  = {P_X_18:.6f}  (~ {P_X_18*100:.2f}%)")
    print(f"   P(X>=19) = {P_X_sup19:.6f}  (~ {P_X_sup19*100:.2f}%)")

    # 4) Esperance et variance
    E = n * p
    V = n * p * (1 - p)
    print(f"4) E(X) = n*p = {E}")
    print(f"   Var(X) = n*p*(1-p) = {V}")
    print(f"   ecart-type = {np.sqrt(V):.6f}")
    print("5) Modele binomial adapte : essais independants, p constante, n fixe, X = nb de succes.")
    print()


def simulation_python(n=20, p=0.95, N=1000, seed=42):
    print("=========== SIMULATION PYTHON ===========")
    print("1) Bibliotheques : numpy, scipy.stats, matplotlib.pyplot")

    rng = np.random.default_rng(seed)
    # 2) & 3) Simuler N experiences de X ~ B(n,p), stocker dans x
    x = rng.binomial(n, p, size=N)

    # 4) Statistiques empiriques
    moyenne_emp = np.mean(x)
    variance_emp = np.var(x)          # variance empirique (population)
    ecart_type_emp = np.std(x)
    print(f"2-3) {N} simulations de X ~ B({n},{p}) stockees dans x.")
    print(f"4) moyenne empirique   = {moyenne_emp:.4f}")
    print(f"   variance empirique  = {variance_emp:.4f}")
    print(f"   ecart-type empirique= {ecart_type_emp:.4f}")

    # 5) Comparaison theorique / empirique
    E, V = n * p, n * p * (1 - p)
    print(f"5) E(X) theorique = {E}  vs moyenne empirique = {moyenne_emp:.4f}")
    print(f"   Var(X) theorique = {V}  vs variance empirique = {variance_emp:.4f}")
    print("   -> valeurs proches, l'echantillon de 1000 tirages approche bien la loi.")

    # 8) Probabilites experimentales
    P_X_18_exp = np.mean(x == 18)
    P_X_sup19_exp = np.mean(x >= 19)
    print(f"8) P(X=18)  experimentale = {P_X_18_exp:.4f}  (theorique {binom.pmf(18,n,p):.4f})")
    print(f"   P(X>=19) experimentale = {P_X_sup19_exp:.4f}  (theorique {binom.pmf(19,n,p)+binom.pmf(20,n,p):.4f})")

    # 6-7) Histogramme + moyenne theorique et empirique
    plt.figure(figsize=(9, 5))
    bins = np.arange(x.min() - 0.5, x.max() + 1.5, 1)
    plt.hist(x, bins=bins, density=True, color="skyblue",
             edgecolor="black", alpha=0.8, label="Simulations")
    plt.axvline(E, color="red", linestyle="--", linewidth=2,
                label=f"Moyenne theorique = {E}")
    plt.axvline(moyenne_emp, color="green", linestyle="-", linewidth=2,
                label=f"Moyenne empirique = {moyenne_emp:.2f}")
    plt.title("Probleme 2 - Histogramme des simulations de X ~ B(20, 0.95)")
    plt.xlabel("Nombre de connexions correctement reconnues")
    plt.ylabel("Frequence")
    plt.legend()
    plt.tight_layout()
    plt.savefig("p2_histogramme.png", dpi=120)
    print("   -> graphique enregistre : p2_histogramme.png")

    # 9) Interpretation
    print("9) Le systeme reconnait en moyenne ~19/20 connexions : tres fiable.")
    print("   Les frequences experimentales collent aux probabilites theoriques.")
    print()


def approximation_normale(n=200, p=0.95):
    print("=========== APPROXIMATION PAR UNE LOI NORMALE (n=200) ===========")
    mu = n * p
    sigma2 = n * p * (1 - p)
    sigma = np.sqrt(sigma2)
    # 1) Parametres
    print(f"1) mu = n*p = {mu} ;  sigma^2 = n*p*(1-p) = {sigma2} ;  sigma = {sigma:.4f}")

    # 2) Signification
    print("2) X>=185 : au moins 185 des 200 connexions reconnues.")
    print("   180<=X<=195 : nombre de reconnaissances comprises entre 180 et 195.")

    # 3) Calcul P(X>=185) et P(180<=X<=195) via N(mu, sigma^2)
    #    (avec correction de continuite pour coller a la loi discrete)
    P_sup185 = 1 - norm.cdf(185 - 0.5, mu, sigma)          # P(X >= 185)
    P_180_195 = norm.cdf(195 + 0.5, mu, sigma) - norm.cdf(180 - 0.5, mu, sigma)
    print(f"3) P(X>=185)      ~ {P_sup185:.4f}  (~ {P_sup185*100:.2f}%)")
    print(f"   P(180<=X<=195) ~ {P_180_195:.4f}  (~ {P_180_195*100:.2f}%)")

    # Sans correction de continuite (pour reference)
    P_sup185_b = 1 - norm.cdf(185, mu, sigma)
    P_180_195_b = norm.cdf(195, mu, sigma) - norm.cdf(180, mu, sigma)
    print(f"   (sans correction : P(X>=185) ~ {P_sup185_b:.4f}, "
          f"P(180<=X<=195) ~ {P_180_195_b:.4f})")

    # 4) Fiabilite / stabilite
    print("4) P(X>=185) eleve => le systeme reconnait presque toujours >=92.5% des connexions.")
    print("   La distribution est concentree autour de mu=190 (sigma~3.08) : systeme stable.")
    # 5) Interpretation
    print("5) En contexte biometrique : taux d'echec faible et regulier, authentification fiable.")
    print()


if __name__ == "__main__":
    partie_theorique()
    simulation_python()
    approximation_normale()
    plt.show()
