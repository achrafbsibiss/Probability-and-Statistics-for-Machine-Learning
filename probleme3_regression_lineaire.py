"""
Probleme 3 - Regression lineaire (population mondiale)
======================================================

Donnees : annee X (1950..2020 par pas de 5) et population mondiale Y (milliards).

Reponses aux questions
----------------------
1) np.corrcoef(x,y)[0,1] = 0.9979... : coefficient de correlation lineaire tres
   proche de 1 -> forte correlation lineaire POSITIVE entre l'annee et la
   population ; un ajustement affine est pertinent. Signe attendu : positif.

2) np.polyfit(x,y,1) donne a = 0.07745714..., b = -148.77376...
   Droite de regression de y en x :   y = a*x + b
                                       y = 0.07746 x - 148.77

3) a*2050+b = 10.0134 milliards : le modele predit 10 milliards "atteints"
   vers 2050, alors que l'ONU annoncait 2057. L'ajustement lineaire prolonge
   une tendance droite alors que la croissance demographique ralentit
   (saturation) -> l'extrapolation lointaine est peu fiable : limite de la
   prevision par ajustement lineaire.

4) Contexte ML : a = pente = coefficient (poids) du modele, variation de y par
   unite de x. b = ordonnee a l'origine = biais (intercept). Le couple (a,b)
   sont les parametres appris du modele lineaire y = a*x + b.

5) En apprentissage automatique on actualise a et b par DESCENTE DE GRADIENT :
   on minimise l'erreur quadratique moyenne (MSE) et on met a jour
       a <- a - eta * dMSE/da ,   b <- b - eta * dMSE/db
   iterativement (eta = taux d'apprentissage), jusqu'a convergence.
"""

import numpy as np
import matplotlib.pyplot as plt


def main():
    # Series statistiques
    x = np.array([1950, 1955, 1960, 1965, 1970, 1975, 1980, 1985,
                  1990, 1995, 2000, 2005, 2010, 2015, 2020], dtype=float)
    y = np.array([2.54, 2.77, 3.03, 3.34, 3.70, 4.08, 4.46, 4.87,
                  5.33, 5.74, 6.14, 6.54, 6.96, 7.38, 7.80], dtype=float)

    # Coefficient de correlation lineaire
    r = np.corrcoef(x, y)[0, 1]
    print(f"Coefficient de correlation r = {r:.10f}")
    print(f"-> r proche de 1 : forte correlation lineaire POSITIVE.\n")

    # Droite de regression y = a*x + b
    a, b = np.polyfit(x, y, 1)
    print(f"a = {a}  (pente)")
    print(f"b = {b}  (ordonnee a l'origine)")
    print(f"Equation : y = {a:.8f} x + ({b:.6f})\n")

    # Prevision pour 2050
    pred_2050 = a * 2050 + b
    print(f"a*2050 + b = {pred_2050:.6f} milliards d'habitants")
    print("-> 10 milliards predits vers 2050 (ONU : 2057). L'extrapolation lineaire")
    print("   surestime car la croissance reelle ralentit : limite de la methode.\n")

    # Point moyen du nuage
    x_bar, y_bar = np.mean(x), np.mean(y)
    print(f"Point moyen G = ({x_bar:.2f}, {y_bar:.4f})")

    # Nuage de points + droite de regression + point moyen (croix)
    plt.figure(figsize=(9, 6))
    plt.scatter(x, y, color="blue", label="Nuage de points (x, y)")
    xx = np.linspace(x.min(), 2055, 200)
    plt.plot(xx, a * xx + b, color="red",
             label=f"Droite de regression : y = {a:.5f}x {b:.2f}")
    plt.scatter([x_bar], [y_bar], color="green", marker="x", s=200,
                linewidths=3, label=f"Point moyen G ({x_bar:.0f}, {y_bar:.2f})")
    plt.axhline(10, color="gray", linestyle=":", label="10 milliards")
    plt.title("Probleme 3 - Population mondiale et regression lineaire")
    plt.xlabel("Annee (x)")
    plt.ylabel("Population mondiale (milliards) (y)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("p3_regression.png", dpi=120)
    print("-> graphique enregistre : p3_regression.png")
    plt.show()


if __name__ == "__main__":
    main()
