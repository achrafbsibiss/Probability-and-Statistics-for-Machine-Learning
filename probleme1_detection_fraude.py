"""
Probleme 1 - Modelisation probabiliste d'un systeme de detection de courriels frauduleux
=========================================================================================

Donnees :
    F : "le courriel est frauduleux"
    D : "le systeme detecte une fraude"

    P(F)      = 0.25   -> 25% des courriels sont frauduleux
    P(D|F)    = 0.92   -> detection correcte d'une vraie fraude
    P(D|F^c)  = 0.06   -> fausse alerte sur un courriel non frauduleux

On en deduit :
    P(F^c)    = 1 - P(F)      = 0.75
    P(D^c|F)  = 1 - P(D|F)    = 0.08
    P(D^c|F^c)= 1 - P(D|F^c)  = 0.94
"""


def main():
    # 1) Traduction des donnees sous forme probabiliste
    P_F = 0.25            # P(F)
    P_Fc = 1 - P_F        # P(F^c)
    P_D_sachant_F = 0.92  # P(D | F)
    P_D_sachant_Fc = 0.06 # P(D | F^c)

    P_Dc_sachant_F = 1 - P_D_sachant_F    # P(D^c | F)
    P_Dc_sachant_Fc = 1 - P_D_sachant_Fc  # P(D^c | F^c)

    print("=== Donnees ===")
    print(f"P(F)        = {P_F}")
    print(f"P(F^c)      = {P_Fc}")
    print(f"P(D|F)      = {P_D_sachant_F}")
    print(f"P(D|F^c)    = {P_D_sachant_Fc}")
    print()

    # 2) Probabilite totale : P(D) = P(D|F)P(F) + P(D|F^c)P(F^c)
    P_D = P_D_sachant_F * P_F + P_D_sachant_Fc * P_Fc
    P_Dc = 1 - P_D
    print("=== Q2 : Probabilite qu'un courriel soit detecte comme frauduleux ===")
    print(f"P(D)  = P(D|F)P(F) + P(D|F^c)P(F^c)")
    print(f"P(D)  = {P_D_sachant_F}*{P_F} + {P_D_sachant_Fc}*{P_Fc} = {P_D}")
    print(f"P(D^c) = {P_Dc}")
    print()

    # 3) Theoreme de Bayes : P(F|D) = P(D|F)P(F) / P(D)
    P_F_sachant_D = (P_D_sachant_F * P_F) / P_D
    print("=== Q3 : Probabilite qu'un courriel detecte soit reellement frauduleux ===")
    print(f"P(F|D) = P(D|F)P(F) / P(D) = {P_F_sachant_D:.6f}  (~ {P_F_sachant_D*100:.2f}%)")
    print()

    # 4) P(F | D^c) : detecte comme NON frauduleux mais reellement frauduleux
    P_F_sachant_Dc = (P_Dc_sachant_F * P_F) / P_Dc
    print("=== Q4 : Probabilite qu'un courriel detecte 'non frauduleux' soit reellement frauduleux ===")
    print(f"P(F|D^c) = P(D^c|F)P(F) / P(D^c) = {P_F_sachant_Dc:.6f}  (~ {P_F_sachant_Dc*100:.2f}%)")
    print()

    # 5) Interpretation Machine Learning
    print("=== Q5 : Interpretation Machine Learning ===")
    print(
        "P(F|D) ~ 83.6% est la PRECISION (precision / valeur predictive positive) du detecteur :\n"
        "parmi les courriels signales comme fraude, ~83.6% le sont reellement, donc ~16.4%\n"
        "de fausses alertes (faux positifs).\n\n"
        "P(F|D^c) ~ 2.76% est le taux de fraudes manquees parmi les courriels juges surs\n"
        "(faux negatifs / 1 - valeur predictive negative). C'est faible : le systeme laisse\n"
        "passer peu de vraies fraudes, ce qui est rassurant pour la securite.\n\n"
        "En ML, ce sont les metriques cle d'un classifieur binaire : on arbitre entre\n"
        "faux positifs (utilisateur derange) et faux negatifs (fraude non bloquee)."
    )


if __name__ == "__main__":
    main()
