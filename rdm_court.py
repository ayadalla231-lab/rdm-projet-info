# RDM modulaire (version courte) : poutre isostatique ou hyperstatique
# pip install numpy matplotlib | Unités : m, kN, kN/m, kN.m
# Forces vers le BAS (+), moments HORAIRES (+), forces axiales vers la DROITE (+)
import math
import numpy as np
import matplotlib.pyplot as plt

# ---------- DONNÉES : modifiez ici ----------
L = 6
appuis = [("art", 0), ("simple", 6)]          # ("simple" | "art" | "enc", x)
charges = [
    ("force", 3, 10),                         # x, F
    ("repartie", 0, 6, 5),                    # a, b, q   (ou a, b, q1, q2)
    # ("moment", 1, 8),                       # x, C
    # ("axiale", 4, 5),                       # x, H
    # ("inclinee", 2, 10, 30),                # x, F, angle
]

# ---------- 1. Préparation ----------
def arrondi(x):
    return round(float(x), 9)

def preparer_charges(charges):
    forces, repartis, moments, axiales = [], [], [], []
    for c in charges:
        if c[0] == "force":
            forces.append((c[1], c[2]))
        elif c[0] == "inclinee":
            a = math.radians(c[3])
            forces.append((c[1], c[2] * math.sin(a)))
            axiales.append((c[1], c[2] * math.cos(a)))
        elif c[0] == "repartie":
            repartis.append((c[1], c[2], c[3], c[-1]))
        elif c[0] == "moment":
            moments.append((c[1], c[2]))
        elif c[0] == "axiale":
            axiales.append((c[1], c[2]))
    return forces, repartis, moments, axiales

def degre_hyperstatique(appuis, n=1):           # k = a + 2r + 3e - 3n  (n = nombre de barres)
    a = sum(t == "simple" for t, x in appuis)   # a : appuis simples (1 réaction)
    r = sum(t == "art" for t, x in appuis)      # r : articulations (2 réactions)
    e = sum(t == "enc" for t, x in appuis)      # e : encastrements (3 réactions)
    return a + 2*r + 3*e, a + 2*r + 3*e - 3*n   # (nombre d'inconnues, k)

def liste_noeuds(L, appuis, forces, repartis, moments, axiales):
    pts = [0, L] + [x for t, x in appuis] + [x for x, v in forces + moments + axiales]
    pts += [p for a, b, q1, q2 in repartis for p in (a, b)]
    return sorted({arrondi(p) for p in pts})

def creer_modele(L, appuis, charges):
    forces, repartis, moments, axiales = preparer_charges(charges)
    appuis = sorted(appuis, key=lambda s: s[1])
    r, h = degre_hyperstatique(appuis)
    if h < 0:
        raise ValueError("Structure instable (mécanisme) : ajoutez des appuis.")
    X = liste_noeuds(L, appuis, forces, repartis, moments, axiales)
    return dict(L=L, appuis=appuis, forces=forces, repartis=repartis,
                moments=moments, axiales=axiales, X=X, r=r, h=h)

def numero_noeud(m, x):
    return m["X"].index(arrondi(x))

# ---------- 2. Réactions (méthode de la rigidité) ----------
def rigidite_element(l):
    return np.array([[12, 6*l, -12, 6*l], [6*l, 4*l*l, -6*l, 2*l*l],
                     [-12, -6*l, 12, -6*l], [6*l, 2*l*l, -6*l, 4*l*l]]) / l**3

def charge_equivalente(l, q1, q2):
    return np.array([-l*(7*q1 + 3*q2)/20, -l*l*(3*q1 + 2*q2)/60,
                     -l*(3*q1 + 7*q2)/20, l*l*(2*q1 + 3*q2)/60])

def assembler(m):
    X = m["X"]
    n = len(X)
    K, F = np.zeros((2*n, 2*n)), np.zeros(2*n)
    for e in range(n - 1):
        l = X[e+1] - X[e]
        K[2*e:2*e+4, 2*e:2*e+4] += rigidite_element(l)
        for a, b, q1, q2 in m["repartis"]:
            if a < (X[e] + X[e+1]) / 2 < b:
                q = lambda x: q1 + (q2 - q1) * (x - a) / (b - a)
                F[2*e:2*e+4] += charge_equivalente(l, q(X[e]), q(X[e+1]))
    for x, P in m["forces"]:
        F[2*numero_noeud(m, x)] -= P
    for x, C in m["moments"]:
        F[2*numero_noeud(m, x) + 1] -= C
    return K, F

def ddl_bloques(m):
    b = []
    for t, x in m["appuis"]:
        i = numero_noeud(m, x)
        b += [2*i] + ([2*i + 1] if t == "enc" else [])
    return b

def resoudre(K, F, bloques):
    libres = [d for d in range(len(F)) if d not in bloques]
    u = np.zeros(len(F))
    if libres:
        A = K[np.ix_(libres, libres)]
        if np.linalg.matrix_rank(A) < len(libres):
            raise ValueError("Structure instable (mécanisme) : modifiez les appuis.")
        u[libres] = np.linalg.solve(A, F[libres])
    return u

def calculer_reactions(m):                      # (x, Ry haut, M horaire +, Rx droite)
    K, F = assembler(m)
    R = K @ resoudre(K, F, ddl_bloques(m)) - F
    H = sum(h for x, h in m["axiales"])
    reactions, libre = [], True
    for t, x in m["appuis"]:
        i = numero_noeud(m, x)
        Rx = -H if (t != "simple" and libre) else 0.0   # 1er appui qui bloque x
        libre = libre and t == "simple"
        reactions.append((x, R[2*i], -R[2*i + 1] if t == "enc" else 0.0, Rx))
    if H and libre:
        raise ValueError("Force axiale : il faut une articulation ou un encastrement.")
    return reactions

# ---------- 3. N, T, M (coupure, partie gauche) ----------
def a_gauche(xi, x, cote):                      # cote=-1 : juste avant x ; +1 : juste après
    return xi <= x + 1e-9 if cote > 0 else xi < x - 1e-9

def effet_repartie(x, a, b, q1, q2):            # résultante W et moment par rapport à x
    if x <= a:
        return 0.0, 0.0
    s, k = min(x, b) - a, (q2 - q1) / (b - a)
    W = q1*s + k*s*s/2
    return W, (x - a)*W - (q1*s*s/2 + k*s**3/3)

def efforts(x, m, reactions, cote=1):
    g = lambda xi: a_gauche(xi, x, cote)
    N = T = M = 0.0
    for xs, Ry, Mr, Rx in reactions:
        if g(xs):
            T += Ry; M += Ry*(x - xs) + Mr; N -= Rx
    for xf, P in m["forces"]:
        if g(xf):
            T -= P; M -= P*(x - xf)
    for xm, C in m["moments"]:
        M += C if g(xm) else 0
    for xa, H in m["axiales"]:
        N -= H if g(xa) else 0
    for a, b, q1, q2 in m["repartis"]:
        W, Mq = effet_repartie(x, a, b, q1, q2)
        T -= W; M -= Mq
    return N, T, M

def diagrammes(m, reactions, n=1000):
    f = lambda x, c: (x, *efforts(x, m, reactions, c))
    lignes = [f(x, 1) for x in np.linspace(0, m["L"], n + 1)
              if all(abs(x - c) > 1e-9 for c in m["X"])]
    for c in m["X"]:
        lignes += [f(c, -1), f(c, 1)]           # les deux côtés : on voit les sauts
    d = np.array(sorted(lignes, key=lambda p: p[0]))
    return d[:, 0], d[:, 1], d[:, 2], d[:, 3]

# ---------- 4. Affichage ----------
def afficher_reactions(m, reactions):
    t = [t for t, x in m["appuis"]]
    a, r, e = t.count("simple"), t.count("art"), t.count("enc")
    print(f"k = a + 2r + 3e - 3n = {a} + 2x{r} + 3x{e} - 3x1 = {m['h']}"
          f" ({'isostatique' if m['h'] == 0 else 'hyperstatique'})")
    for k, ((t, x), (xs, Ry, Mr, Rx)) in enumerate(zip(m["appuis"], reactions)):
        n = chr(65 + k)
        if t != "simple": print(f"  R{n}x = {Rx:9.3f} kN")
        print(f"  R{n}y = {Ry:9.3f} kN")
        if t == "enc": print(f"  M{n}  = {Mr:9.3f} kN.m (horaire +)")

def afficher_maximums(x, N, T, M):
    for nom, y in (("N", N), ("T", T), ("M", M)):
        i = abs(y).argmax()
        print(f"  |{nom}| max = {abs(y[i]):.3f} à x = {x[i]:.3f} m")

def tracer(x, N, T, M):
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 8))
    for a, y, t in zip(ax, (N, T, M), ("N (kN)", "T (kN)", "M (kN.m)")):
        a.plot(x, y); a.fill_between(x, y, 0, alpha=0.2); a.set_title(t); a.grid()
    ax[2].invert_yaxis(); ax[2].set_xlabel("x (m)")     # M tracé côté fibre tendue
    plt.tight_layout(); plt.show()

def main():
    modele = creer_modele(L, appuis, charges)
    reactions = calculer_reactions(modele)
    x, N, T, M = diagrammes(modele, reactions)
    afficher_reactions(modele, reactions)
    afficher_maximums(x, N, T, M)
    tracer(x, N, T, M)

main()
