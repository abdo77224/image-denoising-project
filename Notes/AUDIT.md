# Audit technique — rapport Image Denoising, annexe p. 27–29

## Périmètre et statut

Lecture directe de l'annexe du PDF fourni ; contrôle des prépublications et
des fichiers source publics des trois dépôts. Réécriture des modèles, sans
copie des checkpoints. Une architecture similaire n'implique pas une
reproduction numérique des performances des auteurs. Les différences
d'implémentation et les adaptations de bord doivent être conservées dans
le rapport final.

## DRANet

Source : [article, sections 3.1–3.3](https://arxiv.org/abs/2305.04269) ;
[réseau gaussien officiel](https://github.com/WenCongWu/DRANet/blob/main/gaussian_denoising/models/network.py).

- L'annexe utilise c=64 et cinq instances indépendantes par branche. Le
  dépôt utilise nc=128, un seul RAB appelé cinq fois, un seul HDRAB appelé
  cinq fois, et des convolutions head, tail, down et up partagées.
  Cette mutualisation explique comment la largeur élevée reste compatible
  avec le faible nombre de paramètres publié. Passer simplement à 128
  dans l'ancienne annexe aurait aggravé l'écart.
- RAB : deux convolutions partagées pour quatre opérations résiduelles,
  attention spatiale 5x5 avec ReLU avant sigmoid, puis addition résiduelle.
- HDRAB : huit convolutions, taux 1,2,3,4,3,2,1,1 ; connexions et activations
  alternées revues selon le forward officiel ; attention de canal réduction 8.
- Fusion : soustraction du résidu de chaque branche puis fusion et
  soustraction globale.
- Adaptation documentée : padding externe à droite/en bas vers un multiple
  de 4, au lieu du padding intermédiaire du code officiel. La sortie est
  recadrée. Sur tailles divisibles par 4 ce changement ne s'applique pas.

## MWDCNN

Sources : [article, sections 3.3–3.5](https://arxiv.org/pdf/2209.12394),
[réseau](https://github.com/hellloxiaotian/MWDCNN/blob/main/model/mwdcnn.py),
[WRB](https://github.com/hellloxiaotian/MWDCNN/blob/main/model_common/WRB.py),
[RDB](https://github.com/hellloxiaotian/MWDCNN/blob/main/model_common/RDB.py),
[convolution dynamique](https://github.com/hellloxiaotian/MWDCNN/blob/main/model_common/Dynamic_conv.py),
[configuration](https://github.com/hellloxiaotian/MWDCNN/blob/main/main/option.py).

- Le dépôt tranche l'incertitude de l'annexe : WRB utilise db3, DWT/IDWT
  à un niveau et mode zero. db3 devient donc la valeur par défaut ; Haar
  est conservé comme alternative expérimentale, pas comme choix officiel.
- La DWT convertit c canaux en 4c sous-bandes, le FE conserve 4c avant
  l'IDWT. Avec c=64, croissance 64, trois convolutions denses, fusion 1x1.
  Le FE réécrit est fonctionnellement équivalent à la concaténation dense
  et projection utilisée par WRB ; on omet le LFF inutilisé du RDB officiel
  sur ce chemin (donc nombre de paramètres potentiellement différent).
- Ajout des biais dynamiques mélangés par image comme dans le dépôt.
  Générateur de poids c -> 4 -> 4, softmax, convolution groupée par batch.
- DCB : l'article évoque une fusion linéaire, mais le forward officiel
  est séquentiel. Choix explicite : suivre ce dernier.
- RB : deux RDB, fusion x+r1+r2, puis deux convolutions et soustraction du bruit.
- Haar : inverse réécrit avec stack/flatten pour une rétropropagation claire.
- Adaptations : initialisation Kaiming et biais nuls au lieu de Xavier
  officiel ; padding externe commun et recadrage ; Haar optionnel.
- MWDCNN-B n'est pas une classe distincte : entraîner avec sigma aléatoire
  et nommer les résultats de cette version MWDCNN-B (réimplémentation).
  Les versions à sigma fixe exigent chacune leurs propres poids.

## DCANet

Sources : [prépublication, tableau 1 et équations 2–7](https://arxiv.org/pdf/2304.01498) ;
[réseau gaussien officiel](https://github.com/WenCongWu/DCANet/blob/main/gaussian_denoising/models/network.py).

- Les taux de la branche basse sont exactement
  1,2,3,4,5,6,7,8,7,6,5,4,3,2,1,1. L'annexe répétait 8 et non le dernier 1.
- 15 couches Conv+BN+ReLU puis 16e convolution de sortie sans BN/ReLU.
  Les sauts arrivent avant les convolutions 10 à 16, selon le forward
  officiel, et non après chaque couche de la seconde moitié.
- Branche U : 4 + 3 + 2 + 3 + 3 Conv+BN+ReLU puis une convolution de sortie,
  deux max-poolings et deux interpolations bilinéaires align_corners=True.
- SCAM : réduction de canal 8 au lieu de 16 ; fusion 1x1 au lieu de 3x3 ;
  ordre max/moyenne corrigé ; estimation du bruit à sept convolutions.
- Adaptation : padding externe, multiple de 4 et minimum 8 pour que BN
  puisse fonctionner même sur une petite image (batch=1). Le dépôt
  traite les dimensions impaires autrement ; pas d'équivalence exacte
  sur les bords.
- La carte de bruit est une représentation apprise, pas nécessairement
  une estimation calibrée de sigma.

## Validation

- Syntaxe Python : contrôlée localement par compilation.
- Tests PyTorch (forward, backpropagation, optimizer, tailles paires/impaires,
  petites images, RGB/gris, paramètres et dilatations, DWT/IDWT,
  indépendance des éléments de batch) : fournis, à lancer dans Colab.
- PyTorch absent dans l'environnement local : aucun résultat d'exécution
  PyTorch ni mesure PSNR/SSIM n'est revendiqué.
- Les checkpoints officiels ne sont ni intégrés ni testés ; ce code n'est
  pas compatible directement avec leurs clés state_dict.
- Prévoir une mesure réelle des paramètres avec les configurations par
  défaut, puis un test Colab de 500 itérations avant de choisir le budget
  d'entraînement et la taille des lots. Même nombre d'itérations ne
  signifie pas même coût de calcul.
- Avant la remise : remplacer les chiffres de paramètres de l'ancienne
  annexe par ceux mesurés ici ; ne pas modifier les chiffres publiés.

La comparaison scientifique et le rapport final restent à compléter après
un entraînement et une évaluation réels.

Contrôle numérique indépendant en NumPy : les formules Haar aller-retour
ont reconstruit un tenseur aléatoire float64 (2,3,12,14), avec erreur absolue
maximale de 4,44e-16. Cela valide l'algèbre, pas l'exécution PyTorch de l'IDWT
ni le modèle complet.
