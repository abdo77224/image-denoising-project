# Image Denoising — Guide de passation A à Z
Master IA | Groupe de trois | Traitement d’images avancé

## 1. Objectif
Comparer DRANet (attention résiduelle), MWDCNN (convolution dynamique et ondelettes) et DCANet (estimation du bruit et double branche). Une image propre X reçoit un bruit N pour former Y. Le réseau apprend à restituer X. PSNR et SSIM mesurent la qualité.

## 2. Personne 1 — Travail effectué et restant
Sujet choisi, trois articles étudiés, rapport théorique préparé, architectures réimplémentées et corrigées en consultant les dépôts officiels. DRANet : 128 canaux et partage de poids ; MWDCNN : db3 ; DCANet : dilatations corrigées. Voir AUDIT.md pour les adaptations. Le PDF est un brouillon à actualiser, pas un rapport final. Les tests PyTorch restent à exécuter : ouvrir 01_Tests_Colab.ipynb sur https://colab.research.google.com/ (Importer un notebook), exécuter les cellules, sélectionner Image_Denoising_Corrige.zip à la demande. Transmettre TEST_RESULTS.txt et ZIP aux collègues. Aucun résultat expérimental n'est encore acquis.

## 3. Personne 2 — Données et entraînement
Sources : https://github.com/SaoYan/DnCNN-PyTorch/tree/master/data/train (BSD400) ; https://github.com/cszn/FFDNet/tree/master/testsets/BSD68 (test). Dans Colab : `!git clone --depth 1 https://github.com/SaoYan/DnCNN-PyTorch.git /content/dncnn_data` puis `!git clone --depth 1 https://github.com/cszn/FFDNet.git /content/ffdnet_data`. Vérifier les dossiers data/train et testsets/BSD68, compter les images, vérifier absence de doublons entre ensembles. Garder les images propres. Réserver une partie de BSD400 pour validation, sans utiliser BSD68 pour choisir les hyperparamètres. Convertir en grayscale, normaliser [0,1], extraire patches 64×64 (adaptation Colab). Générer AWGN avec sigma tiré uniformément entre 0 et 50 : noisy = clean + torch.randn_like(clean)*sigma/255. Ne pas clipper le bruit durant l’entraînement ; appliquer la même convention aux trois modèles. Utiliser les classes dans models/, sortie image restaurée. Écrire le Dataset/DataLoader et la boucle d’entraînement : Adam, MSE entre sortie et clean, LR 1e-4, batch initial 4, même séquence de patches et bruits pour chaque modèle. Faire un essai 10 étapes puis fixer un budget commun réaliste (objectif 20 000 étapes si possible), documenter le nombre réel, le temps et le GPU. Sauvegarder checkpoints sur Google Drive, avec configuration, seed, optimizer et étape. Ne pas prétendre reproduire les résultats publiés. En cas de mémoire insuffisante réduire le batch pour tous. Livrables : notebook de training, split, configuration, courbes de loss, trois .pth.

## 4. Personne 3 — Évaluation
Récupérer les trois checkpoints et la configuration exacte. Charger state_dict, model.eval(), torch.no_grad(). Sur BSD68 propre, créer une seule version bruitée par image et condition (seed fixe) et la donner aux trois modèles. AWGN sigma 15,25,50. Deux contextes supplémentaires : sel et poivre (2%,5%,10% des pixels remplacés par 0 ou 1) ; Poisson (torch.poisson(clean*lambda)/lambda, lambda 60,30,10). Ce sont des tests hors distribution pour les modèles entraînés sur Gaussian, pas des modèles optimisés pour ces bruits. Clip des sorties à [0,1]. Calculer PSNR et SSIM avec skimage.metrics (data_range=1), par image, puis moyenne et écart-type. Inclure baseline image bruitée. Mesurer temps d’inférence sur même appareil (synchroniser CUDA avant/après). Produire CSV par image et condition, tableaux moyens, graphiques et exemples visuels identiques pour les trois modèles. Montrer aussi les échecs : textures, contours, artefacts. Aucun chiffre inventé.

## 5. Rapport et soutenance
Actualiser les annexes et les descriptions selon le code réellement utilisé. Séparer résultats publiés et résultats du groupe. Décrire protocole commun, adaptations, limites, deux contextes supplémentaires. Préparer 10 minutes : problème, trois méthodes, protocole, résultats et conclusion. Tous les membres comprennent les trois architectures.

## Références
DRANet : https://doi.org/10.1016/j.patcog.2024.110291 ; https://github.com/WenCongWu/DRANet
MWDCNN : https://doi.org/10.1016/j.patcog.2022.109050 ; https://github.com/hellloxiaotian/MWDCNN
DCANet : https://doi.org/10.1007/s00530-024-01469-8 ; https://github.com/WenCongWu/DCANet

Les choix de protocole sont proposés pour Colab gratuit, à valider par le groupe. Le téléchargement des datasets et les tests Colab ne sont pas exécutés ici. Les notebooks de training et d’évaluation restent à écrire par les personnes 2 et 3.
