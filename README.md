# Comparaison : CNN from Scratch vs Transfer Learning - Animals-10

Projet réalisé par Kindi Batein Gloria 
Master IA, DIT

## 1. Objectif

Comparer deux approches pour la classification d'images d'animaux :
1. Un CNN entraîné de zéro (from scratch)
2. Un modèle en transfer learning (modèle pré-entraîné)

Dataset : Animals-10 - 28 000 images, 10 classes
Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel

Répartition :
- Entraînement : 20 230 images (72,25%)
- Validation : 3 570 images (12,75%)
- Test : 4 200 images (15%)

Images redimensionnées en 128x128 et normalisées.
Dataset non inclus dans ce dépôt. Disponible sur Kaggle : Animals-10.

## 2. Modèle 1 : CNN from Scratch

Architecture avec PyTorch :
- 4 blocs : Conv2d + BatchNorm + ReLU + MaxPool
  3 -> 32, 32 -> 64, 64 -> 128, 128 -> 128
- Classifieur : Flatten + Dropout (0.3) + Linear 256 + Dropout (0.3) + Linear 10

Paramètres : 2 341 514
Entraînement : Adam, lr = 0,001, CrossEntropyLoss, 12 epochs, batch 64, GPU T4 Colab

Résultats :
- Train : 86%
- Validation : 74,8%
- Test : 73%

Interprétation :
- Très bon sur Butterfly (F1 0,90), Spider (0,81), Chicken (0,78)
- Confusion principale : Cat <-> Dog (108 chats prédits chiens, 75 chiens prédits chats)
- Confusions aussi entre Cow, Sheep, Horse
- Léger surapprentissage : 86% train vs 73% test

## 3. Modèle 2 : Transfer Learning

Modèle de base : ResNet18 pré-entraîné sur ImageNet, dernière couche remplacée par 10 classes.

Résultats : voir notebook pour les courbes et la matrice de confusion.
Le transfer learning permet d'utiliser des features déjà apprises sur ImageNet, ce qui aide surtout quand on a peu de données et peu d'epochs.

## 4. Comparaison

| Modèle | Accuracy Test |
| :--- | :--- |
| CNN from scratch | 73% |
| Transfer Learning | Voir notebook |

## 5. Conclusion

Le CNN from scratch donne déjà un bon résultat (73%) mais il confond les classes qui se ressemblent comme Cat et Dog.
Le transfer learning est une piste d'amélioration car il part de features déjà apprises.

Améliorations possibles :
- Data augmentation (rotation, flip)
- Entraîner plus longtemps
- Images en 224x224
- Fine-tuning complet de ResNet

## 6. Comment reproduire

1. Télécharger Animals-10 sur Kaggle
2. Ouvrir le notebook sur Google Colab
3. Lancer les cellules dans l'ordre

## 7. Vidéo de présentation

Lien : (https://www.loom.com/share/a68d7059988d479aa0b37cb4ac987fe6)
