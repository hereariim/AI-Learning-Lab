# AI Learning Lab — Deep Learning et vision par ordinateur

**Cours et travaux pratiques — Master 2**  
Herearii Metuarea

## Accéder au cours

➡️ **[Ouvrir le site interactif AI Learning Lab](https://hereariim.github.io/AI-Learning-Lab/)**

➡️ **[Ouvrir le dashboard enseignant — CNN, U-Net et YOLO](https://hereariim.github.io/AI-Learning-Lab/dashboard.html)**

Le site constitue le support principal du cours. Il rassemble les explications, les animations Manim, les laboratoires interactifs et les liens vers les travaux pratiques.

## Objectifs pédagogiques

- Comprendre le principe de l’apprentissage supervisé et de l’optimisation des poids.
- Comprendre l’extraction de caractéristiques dans les images.
- Distinguer apprentissage, validation et test ; analyser la généralisation.
- Régler les hyperparamètres et identifier le sous-apprentissage et le sur-apprentissage.
- Comprendre les architectures CNN, U-Net, YOLO et Vision Transformer.
- Expérimenter le transfer learning et la data augmentation.
- Interpréter les fonctions de coût et les métriques de performance.

## Programme

| Partie | Contenu |
| --- | --- |
| 1 | Apprentissage supervisé : régression linéaire, filtres, poids et prédiction |
| 2 | Conception d’un modèle : apprentissage par batches, epochs, validation, hyperparamètres et test |
| 3 | Architectures convolutives : convolution, encodeur, classificateur, CNN et U-Net |
| 4 | Amélioration de l’apprentissage : transfer learning et data augmentation |
| 5 | Comparaison CNN / Transformer et introduction à la détection YOLO |

## Travaux pratiques

- [Teachable Machine](https://teachablemachine.withgoogle.com/) : première expérience de classification.
- [Dataset Teachable Machine](https://drive.google.com/drive/folders/1pLU6m-4T3JIteHS2Hq6wYQMYbpq1UyAM?usp=sharing) : Cat and dog dataset
- [Notebook Google Colab — Classification d’images](https://colab.research.google.com/github/hereariim/AI-Learning-Lab/blob/main/classification.ipynb) : entraînement d’un CNN, réglage des hyperparamètres et comparaison des stratégies d’apprentissage.
- Travail en équipes : transfer learning seul, data augmentation seule, puis combinaison des deux techniques avec réglage des hyperparamètres.
- Comparaison finale : CNN et Vision Transformer sur un protocole commun.

Pour les TP, utilisez Google Colab et activez un GPU si disponible (Exécution → Modifier le type d’exécution). Aucun clonage du dépôt n’est nécessaire pour suivre le cours.

## Consignes expérimentales

Conservez les mêmes partitions de données pour comparer les méthodes. Utilisez la validation pour choisir les hyperparamètres et réservez le test à l’évaluation finale. Justifiez vos conclusions à partir des courbes de loss, des métriques et, lorsque pertinent, du temps de calcul et de la mémoire.

Les laboratoires et certaines performances du site sont des illustrations pédagogiques : la minimisation exacte par batch est une simplification, et les scores simulés ne constituent pas des résultats expérimentaux.

## Ressources du dépôt

- `index.html` : support interactif.
- `animations.py` : animations Manim.
- `classification.ipynb` : notebook des TP.

**Commencer le cours : https://hereariim.github.io/AI-Learning-Lab/**


## Dashboard enseignant — sessions live

[Ouvrir le dashboard](https://hereariim.github.io/AI-Learning-Lab/dashboard.html)

Configuration initiale (enseignant) :
1. Créer un projet dans https://console.firebase.google.com/ et enregistrer une application Web.
2. Activer Cloud Firestore et publier les règles du fichier [firestore.rules](firestore.rules).
3. Dans Authentication, activer Email/Password et Anonymous. Créer un utilisateur enseignant dans la console (ne pas partager son mot de passe).
4. Ajouter hereariim.github.io aux domaines autorisés si nécessaire.
5. Ouvrir le dashboard, renseigner project ID, Web API key et les identifiants enseignant, puis créer un code de session aléatoire.
6. Communiquer aux groupes uniquement project ID, Web API key et code de session. Les étudiants utilisent un pseudonyme et lancent leur notebook.

Les scores sont déclarés par les notebooks, non certifiés par un serveur d'évaluation. Ne pas utiliser pour une notation sécurisée. Les courbes sont mises à jour à chaque epoch. Le TP détection COCO128 ne dispose pas de test indépendant : seuls les scores de démonstration sont transmis. Les notebooks fonctionnent aussi sans session live. Ne pas publier de données nominatives.
