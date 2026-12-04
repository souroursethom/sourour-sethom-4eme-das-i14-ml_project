# Pipeline ML - Churn (Atelier 2 : Modularisation du code)

## Structure
- src/preprocessing/ : load, clean, outliers, encode, split, scale, prepare_data
- src/model.py : train, evaluate, save, load, predict
- model_pipeline.py : point d'accès unique aux fonctions
- main.py : exécution en ligne de commande

## Utilisation
    source venv/bin/activate
    python3 main.py --prepare
    python3 main.py --train
    python3 main.py --evaluate
    python3 main.py --predict
test hh
## Résultat 
Random Forest (100 arbres) : accuracy 0.8645 sur le jeu de test.
