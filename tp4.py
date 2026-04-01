from sklearn.datasets import load_digits
from sklearn.ensemble import BaggingClassifier
import numpy as np
from sklearn import tree
from sklearn.model_selection import train_test_split 

digitsData = load_digits()  # jeu de données digits
X = digitsData['data']  # les données d'apprentissage
y = digitsData['target']  # les étiquettes de classe
print(X.dtype, X.shape)
print(y.dtype, y.shape)

clf = tree.DecisionTreeClassifier()
clf.fit(X, y)
accuracy = clf.score(X, y)
print(accuracy)

#----1--Découper la base de données en un jeu d’apprentissage et un jeu de test
X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.90)
clf = tree.DecisionTreeClassifier()
#Apprentissage et Evaluation :
clf.fit(X_train, y_train)
Z = clf.predict(X_test)
accuracy = clf.score(X_test,y_test)
print(accuracy)
"""

#----2--Construire la variance de la valeur accuracy sur 100 tirages pour la séparation apprentissage/test
N = 100
accuracies = []
for i in range(N):
 X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.05)
 clf = tree.DecisionTreeClassifier()
#Apprentissage et Evaluation
 clf.fit(X_train, y_train)
 Z = clf.predict(X_test)
 accuracies.append(clf.score(X_test,y_test))
 print(accuracies[i])  
print("moyenne:", np.mean(accuracies), "ecart-type:", np.std(accuracies)) 
#----3--Construisons maintenant un classifieur bagging sur nos données
lf=BaggingClassifier(tree.DecisionTreeClassifier(), max_samples=0.5 , max_features=0.5,n_estimators=200)
#Apprentissage et Evaluation 
lf.fit(X_train, y_train)
Z = lf.predict(X_test)
accuracy = lf.score(X_test,y_test)
print(accuracy) 

#----4--Calculer la variance de la valeur accuracy sur 100 tirages pour la séparation apprentissage/test. 
N = 100
accuracies = []
for i in range(N):
 X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.05)
 lf=BaggingClassifier(tree.DecisionTreeClassifier(), max_samples=0.5 , max_features=0.5,n_estimators=200)
#Apprentissage et Evaluation
 lf.fit(X_train, y_train)
 Z = lf.predict(X_test)
 accuracies.append(lf.score(X_test,y_test))
 print(accuracies[i])
print("moyenne:", np.mean(accuracies), "ecart-type:", np.std(accuracies))   
#----5--Construire le graphique accuracy vs n_estimators. 
N = 30
accuracy = []
for i in range(N):
 X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.5)
 clf = BaggingClassifier(tree.DecisionTreeClassifier(),
max_samples=0.5, max_features=0.5, n_estimators=(i+1)*10)
 clf.fit(X_train, y_train)
 Z = clf.predict(X_test)
 accuracy.append(clf.score(X_test,y_test))
import matplotlib.pyplot as plt
plt.plot([10*(i+1) for i in range(N)], accuracy)
plt.show()
#----6--Faites varier les paramètres max_samples et max_features. 
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.5)
from sklearn.model_selection import GridSearchCV 
pgrid = {"max_samples": [0.2, 0.4, 0.6, 0.8], "max_features": [0.2, 0.4, 0.6, 0.8]}
grid_search = GridSearchCV(BaggingClassifier(tree.DecisionTreeClassifier()),
param_grid=pgrid, cv=5)
grid_search.fit(X_train, y_train)
print("Meilleur score : " +str(grid_search.best_estimator_.score(X_test, y_test)))#0.9454949944382648
print("max_samples: " + str(grid_search.best_estimator_.max_samples))#0.8
print("max_features: " + str(grid_search.best_estimator_.max_features)) #0.6

#---- FORET ALEATOIRE
from sklearn.ensemble import RandomForestClassifier
#--1--Refaire la classification sur la base Digits en utilisant un classifieur RandomForestClassifier. Séparer les données en gardant 10% pour l’apprentissage et 90% pour le test.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.90)
#apprentissage et évaluation
clf=RandomForestClassifier(n_estimators=200)
clf.fit(X_train, y_train) 
y_pred = clf.predict(X_test)
accuracy = clf.score(X_test,y_test)
print(accuracy) 
#Comment la valeur de la variable accuracy se compare avec le cas bagging qui utilise le même nombre d’arbres
lf = tree.DecisionTreeClassifier()
clf.fit(X_train, y_train)
Z = clf.predict(X_test)
print("Arbre de décision : " + str(clf.score(X_test,y_test)))
clf = BaggingClassifier(tree.DecisionTreeClassifier(),
max_samples=0.5, max_features=0.5, n_estimators=200)
clf.fit(X_train, y_train)
Z = clf.predict(X_test)
print("Bagging (200 arbres) : " +str(clf.score(X_test,y_test)))
clf = RandomForestClassifier(n_estimators=200)
clf.fit(X_train, y_train)
Z = clf.predict(X_test)
print("Forêt aléatoire (200 arbres) : " +str(clf.score(X_test,y_test))) 
#Construire la variance de la valeur accuracy sur 100 tirages pour la séparation apprentissage/test
N = 100
accuracies = []
for i in range(N):
 X_train, X_test, y_train, y_test = train_test_split(X, y,      test_size=0.90)
 clf = RandomForestClassifier(n_estimators=200)
 clf.fit(X_train, y_train)
 Z = clf.predict(X_test)
 accuracies.append(clf.score(X_test,y_test))
 print(accuracies[i])
print("moyenne:", np.mean(accuracies), "ecart-type:", np.std(accuracies))
#Que conclure en comparant avec la section précédente ?
#La forêt aléatoire a une meilleure performance que le bagging, avec une moyenne d'accuracy plus élevée et un écart-type plus faible, ce qui indique une meilleure stabilité du modèle.


#Construire le graphique accuracy vs n_estimators.
import matplotlib.pyplot as plt
n_estimators_range = range(10, 301, 10)

for n_estimators in n_estimators_range:
    # Create Random Forest classifier
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_samples=0.5,      # Using similar parameters as Bagging for comparison
        max_features=0.5,
        random_state=42        # For reproducibility
    )
    
    # Train and evaluate
    rf.fit(X_train, y_train)
    accuracy = rf.score(X_test, y_test)
    accuracies.append(accuracy)
    
    print(f"n_estimators = {n_estimators}, Accuracy = {accuracy:.4f}")

# Create the plot
plt.figure(figsize=(10, 6))
plt.plot(n_estimators_range, accuracies)
plt.xlabel('Number of Estimators (n_estimators)', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Random Forest: Accuracy vs Number of Estimators\n(Digits Dataset)', fontsize=14)
plt.grid(True, alpha=0.3)
plt.ylim([min(accuracies)-0.01, max(accuracies)+0.01])
plt.show()
"""


#----Boosting

from sklearn.ensemble import AdaBoostClassifier
digitsData = load_digits()  # jeu de données digits
X = digitsData['data']  # les données d'apprentissage
y = digitsData['target']
X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.90)
# AdaBoost basé sur 200 arbres de décision de profondeur 5 et un taux d’apprentissage de 2      

clf =AdaBoostClassifier(base_estimator=tree.DecisionTreeClassifier(max_depth=5), n_estimators=200, learning_rate=2)
clf.fit(X_train, y_train)
accuracy = clf.score(X_test, y_test)
print(accuracy)
