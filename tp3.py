from sklearn import tree
from sklearn.datasets import load_iris 
from scipy import stats
from sklearn.model_selection import train_test_split 
import numpy as np
from sklearn.model_selection import GridSearchCV    
from sklearn.datasets import load_diabetes 
import matplotlib.pyplot as plt

"""
# importer les bons modules et construire l’objet arbre
clf = tree.DecisionTreeClassifier() 
X = [[0, 0], [1, 1]]
y = [0, 1] 
#L’arbre se construit comme d’habitude à l’aide de la méthode .fit(X, y) : 
clf = clf.fit(X, y) 
#La prédiction sur de nouveaux échantillons se fait de façon habituelle avec .predict(X) : 
clf.predict([[2., 2.]]) 
clf.predict_proba([[2., 2.]]) 
"""
#Chargement de données en mémoire

iris = load_iris()
X = iris['data']
y = iris['target']

#Calculer les statistiques (moyenne et écart-type) 
print("Ecart-type de chaque variable : ", X.std(axis=0))    
# des quatre variables explicatives : longueur de sépale, largueur de sépale, longueur de pétale et largeur de pétale. (scipy.stats.describe)
stats.describe(X)   
print("Ecart-type de chaque variable : ", (stats.describe(X).variance)**0.5)
print("Moyenne de chaque variable : ", stats.describe(X).mean)
#nombre d exemples de chaque classe ? (bincount) 
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=0) 
print("Nombre d'exemples de chaque classe dans le jeu d'entraînement : ", np.bincount(y_train))

clf = tree.DecisionTreeClassifier()
clf.fit(X_train, y_train) 
#visualiser l’arbre
tree.plot_tree(clf,filled=True )
# On exporte le graphe dans le fichier iris.dot
with open("iris.dot", 'w') as f:
 f = tree.export_graphviz(clf, out_file=f, filled=True) 
clf.predict(X_test) 
clf.score(X_test, y_test) 
#Changez les valeurs de parametres max_depth et min_samples_leaf. 
clf = tree.DecisionTreeClassifier(max_depth=2, min_samples_leaf=5)
clf.fit(X_train, y_train)
tree.plot_tree(clf,filled=True )
with open("iris2.dot", 'w') as f:
 f = tree.export_graphviz(clf, out_file=f, filled=True)
clf.predict(X_test) 
clf.score(X_test, y_test)   

#refaites une division apprentissage/test avec 5% des données en apprentissage et 95% test.Calculez le taux d’éléments mal classifiés sur l’ensemble de test
X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y, train_size=0.05, random_state=0)
clf.fit(X_train2, y_train2)
y_pred = clf.predict(X_test2)
misclassified = np.sum(y_pred != y_test2)
print(f'Nombre d\'éléments mal classifiés : {misclassified}')
total_test_samples = len(y_test2)
print(f'Nombre total d\'échantillons dans le jeu de test : {total_test_samples}')
misclassification_rate = misclassified / total_test_samples     
print(f'Taux d\'éléments mal classifiés : {misclassification_rate:.2f}')

#chercher de bonnes valeurs pour les paramètres on peut utiliser la validation croisée
from sklearn import model_selection
X_train, X_test, y_train, y_test = model_selection.train_test_split(iris.data, iris.target,
 test_size=0.30, random_state=0)
from sklearn.model_selection import GridSearchCV
pgrid = {"max_depth": [1, 2, 3, 4, 5, 6, 7],
 "min_samples_split": [2, 3, 5, 10, 15, 20]}
grid_search = GridSearchCV(tree.DecisionTreeClassifier(), param_grid=pgrid, cv=10)#cv=10 : validation croisée à 10 plis
grid_search.fit(X_train, y_train)
grid_search.best_estimator_.score(X_test, y_test) 
#afficher les meilleurs paramètres
print("Meilleurs paramètres trouvés : ", grid_search.best_params_)

# Paramètres
n_classes = 3
plot_colors = "bry" # blue-red-yellow
plot_step = 0.02
# Choisir les attributs longueur et largeur des pétales
pair = [2, 3]
# On ne garde seulement les deux attributs
X = iris.data[:, pair]
y = iris.target
# Apprentissage de l'arbre
clf = tree.DecisionTreeClassifier().fit(X, y)
# Affichage de la surface de décision
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, plot_step), np.arange(y_min, y_max,
plot_step)) 

Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)
cs = plt.contourf(xx, yy, Z, cmap=plt.cm.Paired)
plt.xlabel(iris.feature_names[pair[0]])
plt.ylabel(iris.feature_names[pair[1]])
plt.axis("tight")
# Affichage des points d'apprentissage
for i, color in zip(range(n_classes), plot_colors):
 idx = np.where(y == i)
 plt.scatter(X[idx, 0], X[idx, 1], c=color, label=iris.target_names[i], cmap=plt.cm.Paired)
plt.axis("tight")
plt.suptitle("Decision surface of a decision tree using paired features")
plt.legend()
plt.show() 
#Refaire l’affichage pour les autres paires d’attributs.

pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]    
for pair in pairs:
    X = iris.data[:, pair]
    y = iris.target
    clf = tree.DecisionTreeClassifier().fit(X, y)
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, plot_step), np.arange(y_min, y_max, plot_step))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    cs = plt.contourf(xx, yy, Z, cmap=plt.cm.Paired)
    plt.xlabel(iris.feature_names[pair[0]])
    plt.ylabel(iris.feature_names[pair[1]])
    plt.axis("tight")
    for i, color in zip(range(n_classes), plot_colors):
        idx = np.where(y == i)
        plt.scatter(X[idx, 0], X[idx, 1], c=color, label=iris.target_names[i], cmap=plt.cm.Paired)
    plt.axis("tight")
    plt.suptitle(f"Decision surface of a decision tree using features {pair[0]} and {pair[1]}")
    plt.legend()
    plt.show()
    
#Chargez et renvoyez l'ensemble de données sur le diabète par : 

diabetes = load_diabetes()
print(diabetes)
