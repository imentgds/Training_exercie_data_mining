import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score #works
digits= load_digits()
X = digits.data # Features
Y = digits.target # Labels
np.shape(X) # (1797, 64)
# Afficher une image
"""donnee=X[5,:]
image=np.reshape(donnee,(8,8))
plt.imshow(image)
plt.show()"""
#contenu de x et y
print("Shape of X:", X.shape) # (1797, 64)
print("Shape of y:", Y.shape) # (1797,)
print("Unique labels in y:", np.unique(Y)) # [0 1 2 3 4 5 6 7 8 9]
# Standardiser les données
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
#affichage de x_scaled
print("Shape of X_scaled:", X_scaled.shape) # (1797, 64)
# Appliquer PCA pour réduire à 2 dimensions
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
np.shape(X_pca) # (1797, 2)
# Visualiser les données projetées
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=Y, palette='tab10', alpha=0.7)
plt.xlabel('Composante Principale 1')
plt.ylabel('Composante Principale 2')
plt.title('Projection des données avec ACP')
plt.legend(title='Chiffre')
#plt.show() 
#Variance expliquée par chaque composante
explained_variance = pca.explained_variance_ratio_
print(f'Variance expliquée par CP1: {explained_variance[0]:.2f}')
print(f'Variance expliquée par CP2: {explained_variance[1]:.2f}')

pca_full = PCA(n_components=0.95)  # Garder 95% de la variance
X_pca_full = pca_full.fit_transform(X_scaled)
n_components_needed = pca_full.n_components_
print(f'Nombre de composantes nécessaires pour 95% de la variance: {n_components_needed}')
pca2 = PCA(n_components=40)
X_pca2   = pca2.fit_transform(X_scaled)
np.shape(X_pca2)
#7. Test de classification avec KNN avant et après ACP
#Pour prédire la classe d’un nouvel échantillon, KNN cherche les K voisins les plus proches dans l’espace des features.
# La classe majoritaire parmi ces voisins est attribuée au nouvel échantillon
X_train, X_test, y_train, y_test = train_test_split(X_scaled, Y, test_size=0.2, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
accuracy_original = accuracy_score(y_test, y_pred)
print(f'Précision du modèle sans ACP: {accuracy_original:.2f}')


#Avec ACP réduite
X_train_pca, X_test_pca, _, _ = train_test_split(X_pca2, Y, test_size=0.2, random_state=42)
knn.fit(X_train_pca, y_train)
y_pred_pca = knn.predict(X_test_pca)
accuracy_pca = accuracy_score(y_test, y_pred_pca)
print(f'Précision du modèle après ACP: {accuracy_pca:.2f}')

#la précision est-elle affectée ? Pourquoi ?
# La précision peut être affectée après l'ACP car la réduction de dimension peut entraîner une perte d'information.
# Cependant, si les composantes principales sélectionnées capturent la majorité de la variance, la précision peut rester relativement élevée. 
# Dans ce cas, la précision après l'ACP est légèrement inférieure à celle sans ACP, ce qui suggère que les 40 composantes principales retenues ont capturé une grande partie de l'information pertinente pour la classification, mais pas toute.  
#conclusion :
# L'ACP est une technique puissante pour réduire la dimensionnalité des données tout en préservant autant que possible la variance. Cependant, il est important de choisir le nombre de composantes principales avec soin, car une réduction excessive peut entraîner une perte d'information importante et affecter les performances du modèle de classification.        