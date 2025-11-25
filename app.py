import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

data = datasets.load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

linear_model = SVC(kernel='linear', C=1)
linear_model.fit(X_train, y_train)
y_pred_linear = linear_model.predict(X_test)
acc_linear = accuracy_score(y_test, y_pred_linear)

rbf_model = SVC(kernel='rbf', C=1, gamma='scale')
rbf_model.fit(X_train, y_train)
y_pred_rbf = rbf_model.predict(X_test)
acc_rbf = accuracy_score(y_test, y_pred_rbf)

cv_scores = cross_val_score(rbf_model, X, y, cv=5)

print("Linear Accuracy:", acc_linear)
print("RBF Accuracy:", acc_rbf)
print("Confusion Matrix:", confusion_matrix(y_test, y_pred_rbf))
print("CV Scores:", cv_scores)
print("Mean CV:", cv_scores.mean())
