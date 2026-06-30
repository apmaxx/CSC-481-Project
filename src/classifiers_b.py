# Classifiers: ANN, Naive Bayes, and SVM
# Written by: Amir Pettigrew

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
#ANN

X = np.array(X)   
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

ann = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)

ann.fit(X_train, y_train)
y_pred_ann = ann.predict(X_test)

print("ANN Accuracy:", accuracy_score(y_test, y_pred_ann))
print("ANN Precision:", precision_score(y_test, y_pred_ann, average='macro'))
print("ANN Recall:", recall_score(y_test, y_pred_ann, average='macro'))
print("ANN Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ann))


#Naive Bayes

from sklearn.naive_bayes import GaussianNB

nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print("Precision:", precision_score(y_test, y_pred_nb, average='macro'))
print("Recall:", recall_score(y_test, y_pred_nb, average='macro'))
print("Confusion Matrix: ", confusion_matrix(y_test, y_pred_nb))




#SVM
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

breast_cancer = load_breast_cancer()
X = breast_cancer.data
y = breast_cancer.target

#Training(90%)  Testing(10%)
#Training = 569 * 90% = 512
#Testing = 569 * 10% = 57

x_training, x_testing, y_training, y_testing = train_test_split(
    X, y, test_size=0.10)

svm_check = svm.SVC(kernel = 'rbf')
svm_check.fit(x_training, y_training)

prediction = svm_check.predict(x_testing)

accuracy = accuracy_score(y_testing, prediction)
precision = precision_score(y_testing, prediction)
recall_rate = recall_score(y_testing, prediction)

print("Accuracy = ", accuracy)
print("Precision = ", precision)
print("Recall Rate = ", recall_rate)