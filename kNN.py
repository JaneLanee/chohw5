import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


filename = 'diabetes.csv'

dataframe = pd.read_csv(filename) 
array = dataframe.values
X = array[:, 0:8]
Y = array[:, 8].astype('int') 

#pre modifications
neighbors = list(range(1, 101, 2))
cv_scores = []
kfold = KFold(n_splits=5, random_state=2, shuffle=True)

for k in neighbors:
    model = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(model, X, Y, cv=kfold, scoring='accuracy')
    cv_scores.append(scores.mean())

# pre optimal k
optimal_k = neighbors[np.argmax(cv_scores)]
best_cv_accuracy = np.max(cv_scores)

#  pre Visualization for k
plt.figure(figsize=(10, 9))
plt.plot(neighbors, cv_scores, marker='o', linestyle='-')
plt.scatter(optimal_k, best_cv_accuracy, color='green', s=100, label=f'Optimal k={optimal_k},{best_cv_accuracy:.4f}')
plt.scatter(5,0.722689075630252,color='red',s=100,label=f'5')
plt.title('kNN Classification Accuracy vs. Number of Neighbors (k)')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Mean Cross-Validation Accuracy')
plt.grid(True)
plt.legend()
plt.savefig('prek_tuning_results.png')
plt.close()



cols_to_impute = [1, 2, 3, 4, 5] 

for col in cols_to_impute:
    # Calculate median only from non-zero values
    non_zero_values = X[X[:, col] != 0, col]
    if non_zero_values.size > 0:
        median_val = np.median(non_zero_values)
        # Replace zero values with  median
        X[X[:, col] == 0, col] = median_val

# (Scaling) -

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#  (Find optimal k) --
neighbors = list(range(1, 101, 2))
cv_scores = []
kfold = KFold(n_splits=10, random_state=2, shuffle=True)



for k in neighbors:
    model = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(model, X_scaled, Y, cv=kfold, scoring='accuracy')
    cv_scores.append(scores.mean())

# optimal k
optimal_k = neighbors[np.argmax(cv_scores)]
best_cv_accuracy = np.max(cv_scores)

#  Visualization for k
plt.figure(figsize=(10, 9))
plt.plot(neighbors, cv_scores, marker='o', linestyle='-')
plt.scatter(optimal_k, best_cv_accuracy, color='green', s=100, label=f'Optimal k={optimal_k},{best_cv_accuracy:.4f}')
plt.scatter(5,0.722689075630252,color='red',s=100,label=f'inital cva (before scaling and imputation)')
plt.title('kNN Classification Accuracy vs. Number of Neighbors (k)')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Mean Cross-Validation Accuracy')
plt.grid(True)
plt.legend()
plt.savefig('k_tuning_results.png')
plt.close()


# separate test set (20%)
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled, Y, test_size=0.2, random_state=2, stratify=Y)

# Train the optimal model
final_model = KNeighborsClassifier(n_neighbors=optimal_k)
final_model.fit(X_train, Y_train)
Y_pred = final_model.predict(X_test)

# final test accuracy
final_test_accuracy = final_model.score(X_test, Y_test)

# Generate Confusion Matrix plot
cm = confusion_matrix(Y_test, Y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Diabetes (0)', 'Diabetes (1)'])

fig, ax = plt.subplots(figsize=(8, 8))
disp.plot(cmap=plt.cm.Blues, ax=ax)
plt.title(f'Confusion Matrix for Optimal kNN (k={optimal_k})')
plt.show()

print(f"Initial Baseline Accuracy (k=5, raw data): 0.722689075630252")
print(f"Optimal k Found: {optimal_k}")
print(f"Improved Mean Cross-Validation Accuracy: {best_cv_accuracy:.4f}")
print(f"Final Test Set Accuracy: {final_test_accuracy:.4f}")