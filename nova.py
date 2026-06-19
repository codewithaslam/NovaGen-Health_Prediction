import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, recall_score,confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier, VotingClassifier
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("novagen_dataset.csv")

X = df.drop('Target',axis=1)
y = df['Target']

X_train , X_test , y_train , y_test = train_test_split(
    X,y,test_size=0.1,random_state=42,stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr = LogisticRegression(
    penalty="l2",
    solver="liblinear",
    max_iter=1000
)
lr.fit(X_train_scaled,y_train)

knn = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean"
)
knn.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
rf.fit(X_train, y_train)

gb = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
gb.fit(X_train, y_train)

voting_clf = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(max_iter=1000, solver="liblinear")),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
    ],
    voting="soft"
)
voting_clf.fit(X_train_scaled, y_train)

models = {'Logistic Regression':lr,'KNN':knn,'RandomForest':rf,'Gradient Boosting':gb,'Voting Classification':voting_clf}

best_acc = 0
best_model = None
for name,model in models.items():
    if name in ["Logistic Regression", "KNN", "Voting Classification"]:
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    if acc > best_acc:
        best_acc = acc
        best_model = name
        
    print(f"\nModel: {name}")
    print(f"Accuracy: {acc}")
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
print(f"\nBest Model: {best_model}")
    

if best_model in ["Logistic Regression", "KNN", "Voting Classification"]:
    y_pred = models[best_model].predict(X_test_scaled)
else:
    y_pred = models[best_model].predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print(classification_report(y_test, y_pred))



result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

result["Actual"] = result["Actual"].map({
    0: "Healthy",
    1: "Unhealthy"
})

result["Predicted"] = result["Predicted"].map({
    0: "Healthy",
    1: "Unhealthy"
})

print(result.head(10))