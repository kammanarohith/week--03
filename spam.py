import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
df=pd.read_csv("phishing_email.csv")
print(df)
X=df["text_combined"]
y=df["label"]
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.2)
tfidf=TfidfVectorizer(stop_words="english")
X_train=tfidf.fit_transform(X_train)
X_test=tfidf.transform(X_test)
model=LinearSVC(random_state=42)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
score=accuracy_score(y_test,predictions)
print(score)
print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report")
print(classification_report(y_test, predictions))
print(df["label"].value_counts())