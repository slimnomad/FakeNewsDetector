import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    #lowercase
    text = text.lower()

    #remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    #remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]

    #put back into one string
    return " ".join(words)

#dropping "date" column, adding labels for fake and true news and merging data
fake_news = pd.read_csv("./News_dataset/Fake.csv")
true_news = pd.read_csv("./News_dataset/True.csv")

fake_news = fake_news.drop(columns=["date"])
true_news = true_news.drop(columns=["date"])

fake_news["label"] = 0
true_news["label"] = 1

df = pd.concat([fake_news, true_news]).reset_index(drop=True)

df["clean_text"] = df["text"].apply(clean_text)

print(df.head())

# title                                               text subject  label                                         clean_text
# 0   Donald Trump Sends Out Embarrassing New Year’...  Donald Trump just couldn t wish all Americans ...    News      0  donald trump wish americans happy new year lea...
# 1   Drunk Bragging Trump Staffer Started Russian ...  House Intelligence Committee Chairman Devin Nu...    News      0  house intelligence committee chairman devin nu...
# 2   Sheriff David Clarke Becomes An Internet Joke...  On Friday, it was revealed that former Milwauk...    News      0  friday revealed former milwaukee sheriff david...
# 3   Trump Is So Obsessed He Even Has Obama’s Name...  On Christmas day, Donald Trump announced that ...    News      0  christmas day donald trump announced would bac...
# 4   Pope Francis Just Called Out Donald Trump Dur...  Pope Francis used his annual Christmas Day mes...    News      0  pope francis used annual christmas day message...

#train test split
X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#tf-idf converting text into vectors
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

#training
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

#evaluating
pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
