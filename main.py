import pandas as pd

#dropping "date" column, adding labels for fake and true news and merging data
fake_news = pd.read_csv("./News_dataset/Fake.csv")
true_news = pd.read_csv("./News_dataset/True.csv")

fake_news = fake_news.drop(columns=["date"])
true_news = true_news.drop(columns=["date"])

fake_news["label"] = 0
true_news["label"] = 1

df = pd.concat([fake_news, true_news]).reset_index(drop=True)

