import pandas as pd # type: ignore
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # pyright: ignore[reportMissingModuleSource]
df = pd.read_csv('../data/train.csv')
df.head()
df.info()
df.isnull().sum()
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop(columns=['Cabin'], inplace=True)
df.drop_duplicates(inplace=True)
sns.boxplot(x=df['Fare'])
plt.show()
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = df['FamilySize'].apply(lambda x: 1 if x == 1 else 0)
df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
def age_group(age):
    if age < 13:
        return "Child"
    elif age < 20:
        return "Teen"
    else:
        return "Senior"
df['AgeGroup'] = df['Age'].apply(age_group)
df['FarePerPerson'] = df['Fare'] / df['FamilySize']
df = pd.get_dummies(df, columns=['Sex', 'Embarked', 'Title'], drop_first=True)
df['Fare'] = np.log1p(df['Fare'])
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True)
plt.show()
from sklearn.ensemble import RandomForestClassifier # type: ignore
x = df.drop(columns=['Survived', 'Name', 'Ticket','passengerId'])
y = df['Survived']
model = RandomForestClassifier()
model.fit(x, y)
importances = pd.Series(model.feature_importances_, index=x.columns)
importances.sort_values(ascending=False)
df.to_csv("../data/train_cleaned.csv", index=False)

            