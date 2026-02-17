import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


df = pd.read_csv('train.csv')


df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna('S')


features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
X = df[features]
y = df['Survived']


X = pd.get_dummies(X, columns=['Sex', 'Embarked'], drop_first=True)


analise_morte = X.copy()
analise_morte['Survived'] = y


correlacoes = analise_morte.corr()['Survived'].sort_values()
fatores_morte = correlacoes[correlacoes < 0]


plt.figure(figsize=(10, 6))

sns.barplot(x=fatores_morte.values, y=fatores_morte.index, palette='Reds_r')

plt.title('Fatores que MAIS contribuíram para a MORTALIDADE', fontsize=14)
plt.xlabel('Correlação Negativa (Quanto menor o valor, maior o risco de morte)', fontsize=12)
plt.ylabel('Características do Passageiro', fontsize=12)
plt.axvline(0, color='black', lw=1) 
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
modelo = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
modelo.fit(X_train, y_train)


exemplo_risco = pd.DataFrame({
    'Pclass': [3], 'Age': [30], 'SibSp': [0], 'Parch': [0], 'Fare': [8.0],
    'Sex_male': [1], 'Embarked_Q': [0], 'Embarked_S': [1]
})

prob_vida = modelo.predict_proba(exemplo_risco)[0][1]
print(f"\n--- ANÁLISE DE RISCO ---")
print(f"Chance de Sobrevivência: {prob_vida:.2%}")
print(f"Chance de Mortalidade: {1 - prob_vida:.2%}")