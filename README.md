# Analise de sobrevivência do Titanic com Aprendizado de Máquina

Este projeto realiza uma análise exploratória de dados  e constrói um modelo de Machine Learning para prever a probabilidade de sobrevivência dos passageiros do Titanic com base em características como gênero, idade e classe social.

##  Sobre o Projeto
O objetivo principal é responder: "O que determinou a sobrevivência de um passageiro no desastre do Titanic?". O projeto utiliza o dataset histórico do Kaggle para treinar um modelo de Random Forest e identificar os principais fatores de risco e mortalidade.

##  Tecnologias Utilizadas
* Python 
* Pandas: Manipulação e limpeza de dados.
* Seaborn & Matplotlib: Visualização estatística e gráficos de correlação.
* Scikit-Learn: Algoritmo de Machine Learning (Random Forest)

##  Principais Insights da Análise
* Gênero: Ser do sexo masculino  foi o fator que apresentou a maior correlação negativa com a sobrevivência.
* Classe: A classe social teve impacto direto; passageiros da 3ª classe apresentaram maior taxa de mortalidade.
* Idade: A idade também influenciou, com crianças tendo prioridade em relação aos adultos na maioria dos casos.
* Família: O tamanho da família a bordo influenciou a dinâmica de resgate e acesso aos botes.

## Como Executar o Projeto

1. Certifique-se de ter o arquivo 'train.csv' na mesma pasta do script.
2. Instale as bibliotecas necessárias via terminal:
   pip install pandas seaborn matplotlib scikit-learn

3. Execute o script Python:
   python titanic_script.py

## 🤖 O Modelo de Machine Learning
Foi utilizado o algoritmo Random Forest Classifier devido à sua robustez.
*  O modelo priorizou Gênero e Classe como as variáveis de maior peso para prever o destino dos passageiros.

