# Detecção de Fraude em Transações de Cartão de Crédito

## O Problema

Este projeto treina modelos de machine learning para detectar fraude em transações reais de
cartão de crédito. O principal desafio é o desbalanceamento extremo das classes: apenas
0,17% das transações da base são fraudulentas. Isso significa que um modelo que simplesmente
responde "não é fraude" para tudo acerta cerca de 99,8% das vezes — e, ainda assim, não serve
para nada na prática.

Por esse motivo, a acurácia não é uma métrica confiável aqui. A avaliação do projeto foca em
recall, precisão e F1-score da classe fraude: o recall mede quantas fraudes reais o
modelo conseguiu encontrar; a precisão mede quantas das transações marcadas como fraude eram
realmente fraude; e o F1 equilibra as duas.

## Preparação dos Dados

- As variáveis V1 a V28 já chegam transformadas por PCA (proteção de privacidade dos dados
  originais).
- Foi aplicado log sobre a variável Amount (valor da transação), reduzindo sua assimetria.
- Os dados foram padronizados com StandardScaler.
- A separação treino/teste (70/30) usou stratify para manter a mesma proporção de fraude em
  ambos os conjuntos.

## Comparação entre Modelos

Foram treinados e comparados três modelos:

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1 (Fraude) |
|---|---|---|---|
| Regressão Logística (baseline) | ~0,61 | ~0,86 | ~0,72 |
| Random Forest (class_weight='balanced') | ~0,76 | ~0,95 | ~0,84 |
| XGBoost (scale_pos_weight) | ~0,78 | ~0,85 | ~0,81 |

(valores exatos no notebook, calculados a partir do conjunto de teste)

O Random Forest com peso balanceado apresentou o melhor equilíbrio entre recall e precisão nessa
primeira comparação.

## Ajuste do Limiar de Decisão

Foi montado um Pipeline (padronização + modelo) e feita uma busca de hiperparâmetros com
GridSearchCV, otimizando pelo recall — já que, neste problema, deixar uma fraude passar
tende a custar mais caro do que investigar uma transação legítima sinalizada por engano.

Em seguida, o limiar de decisão padrão (0,5) foi comparado com um limiar mais baixo (0,3): reduzir
o limiar aumenta o recall (mais fraudes capturadas), mas reduz a precisão (mais falsos positivos).
A escolha final do limiar depende do custo de negócio de cada tipo de erro.

## O que o SHAP Mostrou

O SHAP foi usado para explicar as decisões do modelo, mostrando:
- A importância global das variáveis (quais componentes PCA mais pesam nas previsões em geral).
- O impacto individual de cada variável em uma transação específica classificada como fraude,
  permitindo entender por que o modelo tomou aquela decisão.

## O que Mudei em Relação ao que a Expert Fez

- Testei os três algoritmos (Regressão Logística, Random Forest e XGBoost) lado a lado, com
  métricas focadas na classe de fraude.
- Ajustei o limiar de decisão de 0,5 para 0,3 e comparei o impacto no recall e na precisão.
- Usei GridSearchCV otimizado por recall para buscar os melhores hiperparâmetros do XGBoost.

## Como Rodar

1. Abra o notebook Deteccao_Anomalias_Transacoes.ipynb no Google Colab.
2. Execute as células em ordem — o dataset é carregado diretamente do link público, sem
   necessidade de download manual.

## Resultado Esperado

Um projeto completo de detecção de fraude com dados reais, do tratamento à explicação do modelo,
evidenciando a escolha da métrica certa para um problema desbalanceado e a justificativa de cada
decisão tomada.
