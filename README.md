# Avaliador de Métricas Estatísticas com Aceleração por GPU

Este projeto demonstra o processo completo de treinamento e avaliação de um modelo de Machine Learning para classificação binária. Ele utiliza o dataset de Câncer de Mama (Breast Cancer) do scikit-learn, treina um modelo equivalente a uma Regressão Logística usando TensorFlow/Keras e avalia sua performance com métricas estatísticas detalhadas.

Uma característica chave é a sua capacidade de utilizar uma GPU NVIDIA (com CUDA instalado) para acelerar o treinamento, tornando o processo mais eficiente.

## Funcionalidades

- **Aceleração por GPU:** Detecta e utiliza automaticamente uma GPU disponível para treinar o modelo, acelerando o processo.
- **Modelo TensorFlow/Keras:** Implementa um modelo de classificação simples, funcionalmente equivalente a uma Regressão Logística.
- **Avaliação Completa:** Calcula e exibe as principais métricas de classificação: Acurácia, Precisão, Recall e F1-Score.
- **Visualização Clara:** Gera uma Matriz de Confusão visualmente informativa com `matplotlib` para analisar o desempenho do modelo.
- **Código Modular:** O projeto é organizado em módulos para dados, modelo e execução, seguindo boas práticas de engenharia de software.
- **Logging Colorido:** Utiliza logs coloridos para facilitar a depuração e o acompanhamento do processo.

## Estrutura do Projeto

```
.
├── main.py                 # Ponto de entrada: orquestra o treinamento e a visualização
├── src
│   └── model.py            # Define a classe do modelo, treinamento e avaliação
└── utils
    ├── data.py             # Define a classe para carregamento e pré-processamento dos dados
    └── imports.py          # Centraliza todas as importações e configuração do logger
```

## Como Funciona

O fluxo de execução do projeto segue os seguintes passos:

1.  **Preparação dos Dados (`utils/data.py`):** A classe `Data` carrega o dataset, separa-o em conjuntos de treino e teste, e aplica a normalização (`StandardScaler`) para que as features tenham média 0 e desvio padrão 1.
2.  **Construção do Modelo (`src/model.py`):** A classe `Model` primeiro verifica a disponibilidade de uma GPU. Em seguida, constrói um modelo sequencial do Keras com uma única camada Densa e ativação `sigmoid`, que é a arquitetura de uma Regressão Logística.
3.  **Treinamento (`src/model.py`):** O método `model.train()` chama a função `fit()` do Keras, que executa o treinamento nos dados preparados. Se uma GPU foi detectada, este processo é executado nela.
4.  **Avaliação (`src/model.py`):** Após o treinamento, o método `_evaluate()` usa o modelo para fazer previsões no conjunto de teste. Ele calcula a Acurácia, Precisão, Recall, F1-Score e a Matriz de Confusão.
5.  **Execução e Visualização (`main.py`):** O script principal instancia o modelo, inicia o treinamento e, ao final, chama a função `plot_matrix` para exibir a Matriz de Confusão, facilitando a interpretação dos resultados.

## Requisitos

Para executar este projeto, você precisará das seguintes bibliotecas:

- `tensorflow`
- `scikit-learn`
- `matplotlib`
- `numpy`
- `colorlog`

## Instalação

1.  Clone o repositório:
    ```bash
    git clone https://github.com/marcovins/statistical-metrics-evaluator.git
    cd statistical-metrics-evaluator
    ```

2.  (Recomendado) Crie e ative um ambiente virtual:
    ```bash
    python -m venv venv
    source venv/bin/activate  # No Windows: venv\Scripts\activate
    ```

3.  Instale as dependências. Você pode criar um arquivo `requirements.txt` com o conteúdo abaixo:

    ```txt
    tensorflow
    scikit-learn
    matplotlib
    numpy
    colorlog
    ```

    E então instalar todas de uma vez com:
    ```bash
    pip install -r requirements.txt
    ```

## Como Usar

Para treinar o modelo e visualizar os resultados, basta executar o script principal a partir da raiz do projeto:

```bash
python main.py
```

## Exemplo de Saída

Ao executar o script, você verá logs no terminal indicando cada passo do processo:

```
[2023-10-27 10:30:00] INFO: Loading breast cancer dataset. (data.py:15)
[2023-10-27 10:30:00] INFO: Data split into training and testing sets... (data.py:23)
[2023-10-27 10:30:00] INFO: Normalizing data with StandardScaler. (data.py:27)
[2023-10-27 10:30:00] INFO: GPU(s) available: 1. Using GPU for training. (model.py:18)
[2023-10-27 10:30:00] INFO: TensorFlow model built successfully. (model.py:35)
Epoch 1/100
...
Epoch 100/100
[2023-10-27 10:30:05] INFO: Model trained successfully. (model.py:47)
[2023-10-27 10:30:05] INFO: Accuracy: 0.9737 (model.py:58)
[2023-10-27 10:30:05] INFO: Precision: 0.9722 (model.py:59)
[2023-10-27 10:30:05] INFO: Recall: 0.9859 (model.py:60)
[2023-10-27 10:30:05] INFO: F1 Score: 0.9790 (model.py:61)
[2023-10-27 10:30:05] INFO: Confusion Matrix:
[[40  3]
 [ 1 70]] (model.py:62)
[2023-10-27 10:30:05] INFO: Main function executed successfully. (main.py:33)
```

Em seguida, uma janela será aberta exibindo a **Matriz de Confusão**, com os eixos e valores claramente identificados, permitindo uma análise visual rápida do desempenho do classificador.