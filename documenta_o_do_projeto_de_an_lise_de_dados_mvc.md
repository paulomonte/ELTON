# Projeto de Análise de Dados com Python (Arquitetura MVC)

## 📖 Visão Geral

Este projeto tem como objetivo realizar a coleta, o tratamento, a análise exploratória e a visualização de dados utilizando **Python**. Para garantir a escalabilidade, a manutenibilidade e a clara separação de responsabilidades no código, o projeto adota o padrão arquitetural **MVC (Model-View-Controller)** adaptado ao contexto de ciência e análise de dados.

---

## 🎯 Objetivos

- Estruturar um pipeline de dados limpo, modular e reutilizável.
- Separar a lógica de processamento de dados da camada de visualização e apresentação.
- Facilitar a manutenção, a escrita de testes automatizados e a evolução do projeto (como a migração de relatórios estáticos para dashboards interativos).

---

## 🏗️ Arquitetura MVC na Análise de Dados

A aplicação do padrão MVC neste projeto organiza as responsabilidades da seguinte maneira:

* **Model (`models/`):** Responsável por toda a manipulação de dados e regras de negócio analíticas. Inclui a leitura de fontes de dados (CSVs, bancos de dados, APIs), limpeza, pré-processamento, engenharia de atributos, cálculos estatísticos e modelos preditivos.
* **View (`views/`):** Responsável pela camada de apresentação. Gera gráficos, tabelas formatadas, relatórios exportáveis (PDF, HTML, Excel) ou interfaces interativas (como dashboards em Streamlit, Dash ou CLI). A View não realiza cálculos pesados nem altera os dados originais.
* **Controller (`controllers/`):** Atua como o intermediário que orquestra o fluxo da aplicação. Recebe as solicitações ou parâmetros (filtros de data, seleção de métricas, comandos do usuário), aciona os métodos apropriados no **Model** para processar os dados e envia os resultados prontos para a **View** renderizar.

---

## 📁 Estrutura de Diretórios

```text
projeto-analise-dados-mvc/
│
├── data/
│   ├── raw/                 # Dados brutos e imutáveis (ex: .csv, .xlsx, .json)
│   └── processed/           # Dados limpos e prontos para análise
│
├── src/
│   ├── models/              # Camada Model: ingestão, limpeza e lógica analítica
│   │   ├── __init__.py
│   │   └── data_model.py
│   │
│   ├── views/               # Camada View: geração de gráficos, relatórios e UI
│   │   ├── __init__.py
│   │   └── report_view.py
│   │
│   ├── controllers/         # Camada Controller: orquestração do fluxo MVC
│   │   ├── __init__.py
│   │   └── analysis_controller.py
│   │
│   └── utils/               # Funções auxiliares, configurações e logs
│       ├── __init__.py
│       └── config.py
│
├── notebooks/               # Jupyter Notebooks apenas para prototipagem e exploração
├── outputs/                 # Gráficos, relatórios e arquivos gerados pela View
├── tests/                   # Testes unitários e de integração
│   ├── test_model.py
│   └── test_controller.py
│
├── main.py                  # Ponto de entrada da aplicação
├── requirements.txt         # Lista de dependências do projeto
├── .gitignore               # Arquivos ignorados pelo Git (ex: dados sensíveis, .venv)
└── README.md                # Documentação do projeto
```

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python 3.10+
* **Manipulação e Análise de Dados:** `pandas`, `numpy`
* **Visualização de Dados:** `matplotlib`, `seaborn`, `plotly` *(ou framework de dashboard como `streamlit`)*
* **Testes:** `pytest`
* **Qualidade de Código:** `black`, `flake8` *(opcional)*

---

## ⚙️ Pré-requisitos e Instalação

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/seu-usuario/projeto-analise-dados-mvc.git
   cd projeto-analise-dados-mvc
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Como Executar

Certifique-se de que os arquivos de dados brutos estejam na pasta `data/raw/` (ou configure as variáveis de ambiente para conexão com o banco de dados/API).

Para iniciar a execução principal da análise:

```bash
python main.py
```

*(Caso utilize uma interface web como Streamlit na camada View, substitua pelo comando correspondente, por exemplo: `streamlit run main.py`.)*

---

## 🧪 Executando os Testes

Para garantir que as regras de transformação de dados e o fluxo do controlador estejam funcionando corretamente, execute a suíte de testes:

```bash
pytest
```

---

## 🤝 Contribuição

Contribuições são bem-vindas! Para colaborar com o projeto:

1. Faça um *fork* do repositório.
2. Crie uma nova branch para sua funcionalidade (`git checkout -b feature/nova-analise`).
3. Faça o commit das suas alterações (`git commit -m 'Adiciona nova métrica no Model'`).
4. Envie para o repositório remoto (`git push origin feature/nova-analise`).
5. Abra um *Pull Request*.

---

## 📄 Licença

Este projeto está licenciado sob a licença MIT. Consulte o arquivo `LICENSE` para mais detalhes.