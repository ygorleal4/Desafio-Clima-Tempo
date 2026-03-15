# Agente Meteorológico com Streamlit, Ollama e Open-Meteo

Interface web em **Streamlit** para um agente meteorológico que consulta previsões diárias usando a API **Open-Meteo** e um modelo local compatível com a API da OpenAI, como o **Ollama**.


## Funcionalidades

- Chat interativo para perguntas sobre previsão do tempo.
- Consulta rápida com latitude, longitude e quantidade de dias.
- Integração com **Open-Meteo** para obter previsão diária.
- Suporte a modelos locais via **Ollama** usando cliente compatível com OpenAI.
- Validação de latitude, longitude e número de dias.
- Fallback determinístico caso a resposta do modelo não contenha todos os dados esperados.
- Exibição do estado interno do agente na interface.
- Opção para limpar a conversa.
- Modo de depuração (`debug`).

---

## Tecnologias utilizadas

- [Python 3](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [Open-Meteo](https://open-meteo.com/)
- [Ollama](https://ollama.com/)
- [OpenAI Python SDK](https://pypi.org/project/openai/)
- [python-dotenv](https://pypi.org/project/python-dotenv/)
- [requests](https://pypi.org/project/requests/)

---

## Como funciona

O sistema possui dois blocos principais:

### 1. Agente meteorológico
A classe `AgenteWeather` controla:

- histórico da conversa;
- envio de mensagens para o modelo;
- execução do loop de tools;
- chamada da função `get_daily_forecast`;
- validação da resposta final;
- fallback com formatação determinística, quando necessário.

### 2. Interface Streamlit
A interface permite:

- conversar com o agente via chat;
- configurar modelo, `base_url`, `api_key` e modo debug;
- enviar uma consulta rápida com latitude/longitude;
- visualizar prompt do sistema, tools e histórico interno.

---

## Estrutura principal do código

### `AgenteConfig`
Classe de configuração do agente. Define parâmetros como:

- `model`
- `base_url`
- `api_key`
- `connect_timeout`
- `read_timeout`
- `max_tool_rounds`
- `history_limit`
- `temperature`
- `debug`

### `AgenteWeather`
Classe principal do agente. Responsável por:

- iniciar o cliente OpenAI compatível;
- armazenar o histórico da conversa;
- executar o loop do agente;
- processar chamadas de tools;
- validar e retornar a resposta final.

### `get_daily_forecast`
Função que consulta a API Open-Meteo com:

- latitude;
- longitude;
- quantidade de dias;
- timezone.

Ela retorna uma estrutura com:

- status da operação;
- provedor;
- dados da requisição;
- lista de dias com:
  - data;
  - temperatura máxima;
  - temperatura mínima;
  - precipitação;
  - unidades.

### `format_forecast_response`
Formata a previsão de maneira determinística, garantindo que todos os dados sejam exibidos corretamente.

### `validate_final_answer`
Verifica se a resposta do modelo contém, para cada dia:

- data;
- temperatura máxima;
- temperatura mínima;
- precipitação.

Se faltar alguma informação, o sistema usa o formatter determinístico.

---

## Pré-requisitos

Antes de executar o projeto, você precisa ter instalado:

- Python 3.10+ recomendado
- Ollama em execução localmente (ou outro servidor compatível com API OpenAI)
- Um modelo carregado no Ollama, por exemplo:
  - `qwen2.5:7b`

---

## Instalação

### 1. Clone ou copie o projeto

```bash
git clone <seu-repositorio>
cd <seu-repositorio>