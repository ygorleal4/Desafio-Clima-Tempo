#!/usr/bin/env python3
"""
UI Streamlit para o agente meteorológico original.

Objetivo:
- Manter a lógica exata do código fornecido.
- Apenas adicionar uma interface gráfica em Streamlit.
- Preservar classes, prompts, tools, validações, fallback e comportamento.

Como executar:
    streamlit run streamlit_weather_ui.py
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
LOCAL_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1/")
DEFAULT_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
DAILY_VARS = ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"]

SYSTEM_PROMPT = """Você é um assistente meteorológico que reponde em português do Brasil.

Regras:
- Quando o usuário pedir previsão diária e informar latitude/longitude, chame a tool get_daily_forecast.
- Se latitude ou longitude estiverem ausentes, peça esses dados ao usuário.
- Use `days_ahead=3` por padrão se o usuário não disser quantos dias deseja.
- Responda de forma objetiva.
- Ao responder, cite explicitamente cada data, temperatura máxima, temperatura mínima, precipitação e respectivas unidades.
- Não invente valores. Use apenas os dados retornados pela tool.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_daily_forecast",
            "description": (
                "Busca previsão diária no Open-Meteo usando latitude e longitude. "
                "Retorna uma lista de dias com data, temperatura máxima, mínima e precipitação."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lat": {
                        "type": "number",
                        "description": "Latitude em graus decimais. Ex.: -23.55",
                    },
                    "lon": {
                        "type": "number",
                        "description": "Longitude em graus decimais. Ex.: -46.63",
                    },
                    "days_ahead": {
                        "type": "integer",
                        "description": "Quantidade de dias de previsão diária (1 a 16).",
                        "default": 3,
                    },
                    "timezone": {
                        "type": "string",
                        "description": (
                            "Timezone IANA. Use 'auto' por padrão para resolver a partir das coordenadas."
                        ),
                        "default": "auto",
                    },
                },
                "required": ["lat", "lon"],
                "additionalProperties": False,
            },
        },
    }
]


class WeatherToolError(Exception):
    """Erro controlado da tool de previsão."""


@dataclass
class AgenteConfig:
    model: str = LOCAL_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key: str = DEFAULT_API_KEY
    connect_timeout: int = 5
    read_timeout: int = 20
    max_tool_rounds: int = 3
    history_limit: int = 8
    temperature: float = 0.1
    debug: bool = False


@dataclass
class AgenteWeather:
    config: AgenteConfig
    client: OpenAI = field(init=False)
    conversation: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if OpenAI is None:
            raise RuntimeError("Dependencia `openai` nao encontrada. Instale com `pip install -r requirements.txt`.")
        self.client = OpenAI(base_url=self.config.base_url, api_key=self.config.api_key)
        self.conversation.append({"role": "system", "content": SYSTEM_PROMPT})

    def ask(self, user_input: str) -> str:
        self.conversation.append({"role": "user", "content": user_input})
        answer = self._run_agent_loop()
        self.conversation.append({"role": "assistant", "content": answer})
        self._trim_history()
        return answer

    def _trim_history(self) -> None:
        system_message = self.conversation[0]
        tail = self.conversation[1:]
        if len(tail) > self.config.history_limit * 2:
            tail = tail[-self.config.history_limit * 2 :]
        self.conversation = [system_message] + tail

    def _run_agent_loop(self) -> str:
        messages = [dict(message) for message in self.conversation]
        last_tool_result: Optional[Dict[str, Any]] = None

        for round_idx in range(1, self.config.max_tool_rounds + 1):
            if self.config.debug:
                logging.info("Rodada do agente: %s", round_idx)

            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                tools=TOOLS,
                temperature=self.config.temperature,
            )
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None)

            if tool_calls:
                assistant_payload = self._assistant_message_to_payload(message)
                messages.append(assistant_payload)

                for idx, tool_call in enumerate(tool_calls, start=1):
                    tool_name = tool_call.function.name
                    tool_args = self._coerce_tool_args(tool_call.function.arguments)
                    tool_call_id = getattr(tool_call, "id", None) or f"call_{round_idx}_{idx}"

                    if self.config.debug:
                        logging.info("Tool call: %s(%s)", tool_name, tool_args)

                    tool_result = self._dispatch_tool(tool_name, tool_args)
                    last_tool_result = tool_result
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "name": tool_name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )
                continue

            final_text = (message.content or "").strip()
            if final_text:
                if last_tool_result and not validate_final_answer(final_text, last_tool_result):
                    logging.warning(
                        "Resposta final do modelo não passou na validação. Usando formatter determinístico."
                    )
                    return format_forecast_response(last_tool_result)
                return final_text

        if last_tool_result:
            logging.warning("Loop máximo atingido. Usando formatter determinístico.")
            return format_forecast_response(last_tool_result)
        return "Não consegui concluir a solicitação. Verifique se a pergunta inclui latitude e longitude."

    def _assistant_message_to_payload(self, message: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "role": "assistant",
            "content": message.content or "",
        }

        serialized_tool_calls = []
        for idx, tool_call in enumerate(getattr(message, "tool_calls", []) or [], start=1):
            args = self._coerce_tool_args(tool_call.function.arguments)
            serialized_tool_calls.append(
                {
                    "id": getattr(tool_call, "id", None) or f"tool_call_{idx}",
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            )
        if serialized_tool_calls:
            payload["tool_calls"] = serialized_tool_calls
        return payload

    @staticmethod
    def _coerce_tool_args(arguments: Any) -> Dict[str, Any]:
        if arguments is None:
            return {}
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            try:
                return json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise WeatherToolError(f"Argumentos inválidos da tool: {arguments}") from exc
        raise WeatherToolError(f"Formato inesperado de argumentos da tool: {type(arguments)!r}")

    def _dispatch_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name != "get_daily_forecast":
            return {"ok": False, "error": f"Tool desconhecida: {tool_name}"}

        try:
            return get_daily_forecast(
                lat=tool_args.get("lat"),
                lon=tool_args.get("lon"),
                days_ahead=tool_args.get("days_ahead", 3),
                timezone=tool_args.get("timezone", "auto"),
                connect_timeout=self.config.connect_timeout,
                read_timeout=self.config.read_timeout,
            )
        except WeatherToolError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # pragma: no cover - última linha de defesa
            logging.exception("Erro inesperado ao executar a tool")
            return {"ok": False, "error": f"Erro inesperado na tool: {exc}"}


def get_daily_forecast(
    lat: Any,
    lon: Any,
    days_ahead: Any = 3,
    timezone: str = "auto",
    connect_timeout: int = 5,
    read_timeout: int = 20,
) -> Dict[str, Any]:
    lat_f = _validate_latitude(lat)
    lon_f = _validate_longitude(lon)
    days_i = _validate_days(days_ahead)
    timezone_s = timezone or "auto"

    params = {
        "latitude": lat_f,
        "longitude": lon_f,
        "daily": ",".join(DAILY_VARS),
        "timezone": timezone_s,
        "forecast_days": days_i,
    }

    try:
        response = requests.get(
            OPEN_METEO_URL,
            params=params,
            timeout=(connect_timeout, read_timeout),
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        raise WeatherToolError("Timeout Open-Meteo.") from exc
    except requests.RequestException as exc:
        raise WeatherToolError(f"Falha com Open-Meteo: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise WeatherToolError("A API retornou JSON inválido.") from exc

    daily = payload.get("daily")
    daily_units = payload.get("daily_units")
    if not isinstance(daily, dict) or not isinstance(daily_units, dict):
        raise WeatherToolError("Resposta da API sem blocos 'daily'/'daily_units'.")

    times = daily.get("time", [])
    max_list = daily.get("temperature_2m_max", [])
    min_list = daily.get("temperature_2m_min", [])
    precipitation_list = daily.get("precipitation_sum", [])

    if not times:
        raise WeatherToolError("A API não retornou nada.")

    size = min(len(times), len(max_list), len(min_list), len(precipitation_list))
    if size == 0:
        raise WeatherToolError("A API retornou vazio.")

    days: List[Dict[str, Any]] = []
    for idx in range(size):
        days.append(
            {
                "date": times[idx],
                "temperature_2m_max": max_list[idx],
                "temperature_2m_min": min_list[idx],
                "precipitation_sum": precipitation_list[idx],
                "units": {
                    "temperature_2m_max": daily_units.get("temperature_2m_max", "°C"),
                    "temperature_2m_min": daily_units.get("temperature_2m_min", "°C"),
                    "precipitation_sum": daily_units.get("precipitation_sum", "mm"),
                },
            }
        )

    return {
        "ok": True,
        "provider": "open-meteo",
        "request": {
            "latitude": payload.get("latitude", lat_f),
            "longitude": payload.get("longitude", lon_f),
            "timezone": payload.get("timezone", timezone_s),
            "timezone_abbreviation": payload.get("timezone_abbreviation"),
            "forecast_days": size,
        },
        "days": days,
    }


def format_forecast_response(tool_result: Dict[str, Any]) -> str:
    if not tool_result.get("ok"):
        return f"Não consegui obter a previsão: {tool_result.get('error', 'erro desconhecido')}"

    request = tool_result.get("request", {})
    lat = request.get("latitude")
    lon = request.get("longitude")
    tz = request.get("timezone")
    lines = [
        f"Previsão diária para latitude {lat} e longitude {lon} (timezone: {tz}):"
    ]
    for day in tool_result.get("days", []):
        units = day.get("units", {})
        lines.append(
            "- {date}: máxima de {tmax}{tmax_u}, mínima de {tmin}{tmin_u}, precipitação de {prec}{prec_u}.".format(
                date=day.get("date"),
                tmax=day.get("temperature_2m_max"),
                tmax_u=units.get("temperature_2m_max", "°C"),
                tmin=day.get("temperature_2m_min"),
                tmin_u=units.get("temperature_2m_min", "°C"),
                prec=day.get("precipitation_sum"),
                prec_u=units.get("precipitation_sum", "mm"),
            )
        )
    return "\n".join(lines)


def validate_final_answer(answer: str, tool_result: Dict[str, Any]) -> bool:
    '''seção de validação'''

    if not tool_result.get("ok"):
        return True

    answer_lower = answer.lower()
    for day in tool_result.get("days", []):
        required_fragments = [
            str(day.get("date", "")).lower(),
            str(day.get("temperature_2m_max", "")).lower(),
            str(day.get("temperature_2m_min", "")).lower(),
            str(day.get("precipitation_sum", "")).lower(),
        ]
        if not all(fragment in answer_lower for fragment in required_fragments if fragment):
            return False
    return True


def _validate_latitude(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise WeatherToolError("Latitude inválida. Informe um número entre -90 e 90.") from exc
    if not -90 <= number <= 90:
        raise WeatherToolError("Latitude fora do intervalo válido -90 a 90.")
    return number


def _validate_longitude(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise WeatherToolError("Longitude inválida. Informe um número entre -180 e 180.") from exc
    if not -180 <= number <= 180:
        raise WeatherToolError("Longitude fora do intervalo válido -180 a 180.")
    return number


def _validate_days(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise WeatherToolError("days_ahead inválido. Informe um numero entre 1 e 16.") from exc
    if not 1 <= number <= 16:
        raise WeatherToolError("days_ahead fora do intervalo válido deve ser entre 1 a 16).")
    return number


def build_default_prompt(lat: Any, lon: Any, days_ahead: Any) -> str:
    return (
        "Quero a previsão diária do tempo para "
        f"latitude {lat} e longitude {lon} para os próximos {days_ahead} dias."
    )


def init_session_state() -> None:
    if "agent" not in st.session_state:
        config = AgenteConfig(
            model=LOCAL_MODEL,
            base_url=DEFAULT_BASE_URL,
            api_key=DEFAULT_API_KEY,
            debug=False,
        )
        st.session_state.agent = AgenteWeather(config=config)

    if "ui_history" not in st.session_state:
        st.session_state.ui_history = []

    if "last_error" not in st.session_state:
        st.session_state.last_error = None



def rebuild_agent_if_needed(model: str, base_url: str, api_key: str, debug: bool) -> None:
    current_agent = st.session_state.agent
    current_config = current_agent.config

    needs_rebuild = any(
        [
            current_config.model != model,
            current_config.base_url != base_url,
            current_config.api_key != api_key,
            current_config.debug != debug,
        ]
    )

    if needs_rebuild:
        config = AgenteConfig(
            model=model,
            base_url=base_url,
            api_key=api_key,
            debug=debug,
        )
        st.session_state.agent = AgenteWeather(config=config)
        st.session_state.ui_history = []
        st.session_state.last_error = None



def clear_conversation() -> None:
    config = st.session_state.agent.config
    st.session_state.agent = AgenteWeather(config=config)
    st.session_state.ui_history = []
    st.session_state.last_error = None



def render_history() -> None:
    for item in st.session_state.ui_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])



def main() -> None:
    st.set_page_config(page_title="Agente Meteorológico", page_icon="🌦️", layout="wide")
    init_session_state()

    st.title("🌦️ Desafio Técnico com Ollama + Open-Meteo")


    with st.sidebar:
        st.header("Configuração")
        model = st.text_input("Modelo", value=st.session_state.agent.config.model)
        base_url = st.text_input("Base URL", value=st.session_state.agent.config.base_url)
        api_key = st.text_input("API Key", value=st.session_state.agent.config.api_key, type="password")
        debug = st.checkbox("Debug", value=st.session_state.agent.config.debug)

        rebuild_agent_if_needed(model=model, base_url=base_url, api_key=api_key, debug=debug)

        st.divider()
        st.subheader("Consulta rápida")
        lat = st.text_input("Latitude", value="-23.55")
        lon = st.text_input("Longitude", value="-46.63")
        days_ahead = st.number_input("Dias", min_value=1, max_value=16, value=3, step=1)

        if st.button("Enviar consulta rápida", use_container_width=True):
            prompt = build_default_prompt(lat, lon, days_ahead)
            st.session_state.ui_history.append({"role": "user", "content": prompt})
            try:
                answer = st.session_state.agent.ask(prompt)
                st.session_state.ui_history.append({"role": "assistant", "content": answer})
                st.session_state.last_error = None
            except Exception as exc:
                st.session_state.last_error = str(exc)
                st.session_state.ui_history.append(
                    {"role": "assistant", "content": f"Erro ao processar a solicitação: {exc}"}
                )
            st.rerun()

        if st.button("Limpar conversa", use_container_width=True):
            clear_conversation()
            st.rerun()

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Chat")
        render_history()

        user_input = st.chat_input("Digite sua pergunta sobre previsão do tempo...")
        if user_input:
            st.session_state.ui_history.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            try:
                with st.chat_message("assistant"):
                    with st.spinner("Consultando agente..."):
                        answer = st.session_state.agent.ask(user_input)
                    st.markdown(answer)
                st.session_state.ui_history.append({"role": "assistant", "content": answer})
                st.session_state.last_error = None
            except Exception as exc:
                error_msg = f"Erro ao processar a solicitação: {exc}"
                with st.chat_message("assistant"):
                    st.markdown(error_msg)
                st.session_state.ui_history.append({"role": "assistant", "content": error_msg})
                st.session_state.last_error = str(exc)

    with col2:
        st.subheader("Estado")
        st.metric("Mensagens na UI", len(st.session_state.ui_history))
        st.metric("Mensagens internas", len(st.session_state.agent.conversation))

        if st.session_state.last_error:
            st.error(st.session_state.last_error)
        else:
            st.success("Sem erros recentes.")

        with st.expander("System prompt", expanded=False):
            st.code(SYSTEM_PROMPT)

        with st.expander("Tools", expanded=False):
            st.json(TOOLS)

        with st.expander("Histórico interno do agente", expanded=False):
            st.json(st.session_state.agent.conversation)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
