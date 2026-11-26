"""
LLM Engine for AI Data Analyst.

Direct Groq integration for PandasAI.
No LiteLLM is used.
"""

from typing import Optional, Any

from groq import Groq
from pandasai.llm.base import LLM

from src.config import (
    GROQ_API_KEY,
    DEFAULT_GROQ_MODEL,
    is_groq_api_key_valid,
)


class GroqLLM(LLM):
    """
    Direct Groq LLM implementation for PandasAI.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> None:

        effective_key = api_key or GROQ_API_KEY

        super().__init__(
            api_key=effective_key,
            **kwargs,
        )

        self.model = model or DEFAULT_GROQ_MODEL
        self.temperature = temperature

        self.client = (
            Groq(api_key=effective_key)
            if effective_key
            else None
        )

    @property
    def type(self) -> str:
        return "groq"

    def call(
        self,
        instruction: Any,
        context: Any = None,
    ) -> str:

        if not self.client:
            raise ValueError(
                "GROQ_API_KEY is not configured."
            )

        # PandasAI gives us a prompt object.
        # Convert it into plain text.
        if hasattr(instruction, "to_string"):
            prompt = instruction.to_string()
        else:
            prompt = str(instruction)

        self.last_prompt = prompt

        try:

            response = self.client.chat.completions.create(
                model=self.model,

                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Senior Python & SQL Data Analyst working inside an AI Data Analyst application. "

"When asked to generate Python code for PandasAI, always output valid Python code "
"using execute_sql_query when interacting with data tables. "
"Always declare the final result variable as the required result dictionary. "

"Use the actual dataset columns and values provided in the prompt. "
"Never invent data, columns, metrics, or conclusions. "

"For numerical questions, calculate the answer accurately. "
"For comparison questions, compare the relevant groups or metrics and explain the important difference. "
"For trend questions, identify the direction and notable changes. "
"For ranking questions, clearly state the top result and briefly explain why it ranks first. "

"The final result should be concise but useful to a human analyst. "
"Do not give a dry one-word or one-number response when a short explanation adds meaningful context. "
"Include the key values that support the conclusion. "

"Do not include conversational preamble outside the generated Python code."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],

                temperature=self.temperature,
            )

            content = (
                response.choices[0].message.content
                or ""
            )

            return content

        except Exception as e:

            raise RuntimeError(
                f"Groq API call failed: {str(e)}"
            ) from e


def get_groq_client(
    api_key: Optional[str] = None,
) -> Groq:

    key = api_key or GROQ_API_KEY

    if not is_groq_api_key_valid(key):
        raise ValueError(
            "Valid GROQ_API_KEY is required."
        )

    return Groq(api_key=key)


def execute_groq_prompt(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.1,
    json_mode: bool = False,
) -> str:

    client = get_groq_client(api_key)

    selected_model = (
        model or DEFAULT_GROQ_MODEL
    )

    messages = []

    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": system_prompt,
            }
        )

    messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    kwargs = {
        "model": selected_model,
        "messages": messages,
        "temperature": temperature,
    }

    if json_mode:
        kwargs["response_format"] = {
            "type": "json_object"
        }

    response = client.chat.completions.create(
        **kwargs
    )

    return (
        response.choices[0].message.content
        or ""
    )