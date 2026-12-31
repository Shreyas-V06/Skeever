
import os

from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_anthropic import ChatAnthropic


class LLMFactory:
    """Create LangChain chat models from supported providers."""

    PROVIDERS = {
        "openai": ChatOpenAI,
        "groq": ChatGroq,
        "gemini": ChatGoogleGenerativeAI,
        "anthropic": ChatAnthropic,
    }

    ENV_KEYS = {
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
        "gemini": "GOOGLE_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }

    @classmethod
    def create(
        cls,
        provider: str,
        model: str,
        temperature: float = 0,
        api_key: str | None = None,
        **kwargs
    ):
        """
        Create and return a LangChain chat model.

        Args:
            provider: openai, groq, gemini or anthropic.
            model: Provider-specific model identifier.
            temperature: Model temperature.
            api_key: Optional API key. Defaults to environment variable.
            **kwargs: Additional provider-specific model arguments.
        """

        provider = provider.lower()

        if provider not in cls.PROVIDERS:
            raise ValueError(
                f"Unsupported provider: {provider}. "
                f"Choose from {list(cls.PROVIDERS)}"
            )

        api_key = api_key or os.getenv(cls.ENV_KEYS[provider])

        if not api_key:
            raise ValueError(
                f"Missing API key for {provider}. "
                f"Set {cls.ENV_KEYS[provider]} or pass api_key."
            )

        model_class = cls.PROVIDERS[provider]

        return model_class(
            model=model,
            temperature=temperature,
            api_key=api_key,
            **kwargs
        )

def get_llm(
    provider: str = "groq",
    model: str = "openai/gpt-oss-120b",
    temperature: float = 0,
    **kwargs
):
    return LLMFactory.create(
        provider=provider,
        model=model,
        temperature=temperature,
        **kwargs
    )