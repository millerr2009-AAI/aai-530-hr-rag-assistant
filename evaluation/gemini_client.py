import os

from google import genai
from google.genai import types

from hr_assistant.generation import GenerationError, _parse_json_payload


class GeminiClient:
    """Gemini backend for LocalHFRAGGenerator (StructuredLLMClient protocol)."""

    def __init__(self, model_name=None, temperature=0.0):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise GenerationError("Set GEMINI_API_KEY before using GeminiClient.")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
        self.temperature = temperature
        self._client = genai.Client(api_key=key)

    def generate_structured(self, system_prompt, user_prompt):
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        return _parse_json_payload(response.text or "")
