"""
Configuration for diet labeling LLM.

Define the base model name here so it can be adjusted without touching
the main agent logic.
"""

# Default model used for diet compatibility checks.
# Can be any valid OpenAI model ID or alias understood by _alias_model_name,
# e.g. "gpt-4.1", "gpt-4o-mini", "gpt5-low".
DIET_LLM_MODEL: str = "gpt-4.1"


