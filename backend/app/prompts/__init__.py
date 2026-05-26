"""
Prompts package initialization
"""

from app.prompts.generation_prompts import (
    get_prompt,
    get_all_diseases,
    get_prompt_text
)

__all__ = [
    "get_prompt",
    "get_all_diseases",
    "get_prompt_text"
]