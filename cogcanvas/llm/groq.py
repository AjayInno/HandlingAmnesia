"""Groq LLM Backend using OpenAI-compatible API."""

import os
import json
import logging
from typing import List, Optional, Dict, Any
from openai import OpenAI

from cogcanvas.llm.base import LLMBackend
from cogcanvas.models import CanvasObject, ObjectType

logger = logging.getLogger(__name__)


class GroqBackend(LLMBackend):
    """
    Groq backend using OpenAI-compatible API.
    
    Supports models:
    - openai/gpt-oss-120b (more capable, $0.15 input / $0.60 output)
    - openai/gpt-oss-20b (cheaper, $0.075 input / $0.30 output)
    """

    def __init__(
            self,
            model: str = "openai/gpt-oss-120b",
            api_key: Optional[str] = None,
            api_base: Optional[str] = None,
            temperature: float = 0.1,
            max_tokens: int = 2000,

            # ✅ embedding settings
            embedding_provider: str = "openai",
            embedding_model: str = "text-embedding-3-small",
            embedding_api_key: Optional[str] = None,
            embedding_api_base: Optional[str] = None,
        ):
            self.model = model
            self.temperature = temperature
            self.max_tokens = max_tokens

            # -------- Groq Chat Client --------
            groq_key = api_key or os.getenv("GROQ_API_KEY")
            if not groq_key:
                raise ValueError("GROQ_API_KEY missing")

            groq_base = api_base or os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")

            self.chat_client = OpenAI(
                api_key=groq_key,
                base_url=groq_base,
            )

            # -------- Embedding Client --------
            self.embedding_provider = embedding_provider
            self.embedding_model = embedding_model

            if embedding_provider == "openai":
                emb_key = embedding_api_key or os.getenv("OPENAI_API_KEY")
                if not emb_key:
                    raise ValueError("OPENAI_API_KEY missing for embeddings")

                emb_base = embedding_api_base or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")

                self.embed_client = OpenAI(
                    api_key=emb_key,
                    base_url=emb_base,
                )
            else:
                self.embed_client = None  # if using local ST later

    def __init__old(
        self,
        model: str = "openai/gpt-oss-120b",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2000,
    ):
        """
        Initialize Groq backend.

        Args:
            model: Groq model name (default: openai/gpt-oss-120b)
            api_key: Groq API key (default: from GROQ_API_KEY env var)
            api_base: API base URL (default: from GROQ_API_BASE or https://api.groq.com/openai/v1)
            temperature: Sampling temperature
            max_tokens: Max tokens for generation
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Get API credentials
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found in environment. "
                "Set it in .env or pass api_key parameter."
            )

        api_base = api_base or os.getenv(
            "GROQ_API_BASE", "https://api.groq.com/openai/v1"
        )

        self.open_api_key = os.environ.get("EXTRACTOR_API_KEY") or os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")

        # Initialize OpenAI-compatible client
        self.client = OpenAI(
            api_key=self.open_api_key,
            base_url=api_base,
        )

        logger.info(f"Initialized Groq backend with model: {model}")

    def extract_objects(
        self,
        user: str,
        assistant: str,
        existing_objects: List[CanvasObject],
        turn_id: int,
        enable_temporal_fallback: bool = True,
        session_datetime: Optional[str] = None,
        enable_gleaning: bool = False,
    ) -> List[CanvasObject]:
        """
        Extract cognitive artifacts from dialogue using Groq.

        Args:
            user: User message
            assistant: Assistant response
            existing_objects: Previously extracted objects (for deduplication)
            turn_id: Current turn number
            enable_temporal_fallback: Enable temporal resolution
            session_datetime: Session timestamp for relative time resolution
            enable_gleaning: Enable second-pass extraction

        Returns:
            List of extracted CanvasObjects
        """
        # Build context from existing objects (last 5 for deduplication)
        recent_objects = existing_objects[-5:] if existing_objects else []
        context_lines = []
        for obj in recent_objects:
            context_lines.append(f"- [{obj.type.value}] {obj.content[:100]}")
        context_str = "\n".join(context_lines) if context_lines else "None"

        # Extraction prompt
        prompt = f"""Extract cognitive artifacts from this conversation turn.

# Artifact Types:
- decision: Choices made ("Use PostgreSQL")
- key_fact: Important information ("Budget is $500/month")
- todo: Action items ("Set up database migrations")
- reminder: Constraints/preferences ("Must support JSONB")
- insight: Conclusions/realizations ("PostgreSQL fits our needs")
- person_attribute: Information about a person ("Caroline is transgender")
- event: Things that happened ("Attended support group on May 7")
- relationship: Connections between people ("Caroline and Melanie are friends")

# Requirements:
1. Each artifact MUST have a "quote" - the EXACT verbatim text from the dialogue
2. Avoid duplicating these recent artifacts:
{context_str}

# Conversation Turn {turn_id}:
User: {user}
Assistant: {assistant}

# Output JSON (no markdown, no backticks):
{{
  "artifacts": [
    {{
      "type": "decision|key_fact|todo|reminder|insight|person_attribute|event|relationship",
      "content": "Clear description",
      "quote": "EXACT text from dialogue above",
      "source": "user|assistant",
      "confidence": 0.9
    }}
  ]
}}"""

        try:
            # First pass: Extract
            response = self.chat_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You extract structured cognitive artifacts. Return valid JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                #response_format={"type": "json_object"},  # Force JSON
            )

            content = response.choices[0].message.content.strip()

            try:
                data = json.loads(content)
            except json.JSONDecodeError:
                start = content.find("{")
                end = content.rfind("}")
                if start != -1 and end != -1:
                    data = json.loads(content[start:end+1])
                else:
                    logger.error(f"Model returned non-JSON:\n{content}")
                    return []
            artifacts_data = data.get("artifacts", [])

            # Convert to CanvasObjects
            objects = []
            for artifact in artifacts_data:
                try:
                    obj_type = ObjectType(artifact["type"])
                    obj = CanvasObject(
                        type=obj_type,
                        content=artifact["content"],
                        quote=artifact.get("quote", ""),
                        source=artifact.get("source", "user"),
                        confidence=artifact.get("confidence", 0.8),
                        turn_id=turn_id,
                    )
                    objects.append(obj)
                except (ValueError, KeyError) as e:
                    logger.warning(f"Skipping invalid artifact: {e}")
                    continue

            # Second pass: Gleaning (if enabled)
            if enable_gleaning and objects:
                gleaned = self._glean_objects(
                    user, assistant, objects, turn_id
                )
                objects.extend(gleaned)

            return objects

        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return []

    def _glean_objects(
        self,
        user: str,
        assistant: str,
        initial_objects: List[CanvasObject],
        turn_id: int,
    ) -> List[CanvasObject]:
        """
        Second pass to catch missed entities (gleaning).
        """
        # Format initial extractions
        initial_str = "\n".join(
            [f"- [{obj.type.value}] {obj.content}" for obj in initial_objects]
        )

        prompt = f"""Review this conversation for ADDITIONAL artifacts missed in the first pass.

            Focus on:
            1. Entities referred by pronouns ("it", "they", "that")
            2. Implicit subjects or omitted information
            3. Temporal expressions ("yesterday", "next week")
            4. Causal relationships not captured

            First pass found:
            {initial_str}

            Conversation:
            User: {user}
            Assistant: {assistant}

            Output JSON with ONLY NEW artifacts (no duplicates):
            {{
            "artifacts": [...]
            }}"""

        try:
            response = self.chat_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "Find missed entities. Return valid JSON.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=1000,
                #response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content
            data = json.loads(content)
            artifacts_data = data.get("artifacts", [])

            gleaned = []
            for artifact in artifacts_data:
                try:
                    obj_type = ObjectType(artifact["type"])
                    obj = CanvasObject(
                        type=obj_type,
                        content=artifact["content"],
                        quote=artifact.get("quote", ""),
                        source=artifact.get("source", "user"),
                        confidence=artifact.get("confidence", 0.7),
                        turn_id=turn_id,
                    )
                    gleaned.append(obj)
                except (ValueError, KeyError) as e:
                    logger.warning(f"Skipping invalid gleaned artifact: {e}")
                    continue

            return gleaned

        except Exception as e:
            logger.warning(f"Gleaning failed: {e}")
            return []
    

    def embed(self, text: str) -> List[float]:
        if self.embedding_provider != "openai":
            raise NotImplementedError("Only openai embeddings supported in this backend right now")

        response = self.embed_client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return response.data[0].embedding

