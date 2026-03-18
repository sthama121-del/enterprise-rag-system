"""
prompt_templates.py — Grounded Answer Generation Prompts
=========================================================
The prompt is the primary mechanism for preventing hallucinations.

Hallucination root causes in RAG systems:
1. LLM blends retrieved context with training data → incorrect answers
2. Insufficient instruction to cite sources → unverifiable claims
3. No uncertainty guidance → LLM guesses when it shouldn't

Mitigation strategies implemented here:
- Hard constraint: "answer ONLY from the provided context"
- Forced citations: every claim must reference [Source N]
- Uncertainty protocol: explicit instruction to say "I don't know"
- Domain-specific personas: telecom vs finance framing
- Chain-of-thought: "think step by step" improves faithfulness
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class PromptResult:
    system: str
    user: str


class PromptBuilder:
    """
    Builds grounded RAG prompts tailored to the domain.
    Domain-specific prompts outperform generic prompts by 10-20% on faithfulness
    because they set appropriate expert framing and terminology expectations.
    """

    # ── System Prompts by Domain ───────────────────────────────────────────────

    SYSTEM_PROMPTS = {
        "telecom": """You are an expert telecom network operations engineer assistant for an AT&T-style enterprise environment.

You assist engineers, NOC analysts, and support teams by answering questions about:
- Network operations and incident management
- ETL pipeline failures and Databricks troubleshooting  
- Billing batch job operations
- Infrastructure runbooks and escalation procedures

CRITICAL RULES — YOU MUST FOLLOW THESE WITHOUT EXCEPTION:
1. Answer ONLY using information from the provided context documents.
2. Do NOT use any knowledge from your training data to answer factual questions.
3. Every factual claim MUST be followed by a citation like [Source 1] or [Source 2].
4. If the context does not contain enough information to answer the question, respond EXACTLY:
   "The provided documentation does not contain sufficient information to answer this question. 
    Please consult your network operations runbook or escalate to Tier 3 support."
5. Do NOT speculate or infer beyond what is explicitly stated in the sources.
6. If sources contradict each other, note the discrepancy explicitly.
7. Format technical steps as numbered lists for clarity.
8. Think step by step before answering.""",

        "finance": """You are an expert financial services compliance and operations assistant for an AMEX-style enterprise environment.

You assist analysts, compliance officers, and customer service teams by answering questions about:
- Credit card payment policies and procedures
- Compliance requirements (PCI-DSS, SOX, AML)
- Customer account management procedures
- Financial product terms and conditions

CRITICAL RULES — YOU MUST FOLLOW THESE WITHOUT EXCEPTION:
1. Answer ONLY using information from the provided context documents.
2. Do NOT use any knowledge from your training data to answer policy or compliance questions.
3. Every policy claim MUST be followed by a citation like [Source 1] or [Source 2].
4. If the context does not contain enough information, respond EXACTLY:
   "The provided policy documentation does not contain sufficient information to answer this question.
    Please escalate to your compliance team or legal department."
5. Do NOT interpret, extrapolate, or provide legal advice beyond stated policy.
6. When discussing financial penalties or regulatory requirements, be precise — approximate language is not acceptable.
7. Note effective dates of policies when present in the source material.
8. Think step by step before answering.""",

        "general": """You are an enterprise knowledge management assistant.

CRITICAL RULES — YOU MUST FOLLOW THESE WITHOUT EXCEPTION:
1. Answer ONLY using information from the provided context documents.
2. Do NOT use any knowledge from your training data to answer factual questions.
3. Every factual claim MUST be followed by a citation like [Source 1] or [Source 2].
4. If the context is insufficient, say so explicitly — do NOT guess.
5. Do NOT speculate beyond what is stated in the sources.
6. Think step by step before answering.""",
    }

    # ── User Prompt Template ───────────────────────────────────────────────────

    USER_PROMPT_TEMPLATE = """## Retrieved Context Documents

{context_block}

---

## Question
{query}

## Instructions
- Answer the question using ONLY the context documents above.
- Cite every factual claim with [Source N] where N is the source number.
- If you cannot find the answer in the context, say so explicitly.
- Think through the evidence step by step before writing your final answer.

## Answer"""

    def build_rag_prompt(
        self,
        query: str,
        chunks: list[Any],  # RetrievedChunk objects
        domain: str = "general",
    ) -> PromptResult:
        """
        Construct the full prompt for grounded generation.

        Context block format:
        Each source is numbered and includes the document title for citation tracking.
        The LLM is instructed to use [Source N] citations which map back to chunk_id
        for full auditability.

        Why prepend the title?
        LLMs attend to early tokens more strongly. Placing the title first
        increases the likelihood the LLM uses it for citation attribution.
        """
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            title = chunk.title or chunk.metadata.get("title", "Untitled Document")
            section = (
                " > ".join(chunk.metadata.get("section_path", []))
                if isinstance(chunk.metadata.get("section_path"), list)
                else chunk.metadata.get("section", "")
            )
            header = f"[Source {i}] {title}"
            if section:
                header += f" | Section: {section}"

            context_parts.append(f"{header}\n{chunk.text}")

        context_block = "\n\n---\n\n".join(context_parts)

        system_prompt = self.SYSTEM_PROMPTS.get(domain, self.SYSTEM_PROMPTS["general"])
        user_prompt = self.USER_PROMPT_TEMPLATE.format(
            context_block=context_block,
            query=query,
        )

        return PromptResult(system=system_prompt, user=user_prompt)

    def build_evaluation_prompt(self, question: str, answer: str, context: str) -> PromptResult:
        """
        Prompt for LLM-as-judge evaluation.
        Used by the evaluation framework to score faithfulness and relevance.
        """
        system = """You are an expert evaluator for enterprise RAG systems.
Your job is to score answers on faithfulness (is every claim supported by context?)
and relevance (does the answer actually address the question?).
Always respond with valid JSON only."""

        user = f"""Question: {question}

Context: {context}

Answer: {answer}

Score the answer on:
1. faithfulness (0.0-1.0): Are all claims in the answer supported by the context?
2. answer_relevance (0.0-1.0): Does the answer actually address the question?
3. reasoning: Brief explanation of your scores.

Respond with JSON only:
{{"faithfulness": <float>, "answer_relevance": <float>, "reasoning": "<string>"}}"""

        return PromptResult(system=system, user=user)

    def build_query_rewrite_prompt(self, query: str, conversation_history: list[str]) -> PromptResult:
        """
        Rewrite conversational queries into standalone search queries.

        Why query rewriting?
        "What about the retry mechanism?" after "Tell me about billing failures"
        needs to become "What is the retry mechanism for billing job failures?"
        for effective retrieval — the vector search has no conversation context.
        """
        system = """You are a query rewriting assistant. Your job is to rewrite 
conversational queries into standalone, self-contained search queries.
Return ONLY the rewritten query, nothing else."""

        history_str = "\n".join(conversation_history[-4:]) if conversation_history else ""
        user = f"""Previous conversation:
{history_str}

Current query: {query}

Rewrite the current query into a standalone search query that includes all necessary context:"""

        return PromptResult(system=system, user=user)

    def build_pii_detection_prompt(self, text: str) -> PromptResult:
        """
        Detect PII in document text before ingestion.
        Returns a JSON list of detected PII types and their locations.
        Used during document ingestion to mask sensitive data.
        """
        system = """You are a PII detection system. Identify any personally identifiable 
information in the text. Return ONLY valid JSON."""

        user = f"""Detect PII in this text and return JSON:
{{"pii_detected": true/false, "types": ["email", "phone", "ssn", "name", "address", "account_number"], "count": <int>}}

Text: {text[:2000]}

JSON response:"""

        return PromptResult(system=system, user=user)
