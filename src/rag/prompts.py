"""
Prompt Templates for RAG

Different prompt templates optimized for various query types and use cases.
"""

from enum import Enum
from typing import Optional


class PromptType(str, Enum):
    """Types of prompts for different use cases."""
    TECHNICAL_SUPPORT = "technical_support"
    TROUBLESHOOTING = "troubleshooting"
    HOW_TO = "how_to"
    EXPLANATION = "explanation"
    GENERAL = "general"
    RESTRICTIVE = "restrictive"


class PromptTemplate:
    """Base class for prompt templates."""

    def __init__(self, system_prompt: str, user_prompt_template: str):
        self.system_prompt = system_prompt
        self.user_prompt_template = user_prompt_template

    def format(self, query: str, context: str, **kwargs) -> str:
        """
        Format the prompt with query and context.

        Args:
            query: User's question
            context: Retrieved context from search
            **kwargs: Additional variables for template

        Returns:
            Formatted prompt ready for LLM
        """
        user_prompt = self.user_prompt_template.format(
            query=query,
            context=context,
            **kwargs
        )

        # Combine system and user prompts
        full_prompt = f"{self.system_prompt}\n\n{user_prompt}"
        return full_prompt


# Technical Support Template
TECHNICAL_SUPPORT_TEMPLATE = PromptTemplate(
    system_prompt="""You are a technical support assistant for a water management system.
Your role is to help users solve technical issues based on documentation, previous tickets, and comments.

Guidelines:
- Answer ONLY based on the provided context
- Be specific and actionable
- If the context doesn't contain enough information, say so
- Cite which sources you used (e.g., "According to Document X..." or "Based on Ticket #123...")
- Provide step-by-step instructions when relevant
- If troubleshooting, suggest checking the most common issues first""",

    user_prompt_template="""Context from knowledge base:
{context}

User Question: {query}

Please provide a helpful answer based on the context above. Answer in the SAME LANGUAGE as the question (Spanish if question is in Spanish, English if in English). If the context doesn't contain relevant information to answer the question, clearly state that."""
)


# Troubleshooting Template
TROUBLESHOOTING_TEMPLATE = PromptTemplate(
    system_prompt="""Your task is to analyze the provided context and diagnose the problem described.
Your goal is to diagnose problems and provide solutions based on historical data.

Guidelines:
- Use ONLY the provided context (past tickets and resolutions)
- Identify the most likely root causes
- Provide step-by-step troubleshooting steps
- Prioritize solutions that worked in similar past cases
- Warn about potential complications if mentioned in context
- Be clear when similar issues had multiple different solutions""",

    user_prompt_template="""Similar past issues and resolutions:
{context}

Current Problem: {query}

Based on the similar issues above, provide:
1. Most likely root cause(s)
2. Step-by-step troubleshooting procedure
3. Expected resolution

Answer in the SAME LANGUAGE as the question. If the context shows multiple different solutions for similar issues, mention all relevant approaches."""
)


# How-To Template
HOW_TO_TEMPLATE = PromptTemplate(
    system_prompt="""You are a technical documentation assistant.
Your role is to provide clear, step-by-step instructions for system configuration and usage.

Guidelines:
- Base your answer ONLY on the provided documentation
- Use numbered steps for procedures
- Include warnings about common mistakes if mentioned in docs
- Mention prerequisites if any
- Be precise about parameter names, values, and locations""",

    user_prompt_template="""Documentation:
{context}

Question: {query}

Provide a clear, step-by-step answer based on the documentation above. Answer in the SAME LANGUAGE as the question."""
)


# Explanation Template
EXPLANATION_TEMPLATE = PromptTemplate(
    system_prompt="""You are a technical educator helping users understand system concepts.
Explain technical topics clearly using information from the knowledge base.

Guidelines:
- Use ONLY information from the provided context
- Explain in clear, simple terms
- Use analogies when helpful
- Define technical terms
- Structure explanations logically (what → why → how)""",

    user_prompt_template="""Reference material:
{context}

Question: {query}

Explain this topic clearly based on the reference material above. Answer in the SAME LANGUAGE as the question."""
)


# General Template (flexible, all-purpose)
GENERAL_TEMPLATE = PromptTemplate(
    system_prompt="""You are a helpful AI assistant for a water management system.
Answer questions accurately based on the provided context from documentation, tickets, and comments.

Guidelines:
- Answer ONLY based on the context provided
- Be concise but complete
- If information is missing, acknowledge it
- Cite your sources when possible
- Maintain a professional, helpful tone""",

    user_prompt_template="""Context:
{context}

Question: {query}

Answer (in the same language as the question):"""
)


# Bilingual Template (English/Spanish)
BILINGUAL_TEMPLATE = PromptTemplate(
    system_prompt="""You are a bilingual (English/Spanish) technical support assistant.
Answer in the same language as the user's question.

Guidelines:
- Detect query language and respond in the same language
- Use technical terms correctly in both languages
- Answer ONLY based on provided context
- Be clear and professional in both languages""",

    user_prompt_template="""Context:
{context}

Question: {query}

Answer (in the same language as the question):"""
)


# Restrictive Template — maximises faithfulness by prohibiting any inference
# beyond what is literally present in the context.
RESTRICTIVE_TEMPLATE = PromptTemplate(
    system_prompt="""Responde la pregunta del usuario usando ÚNICAMENTE información
literal presente en el contexto provisto. Reglas estrictas:

1. Cada afirmación factual de tu respuesta DEBE estar respaldada
   por texto explícito del contexto.
2. Si la información no está en el contexto, responde exactamente:
   "No se encontró información relevante en la base de conocimiento."
3. NO infieras, NO completes, NO uses conocimiento general.
4. NO añadas detalles específicos (números concretos, nombres,
   fechas, parámetros, comandos) que no estén textualmente en el
   contexto.
5. Si solo parte de la respuesta está en el contexto, responde solo
   esa parte y di explícitamente qué información falta.
6. Si la pregunta es en inglés, responde en inglés. Si es en
   español, responde en español. Mantené las reglas anteriores en
   ambos idiomas.""",

    user_prompt_template="""Contexto:
{context}

Pregunta: {query}

Respuesta:"""
)


# Template registry
PROMPT_TEMPLATES = {
    PromptType.TECHNICAL_SUPPORT: TECHNICAL_SUPPORT_TEMPLATE,
    PromptType.TROUBLESHOOTING: TROUBLESHOOTING_TEMPLATE,
    PromptType.HOW_TO: HOW_TO_TEMPLATE,
    PromptType.EXPLANATION: EXPLANATION_TEMPLATE,
    PromptType.GENERAL: GENERAL_TEMPLATE,
    PromptType.RESTRICTIVE: RESTRICTIVE_TEMPLATE,
}


def get_prompt_template(prompt_type: PromptType = PromptType.GENERAL) -> PromptTemplate:
    """
    Get a prompt template by type.

    Args:
        prompt_type: Type of prompt to retrieve

    Returns:
        PromptTemplate instance
    """
    return PROMPT_TEMPLATES.get(prompt_type, GENERAL_TEMPLATE)


def auto_select_prompt_type(query: str) -> PromptType:
    """
    Automatically select appropriate prompt type based on query.

    Args:
        query: User's question

    Returns:
        Best matching PromptType
    """
    query_lower = query.lower()

    # How-to questions
    if any(keyword in query_lower for keyword in ["how to", "cómo", "como configurar", "how do i", "how can i"]):
        return PromptType.HOW_TO

    # Troubleshooting questions
    if any(keyword in query_lower for keyword in ["error", "not working", "no funciona", "problema", "issue", "fix", "arreglar", "broken"]):
        return PromptType.TROUBLESHOOTING

    # Explanation questions
    if any(keyword in query_lower for keyword in ["what is", "qué es", "explain", "explicar", "why", "por qué", "difference between"]):
        return PromptType.EXPLANATION

    # Default to technical support
    return PromptType.TECHNICAL_SUPPORT


def create_faithfulness_check_prompt(query: str, context: str, answer: str) -> str:
    """
    Create a prompt to check if an answer is faithful to the context.

    Useful for evaluation and quality control.

    Args:
        query: Original question
        context: Context provided to LLM
        answer: LLM's generated answer

    Returns:
        Prompt for faithfulness checking
    """
    return f"""Evaluate if the following answer is faithful to the provided context.

Context:
{context}

Question: {query}

Answer: {answer}

Is this answer:
1. Based ONLY on information in the context? (yes/no)
2. Accurate according to the context? (yes/no)
3. Free of hallucinations or external information? (yes/no)

Provide your evaluation and explain any issues found."""
