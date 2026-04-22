"""`chat` pipeline: plan -> retrieve -> answer.

Orchestrates package managers end-to-end. The pipeline takes primitives
(no deps dataclass) and returns the final answer plus the citation-worthy
subset of hits (one per section, positive score, sorted desc). All error
handling lives inside `operations`.
"""

from typing import Any

import asyncpg
from openai import AsyncOpenAI

from algo.llm_engine import manager as llm_manager
from algo.passage_scanner import manager as scanner_manager
from algo.prompt_manager import manager as prompt_manager
from algo.prompt_parser import manager as parser_manager
from algo.query_planner import manager as planner_manager
from algo.retriever import manager as retriever_manager
from algo.retriever.manager import RetrieverSqlPaths
from algo.types import Hit, RetrievalConfig


async def perform_chat(
    messages: list[dict[str, str]],
    pool: asyncpg.Pool,
    prompts: dict[str, dict[str, dict[str, Any]]],
    document_map: str,
    section_to_subpart: dict[str, str],
    embedder_client: AsyncOpenAI,
    embedding_model: str,
    chat_client: AsyncOpenAI,
    retrieval_cfg: RetrievalConfig,
    sql_paths: RetrieverSqlPaths,
    history_window: int,
    language: str,
) -> tuple[str, list[Hit]]:
    """Run the full chat flow and return the LLM answer plus citation hits.

    Stages:
      1. Build planner template vars, round-trip the planner LLM, validate the plan.
      2. Retrieve hits (hybrid search + subpart filter + neighbour expansion).
      3. Build answer template vars, round-trip the answer LLM, extract `answer`.
      4. Reduce hits to one per section (positive score, sorted desc) for citations.
    """
    # 1. Plan: turn the current user turn into a SearchPlan.
    question = prompt_manager.last_user_message(messages=messages)
    history = prompt_manager.format_history(messages=messages, window=history_window)
    planner_messages = await prompt_manager.get_messages(
        prompts=prompts,
        language=language,
        task="chat",
        name="query_planner",
        all_vars={
            "question": question,
            "history": history,
            "document_map": document_map,
        },
    )
    planner_llm_data = await prompt_manager.get_llm_data(
        prompts=prompts, task="chat", name="query_planner", language=language
    )
    planner_result = await llm_manager.llm_request(
        messages=planner_messages,
        model=planner_llm_data["model"],
        provider=planner_llm_data["provider"],
        temperature=planner_llm_data["temperature"],
        timeout=planner_llm_data["timeout"],
        optional_provider=planner_llm_data.get("optional_provider"),
        litellm=bool(planner_llm_data.get("litellm", False)),
        client=chat_client,
    )
    planner_parsed = await parser_manager.parse_content(content=planner_result["content"])
    plan = planner_manager.validate_plan(raw=planner_parsed, fallback_question=question)

    # 2. Retrieve.
    hits = await retriever_manager.retrieve(
        pool=pool,
        plan=plan,
        sql_paths=sql_paths,
        embed_client=embedder_client,
        embed_model=embedding_model,
        cfg=retrieval_cfg,
        section_to_subpart=section_to_subpart,
    )

    # 3. Answer: scanner surfaces enumeration markers as a must-mention
    # checklist for deterministic subclause coverage.
    must_mention = await scanner_manager.format_subclause_hints(hits=hits)
    answer_messages = await prompt_manager.get_messages(
        prompts=prompts,
        language=language,
        task="chat",
        name="chat_answer",
        all_vars={
            "question": question,
            "history": history,
            "passages": prompt_manager.format_passages(hits=hits),
            "document_map": document_map,
            "must_mention": must_mention,
        },
    )
    answer_llm_data = await prompt_manager.get_llm_data(
        prompts=prompts, task="chat", name="chat_answer", language=language
    )
    answer_result = await llm_manager.llm_request(
        messages=answer_messages,
        model=answer_llm_data["model"],
        provider=answer_llm_data["provider"],
        temperature=answer_llm_data["temperature"],
        timeout=answer_llm_data["timeout"],
        optional_provider=answer_llm_data.get("optional_provider"),
        litellm=bool(answer_llm_data.get("litellm", False)),
        client=chat_client,
    )
    answer_parsed = await parser_manager.parse_content(content=answer_result["content"])
    answer = parser_manager.extract_string_field(parsed=answer_parsed, field="answer")

    # 4. Citations: keep one hit per section (positive score), sorted by score desc.
    seen: set[str] = set()
    citation_hits: list[Hit] = []
    for hit in sorted(hits, key=lambda h: h.score, reverse=True):
        if hit.score <= 0 or hit.section_code in seen:
            continue
        seen.add(hit.section_code)
        citation_hits.append(hit)
    return answer, citation_hits
