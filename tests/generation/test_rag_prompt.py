from askdoc.contracts.query import QueryMatch
from askdoc.generation.rag_prompt import build_rag_user_prompt, rag_system_prompt


def test_rag_system_prompt_mentions_context_only_rule() -> None:
    prompt = rag_system_prompt()
    assert "only the" in prompt.lower() or "only on the context" in prompt.lower()
    assert "do not invent" in prompt.lower()


def test_build_rag_user_prompt_with_matches(sample_match: QueryMatch) -> None:
    prompt = build_rag_user_prompt(query="Where are embeddings stored?", matches=[sample_match])

    assert "Where are embeddings stored?" in prompt
    assert sample_match.file_name in prompt
    assert sample_match.text in prompt
    assert "score=0.910" in prompt


def test_build_rag_user_prompt_preserves_match_order_and_metadata() -> None:
    matches = [
        QueryMatch(
            chunk_id="00000000-0000-0000-0000-000000000001",
            job_id="00000000-0000-0000-0000-000000000011",
            file_name="zeta.txt",
            chunk_index=7,
            text="Third-ranked snippet.",
            score=0.83,
        ),
        QueryMatch(
            chunk_id="00000000-0000-0000-0000-000000000002",
            job_id="00000000-0000-0000-0000-000000000012",
            file_name="alpha.txt",
            chunk_index=2,
            text="Top-ranked snippet.",
            score=0.97,
        ),
        QueryMatch(
            chunk_id="00000000-0000-0000-0000-000000000003",
            job_id="00000000-0000-0000-0000-000000000013",
            file_name="mu.txt",
            chunk_index=5,
            text="Second-ranked snippet.",
            score=0.91,
        ),
    ]

    prompt = build_rag_user_prompt(query="Ranked retrieval?", matches=matches)

    first_match = "[1] file=zeta.txt chunk=7 score=0.830\nThird-ranked snippet."
    second_match = "[2] file=alpha.txt chunk=2 score=0.970\nTop-ranked snippet."
    third_match = "[3] file=mu.txt chunk=5 score=0.910\nSecond-ranked snippet."

    assert prompt.index(first_match) < prompt.index(second_match) < prompt.index(third_match)


def test_build_rag_user_prompt_without_matches() -> None:
    prompt = build_rag_user_prompt(query="Anything?", matches=[])

    assert "Anything?" in prompt
    assert "no matching document chunks" in prompt
