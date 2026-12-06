from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from askdoc.db.models import Base
from askdoc.storage.pgvector_store import PgVectorStore


def _insert_chunk(
    session: Session, job_id: UUID, file_name: str, created_at: datetime, chunk_index: int
) -> None:
    session.execute(
        text(
            """
            INSERT INTO document_chunk_embeddings
                (chunk_id, job_id, file_name, chunk_index, text, embedding, created_at)
            VALUES (:chunk_id, :job_id, :file_name, :chunk_index, :text, :embedding, :created_at)
            """
        ),
        {
            "chunk_id": str(uuid4()),
            "job_id": str(job_id),
            "file_name": file_name,
            "chunk_index": chunk_index,
            "text": "chunk",
            "embedding": "[]",
            "created_at": created_at.isoformat(),
        },
    )


def test_list_documents_groups_chunks_counts_and_paginates_deterministically() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    oldest_timestamp = timestamp - timedelta(days=1)
    newest_job = UUID("00000000-0000-0000-0000-000000000003")
    tied_job = UUID("00000000-0000-0000-0000-000000000002")
    older_job = UUID("00000000-0000-0000-0000-000000000001")

    with Session(engine) as session:
        _insert_chunk(session, newest_job, "newest.txt", timestamp, 0)
        _insert_chunk(session, newest_job, "newest.txt", timestamp + timedelta(hours=1), 1)
        _insert_chunk(session, tied_job, "tied.txt", timestamp, 0)
        _insert_chunk(session, older_job, "older.txt", oldest_timestamp, 0)
        session.commit()

        store = PgVectorStore(session)
        first_page, first_total = store.list_documents(limit=1, offset=0)
        second_page, second_total = store.list_documents(limit=1, offset=1)
        third_page, third_total = store.list_documents(limit=1, offset=2)
        beyond_page, beyond_total = store.list_documents(limit=1, offset=3)

    assert first_total == second_total == third_total == beyond_total == 3
    assert [doc.job_id for doc in first_page] == [newest_job]
    assert [doc.job_id for doc in second_page] == [tied_job]
    assert [doc.job_id for doc in third_page] == [older_job]
    assert [doc.job_id for page in (first_page, second_page, third_page) for doc in page] == [
        newest_job,
        tied_job,
        older_job,
    ]
    assert beyond_page == []
    assert first_page[0].file_name == "newest.txt"
    assert first_page[0].created_at == timestamp

    engine.dispose()


def test_list_documents_empty_result() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)

    with Session(engine) as session:
        items, total = PgVectorStore(session).list_documents(limit=20, offset=0)

    assert items == []
    assert total == 0
    engine.dispose()
