"""chunks.jsonl → Chroma (chroma_db/, 컬렉션 policy, 코사인)

문서는 'passage: ' 접두어로 임베딩 (search.py의 embed_passages).
실행: ./venv/bin/python build_chroma.py   (재실행 시 컬렉션을 지우고 다시 만든다)
"""
import json

import chromadb

from search import BASE, COLLECTION, DB_DIR, EMBED_MODEL, embed_passages


def main():
    rows = [json.loads(l) for l in (BASE / "chunks.jsonl").open(encoding="utf-8")]
    client = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": EMBED_MODEL},
    )
    col.add(
        ids=[r["chunk_id"] for r in rows],
        documents=[r["text"] for r in rows],
        embeddings=embed_passages([r["text"] for r in rows]),
        metadatas=[{"page": r["page"], "section": r["section"], "clause": r["clause"]} for r in rows],
    )
    print(f"저장: {DB_DIR}  컬렉션 '{COLLECTION}' {col.count()}개  (space={col.configuration['hnsw']['space']})")


if __name__ == "__main__":
    main()
