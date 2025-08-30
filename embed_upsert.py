import os
import json
import hashlib
from typing import List, Dict, Tuple

from dotenv import load_dotenv
from tqdm import tqdm

from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore


def ensure_index_exists(pc: Pinecone, index_name: str, dimension: int, metric: str = "cosine") -> None:
    """Create Pinecone index if it does not exist (serverless by default)."""
    try:
        # Best-effort detection of existing indexes across client versions
        existing = pc.list_indexes()
        existing_names: List[str] = []
        if isinstance(existing, list):
            # list of objects with 'name' attr or dicts
            for i in existing:
                name = getattr(i, "name", None) or (i.get("name") if isinstance(i, dict) else None)
                if name:
                    existing_names.append(name)
        elif hasattr(existing, "indexes"):
            # names within attribute 'indexes'
            for i in getattr(existing, "indexes"):
                name = getattr(i, "name", None) or (i.get("name") if isinstance(i, dict) else None)
                if name:
                    existing_names.append(name)
        if index_name in existing_names:
            return
    except Exception:
        # If listing indexes fails, try to describe; if that works, assume it exists
        try:
            pc.Index(index_name)
            return
        except Exception:
            pass

    cloud = os.getenv("PINECONE_CLOUD", "aws")
    region = os.getenv("PINECONE_REGION", "us-east-1")
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric=metric,
        spec=ServerlessSpec(cloud=cloud, region=region),
    )


def load_services(path: str) -> List[Tuple[str, Dict[str, str]]]:
    """Load services from RTS JSON. Returns list of (text, metadata)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: List[Tuple[str, Dict[str, str]]] = []
    departments = data.get("departments", {})
    for dept_key, dept in departments.items():
        dept_name = dept.get("name") or dept_key
        services = dept.get("services", {})
        for svc_key, svc in services.items():
            svc_name = svc.get("name") or svc_key
            documents = svc.get("documents", [])
            searchable_text = svc.get("searchable_text")

            if not searchable_text:
                doc_list = ", ".join(documents)
                searchable_text = f"Department: {dept_name}. Service: {svc_name}. Required documents: {doc_list}"

            metadata = {
                "department": dept_name,
                "service": svc_name,
                "document_count": str(svc.get("document_count", len(documents))),
            }

            results.append((searchable_text, metadata))

    return results


def build_ids(entries: List[Tuple[str, Dict[str, str]]]) -> List[str]:
    ids: List[str] = []
    for _, meta in entries:
        key = f"{meta['department']}|{meta['service']}"
        ids.append(hashlib.md5(key.encode("utf-8")).hexdigest())
    return ids


def main() -> None:
    load_dotenv()

    json_path = os.getenv("RTS_JSON_PATH", os.path.join("data", "rts_services_data.json"))
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find RTS JSON at: {json_path}")

    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX") or os.getenv("PINECONE_INDEX_NAME")
    if not pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY not set in environment.")
    if not index_name:
        raise RuntimeError("PINECONE_INDEX or PINECONE_INDEX_NAME not set in environment.")

    # Use sentence-transformers via LangChain wrapper
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # Ensure Pinecone index exists with correct dimension
    pc = Pinecone(api_key=pinecone_api_key)
    ensure_index_exists(pc, index_name=index_name, dimension=embeddings.client.get_sentence_embedding_dimension())

    # Prepare texts and metadata
    entries = load_services(json_path)
    texts: List[str] = [t for t, _ in entries]
    metadatas: List[Dict[str, str]] = [m for _, m in entries]
    ids: List[str] = build_ids(entries)

    # Upsert via LangChain's PineconeVectorStore
    vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    # Add in small batches for progress visibility
    batch_size = int(os.getenv("UPSERT_BATCH_SIZE", "64"))
    for start in tqdm(range(0, len(texts), batch_size), desc="Upserting to Pinecone"):
        end = start + batch_size
        vectorstore.add_texts(
            texts=texts[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )

    print(f"Upsert completed. Total records: {len(texts)} into index '{index_name}'.")


if __name__ == "__main__":
    main()


