import argparse
import json
from pathlib import Path

# Define absolute paths relative to repository root
ROOT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_JSONL_PATH = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
MODEL_NAME = "law-ai/InLegalBERT"

def read_jsonl(path):
    """Safely stream chunks from jsonl."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def mean_pooling(model_output, attention_mask):
    """Apply mean pooling to get sentence/chunk dense embeddings from token hidden states."""
    import torch
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask

def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the InLegalBERT FAISS chunk index.")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_JSONL_PATH)
    parser.add_argument("--output-dir", type=Path, default=VECTOR_STORE_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256,
                        help="Tokenizer sequence length used for both index and query embeddings")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    import faiss
    import numpy as np
    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModel

    print(f"Loading chunks from {args.chunks}...")
    if not args.chunks.exists():
        print("Error: chunks.jsonl not found. Run the data pipeline first.")
        return

    chunks = list(read_jsonl(args.chunks))
    if not chunks:
        print("Error: chunks.jsonl is empty.")
        return

    print(f"Loaded {len(chunks)} text chunks for dense indexing.")

    # Setup device (GPU if available, else CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    print(f"Initializing tokenizer and model: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device)
    model.eval()

    texts = [c["text"] for c in chunks]
    batch_size = args.batch_size
    all_embeddings = []

    print("Generating dense embeddings using InLegalBERT...")
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i + batch_size]
            
            encoded_input = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors='pt'
            ).to(device)

            model_output = model(**encoded_input)
            
            # Perform pooling
            sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
            
            # Normalize embeddings for cosine similarity search via Inner Product index
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            
            all_embeddings.append(sentence_embeddings.cpu().numpy())

    # Concatenate all embeddings into a single numpy array
    embeddings_matrix = np.vstack(all_embeddings).astype('float32')
    dimension = embeddings_matrix.shape[1]
    print(f"Embedding shape: {embeddings_matrix.shape} (Dimension: {dimension})")

    # ==========================================
    # Build FAISS Index
    # ==========================================
    print("Building FAISS index (IndexFlatIP for cosine similarity)...")
    # IndexFlatIP with normalized vectors computes exact cosine similarity
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_matrix)
    print(f"Total vectors indexed in FAISS: {index.ntotal}")

   
   
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "inlegalbert_faiss.index"
    metadata_path = args.output_dir / "chunk_metadata.json"
    manifest_path = args.output_dir / "index_manifest.json"
    faiss.write_index(index, str(index_path))


    # 2. Save metadata mapping (links FAISS integer IDs back to chunk_id, doc_id, and text)
    
    metadata = [
    {
        "faiss_id": idx,
        "chunk_id": c.get("chunk_id"),
        "doc_id": c.get("doc_id"),
        "page": c.get("page", c.get("page_start")),
        "page_start": c.get("page_start"),
        "page_end": c.get("page_end"),
        "section": c.get("section"),
        "source_file": c.get("source_file"),
        "case_name": c.get("case_name"),
        "text": c["text"]
    }
    for idx, c in enumerate(chunks)
]

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    manifest = {
        "schema_version": "1.0",
        "model_name": args.model_name,
        "source_chunks": str(args.chunks),
        "vector_count": int(index.ntotal),
        "embedding_dimension": int(dimension),
        "max_length": args.max_length,
        "metric": "inner_product_on_l2_normalized_embeddings",
        "files": [index_path.name, metadata_path.name],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved index artifacts to {args.output_dir}")
   

if __name__ == "__main__":
    main()
