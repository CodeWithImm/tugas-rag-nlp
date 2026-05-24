import sys
import io
import uuid
import time
import app  # Import app.py functions and state directly

# Force UTF-8 output encoding for Windows compatibility
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

PDF_PATH = "rag_exploration_guide.pdf"
QUERY_TEXT = "Sebutkan 3 manfaat utama RAG berdasarkan dokumen!"

def run_local_experiment(name, chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b"):
    print(f"\n🚀 Running Experiment: {name}")
    print(f"   Config: ChunkSize={chunk_size}, TopK={top_k}, TopM={top_m}, Reranker={use_reranker}, Temp={temp}, Model={model}")
    
    # 1. Update app.py global configurations in-memory
    app.CHUNK_SIZE = chunk_size
    app.TOP_K_INITIAL = top_k
    app.FINAL_TOP_M = top_m
    app.USE_RERANKER = use_reranker
    app.TEMPERATURE = temp
    app.GROQ_MODEL = model
    
    # 2. Clear previous in-memory knowledge store
    app.DOCS.clear()
    
    # 3. Simulate PDF ingestion manually using app.py utilities
    t0_ingest = time.time()
    try:
        with open(PDF_PATH, "rb") as f:
            raw = f.read()
        txt = app.extract_pdf_text(raw)
        chunks = app.chunk_text(txt, chunk_size=chunk_size)
        chunks_all = [{"text": ch, "meta": {"source": PDF_PATH}} for ch in chunks]
        
        if chunks_all:
            embs = app.embed_texts([c["text"] for c in chunks_all])
            for c, e in zip(chunks_all, embs):
                app.DOCS.append({"id": str(uuid.uuid4()), "text": c["text"], "meta": c["meta"], "embedding": e})
        
        ingest_latency = round((time.time() - t0_ingest) * 1000, 1)
        num_chunks = len(chunks_all)
        print(f"   [Ingest] Ingested chunks: {num_chunks}, Latency: {ingest_latency} ms")
    except Exception as e:
        print(f"   [Ingest Error] {e}")
        return None
        
    # 4. Run RAG chat query synchronously
    try:
        t0_chat = time.time()
        # Call the chat endpoint function directly!
        chat_req = app.ChatRequest(query=QUERY_TEXT)
        chat_res = app.chat(chat_req)
        chat_latency = round((time.time() - t0_chat) * 1000, 1)
        
        answer = chat_res.get("answer", "NO ANSWER")
        metrics = chat_res.get("metrics", {})
        contexts = chat_res.get("contexts", [])
        
        print(f"   [Query] Total Latency: {chat_latency} ms, Retrieval: {metrics.get('retrieval_ms')} ms, Gen: {metrics.get('generation_ms')} ms")
        print(f"   [Answer Snippet] {answer.strip().replace('\n', ' ')[:140]}...")
        best_score = contexts[0].get("score") if contexts else "N/A"
        print(f"   [Best Context Score] {best_score}")
        
        return {
            "name": name,
            "metrics": metrics,
            "answer": answer,
            "contexts": contexts,
            "total_latency": chat_latency,
            "ingested_chunks": num_chunks,
            "best_score": best_score
        }
    except Exception as e:
        print(f"   [Query Error] {e}")
        return None

def main():
    # Make sure embedding models are pre-loaded
    print("Initializing models...")
    app.get_embedder()
    if app.USE_RERANKER:
        app.get_reranker()
        
    results = []
    
    # 1. Baseline (Default)
    res = run_local_experiment("Baseline (Default)", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 2. Chunk Size = 100 (Small)
    res = run_local_experiment("Chunk Size 100", chunk_size=100, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 3. Chunk Size = 1000 (Large)
    res = run_local_experiment("Chunk Size 1000", chunk_size=1000, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 4. Top K Initial = 5 (Small)
    res = run_local_experiment("Top K Initial 5", chunk_size=300, top_k=5, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 5. Top K Initial = 50 (Large)
    res = run_local_experiment("Top K Initial 50", chunk_size=300, top_k=50, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 6. Final Top M = 2 (Few)
    res = run_local_experiment("Final Top M 2", chunk_size=300, top_k=20, top_m=2, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 7. Final Top M = 10 (Many)
    res = run_local_experiment("Final Top M 10", chunk_size=300, top_k=20, top_m=10, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 8. Use Reranker = False (Disabled)
    res = run_local_experiment("Reranker Disabled", chunk_size=300, top_k=20, top_m=5, use_reranker=False, temp=0.2, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 9. Temperature = 0.9 (High Creativity)
    res = run_local_experiment("High Temperature 0.9", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.9, model="openai/gpt-oss-120b")
    if res: results.append(res)
    
    # 10. Model = llama-3.1-8b-instant
    res = run_local_experiment("Model Llama 3.1 8B", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="llama-3.1-8b-instant")
    if res: results.append(res)
    
    # 11. Model = llama-3.3-70b-versatile
    res = run_local_experiment("Model Llama 3.3 70B", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="llama-3.3-70b-versatile")
    if res: results.append(res)
    
    # Print comparison report
    print("\n" + "="*80)
    print("                      SUMMARY OF RAG LOCAL SYNC EXPERIMENT RESULTS")
    print("="*80)
    print(f"{'Experiment Name':<25} | {'Chunks':<6} | {'Retr. (ms)':<10} | {'Gen. (ms)':<10} | {'Best Score':<10}")
    print("-"*80)
    for r in results:
        name = r["name"]
        chunks = r["ingested_chunks"]
        retr = r["metrics"].get("retrieval_ms", 0)
        gen = r["metrics"].get("generation_ms", 0)
        best_score = r["best_score"]
        if isinstance(best_score, float):
            best_score = f"{best_score:.4f}"
        print(f"{name:<25} | {chunks:<6} | {retr:<10} | {gen:<10} | {best_score:<10}")
    print("="*80)

if __name__ == "__main__":
    main()
