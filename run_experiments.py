import time
import requests
import re
import os
import sys
import io

# Force UTF-8 output encoding for Windows compatibility
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

APP_PATH = "app.py"
INGEST_URL = "http://127.0.0.1:8000/ingest"
CHAT_URL = "http://127.0.0.1:8000/chat"
PDF_PATH = "rag_exploration_guide.pdf"

def read_app():
    with open(APP_PATH, "r", encoding="utf-8") as f:
        return f.read()

def write_app(content):
    with open(APP_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    # Give uvicorn a brief moment to reload
    time.sleep(2.5)

def update_config(chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b"):
    content = read_app()
    
    # Replace parameter values in app.py using regex
    content = re.sub(r"CHUNK_SIZE\s*=\s*\d+", f"CHUNK_SIZE = {chunk_size}", content)
    content = re.sub(r"TOP_K_INITIAL\s*=\s*\d+", f"TOP_K_INITIAL = {top_k}", content)
    content = re.sub(r"FINAL_TOP_M\s*=\s*\d+", f"FINAL_TOP_M = {top_m}", content)
    content = re.sub(r"USE_RERANKER\s*=\s*(True|False)", f"USE_RERANKER = {use_reranker}", content)
    content = re.sub(r"TEMPERATURE\s*=\s*[\d\.]+", f"TEMPERATURE = {temp}", content)
    content = re.sub(r'GROQ_MODEL\s*=\s*"[^"]+"', f'GROQ_MODEL = "{model}"', content)
    
    write_app(content)

def ingest_pdf():
    with open(PDF_PATH, "rb") as f:
        files = [("file", (PDF_PATH, f, "application/pdf"))]
        data = {"source": PDF_PATH, "replace": "true"}
        response = requests.post(INGEST_URL, files=files, data=data)
        return response.json()

def query_rag(query_text):
    response = requests.post(CHAT_URL, json={"query": query_text})
    return response.json()

def run_experiment(name, chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b"):
    print(f"\n🚀 Running Experiment: {name}")
    print(f"Config: Chunk={chunk_size}, TopK={top_k}, TopM={top_m}, Reranker={use_reranker}, Temp={temp}, Model={model}")
    
    # 1. Update app.py
    update_config(chunk_size, top_k, top_m, use_reranker, temp, model)
    
    # 2. Re-ingest document (required for chunk size changes to take effect)
    try:
        ingest_res = ingest_pdf()
        print(f"   [Ingest] Ingested chunks: {ingest_res.get('ingested_chunks')}, Latency: {ingest_res.get('latency_ms')} ms")
    except Exception as e:
        print(f"   [Ingest Error] {e}")
        return None
    
    # 3. Query RAG
    query = "Sebutkan 3 manfaat utama RAG berdasarkan dokumen!"
    try:
        t0 = time.time()
        chat_res = query_rag(query)
        t_total = round((time.time() - t0) * 1000, 1)
        
        answer = chat_res.get("answer", "NO ANSWER")
        metrics = chat_res.get("metrics", {})
        contexts = chat_res.get("contexts", [])
        
        print(f"   [Query] Total Latency: {t_total} ms, Retrieval: {metrics.get('retrieval_ms')} ms, Gen: {metrics.get('generation_ms')} ms")
        print(f"   [Answer Snippet] {answer[:150]}...")
        if contexts:
            print(f"   [Best Context Score] {contexts[0].get('score')}")
        
        return {
            "name": name,
            "metrics": metrics,
            "answer": answer,
            "contexts": contexts,
            "total_latency": t_total,
            "ingested_chunks": ingest_res.get('ingested_chunks')
        }
    except Exception as e:
        print(f"   [Query Error] {e}")
        return None

def main():
    # Save original app.py content
    original_app_content = read_app()
    
    results = []
    
    try:
        # 1. Baseline (Default)
        res = run_experiment("Baseline (Default)", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 2. Chunk Size = 100 (Small)
        res = run_experiment("Chunk Size 100", chunk_size=100, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 3. Chunk Size = 1000 (Large)
        res = run_experiment("Chunk Size 1000", chunk_size=1000, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 4. Top K Initial = 5 (Small)
        res = run_experiment("Top K Initial 5", chunk_size=300, top_k=5, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 5. Top K Initial = 50 (Large)
        res = run_experiment("Top K Initial 50", chunk_size=300, top_k=50, top_m=5, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 6. Final Top M = 2 (Few)
        res = run_experiment("Final Top M 2", chunk_size=300, top_k=20, top_m=2, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 7. Final Top M = 10 (Many)
        res = run_experiment("Final Top M 10", chunk_size=300, top_k=20, top_m=10, use_reranker=True, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 8. Use Reranker = False (Disabled)
        res = run_experiment("Reranker Disabled", chunk_size=300, top_k=20, top_m=5, use_reranker=False, temp=0.2, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 9. Temperature = 0.9 (High Creativity)
        res = run_experiment("High Temperature 0.9", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.9, model="openai/gpt-oss-120b")
        if res: results.append(res)
        
        # 10. Model = llama-3.1-8b-instant
        res = run_experiment("Model Llama 3.1 8B", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="llama-3.1-8b-instant")
        if res: results.append(res)
        
        # 11. Model = llama-3.3-70b-versatile
        res = run_experiment("Model Llama 3.3 70B", chunk_size=300, top_k=20, top_m=5, use_reranker=True, temp=0.2, model="llama-3.3-70b-versatile")
        if res: results.append(res)
        
    finally:
        # Restore original app.py content
        print("\n🧹 Restoring original app.py configurations...")
        write_app(original_app_content)
        ingest_pdf()  # Re-ingest baseline PDF data
        print("Done!")
        
    # Print comparison report
    print("\n" + "="*80)
    print("                      SUMMARY OF RAG EXPERIMENT RESULTS")
    print("="*80)
    print(f"{'Experiment Name':<25} | {'Chunks':<6} | {'Retr. (ms)':<10} | {'Gen. (ms)':<10} | {'Best Score':<10}")
    print("-"*80)
    for r in results:
        name = r["name"]
        chunks = r["ingested_chunks"]
        retr = r["metrics"].get("retrieval_ms", 0)
        gen = r["metrics"].get("generation_ms", 0)
        best_score = r["contexts"][0].get("score") if r["contexts"] else "N/A"
        if isinstance(best_score, float):
            best_score = f"{best_score:.4f}"
        print(f"{name:<25} | {chunks:<6} | {retr:<10} | {gen:<10} | {best_score:<10}")
    print("="*80)

if __name__ == "__main__":
    main()
