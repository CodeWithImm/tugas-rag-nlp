import requests
import sys
import io

# Force UTF-8 output encoding for Windows compatibility
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

url = "http://127.0.0.1:8000/chat"
query = sys.argv[1] if len(sys.argv) > 1 else "Apa definisi RAG?"

response = requests.post(url, json={"query": query})
if response.status_code != 200:
    print("Error:", response.status_code, response.text)
    sys.exit(1)

data = response.json()
print("=" * 60)
print(f"QUERY: {query}")
print("=" * 60)
print("ANSWER:")
print(data.get("answer"))
print("-" * 60)
print("METRICS:")
print(f"Retrieval latency : {data.get('metrics', {}).get('retrieval_ms')} ms")
print(f"Generation latency: {data.get('metrics', {}).get('generation_ms')} ms")
print("-" * 60)
print("CONTEXTS RETRIEVED:")
for i, c in enumerate(data.get("contexts", []), 1):
    print(f"[{i}] [Score: {c.get('score')}] Source: {c.get('meta', {}).get('source')}")
    print(f"    Text: {c.get('text')[:200]}...")
print("=" * 60)
