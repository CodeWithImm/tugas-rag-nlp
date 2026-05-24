import requests

url = "http://127.0.0.1:8000/ingest"
file_path = "rag_exploration_guide.pdf"

with open(file_path, "rb") as f:
    files = [("file", (file_path, f, "application/pdf"))]
    data = {
        "source": "rag_exploration_guide.pdf",
        "replace": "true"  # Clear old database
    }
    response = requests.post(url, files=files, data=data)
    print("Ingest status code:", response.status_code)
    print("Ingest response:", response.json())
