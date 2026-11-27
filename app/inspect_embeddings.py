import faiss
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

# 1. Load the raw FAISS index directly from your local folder
index_path = "faiss_index"
raw_faiss = faiss.read_index(f"{index_path}/index.faiss")

print("\n" + "=" * 60)
print("             FAISS VECTOR STORE INSPECTION")
print("=" * 60)
print(f"Total Chunks / Vectors Indexed: {raw_faiss.ntotal}")
print(f"Embedding Dimensions:          {raw_faiss.d} floats per vector")
print("=" * 60)

# 2. Load the LangChain wrapper to inspect the text mapped to vectors
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = FAISS.load_local(
    index_path, embeddings, allow_dangerous_deserialization=True
)

docstore = db.docstore._dict
index_to_docstore_id = db.index_to_docstore_id

for i in range(min(2, raw_faiss.ntotal)):
  doc_id = index_to_docstore_id[i]
  doc = docstore[doc_id]
  vector = raw_faiss.reconstruct(i)

  print(f"\n[ CHUNK #{i+1} METADATA & TEXT ]")
  print(f"Source Document : {doc.metadata.get('source', 'N/A')}")
  print(f"Text Snippet    : {doc.page_content[:140].strip()}...")
  print(f"\n[ HIGH-DIMENSIONAL EMBEDDING VECTOR (Length: {len(vector)}) ]")
  print(
      f"First 10 values : {list(map(lambda x: round(float(x), 5), vector[:10]))}"
  )
  print(f"Last 5 values   : {list(map(lambda x: round(float(x), 5), vector[-5:]))}")
  print("-" * 60)