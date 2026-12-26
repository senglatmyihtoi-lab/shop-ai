import chromadb
from ollama import chat, embed

def get_vector(text):
    return embed(model="nomic-embed-text", input=text).embeddings[0]

# Read the file: one line = one chunk
with open("shop.txt", encoding="utf-8") as f:
    chunks = [line.strip() for line in f if line.strip()]

client = chromadb.PersistentClient(path="db")
collection = client.get_or_create_collection("shop")

# Remove old data, then save the new data
old_ids = collection.get()["ids"]
if old_ids:
    collection.delete(ids=old_ids)

collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=[get_vector(c) for c in chunks],
)

while True:
    question = input("You: ")
    if question == "exit":
        break

    result = collection.query(query_embeddings=[get_vector(question)], n_results=2)
    info = "\n".join(result["documents"][0])
    print("Found:", info)

    prompt = f"Information:\n{info}\n\nUsing the information above, answer this question: {question}"
    response = chat(model="llama3.2:1b", messages=[{"role": "user", "content": prompt}])
    print("AI:", response.message.content)
