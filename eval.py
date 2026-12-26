import chromadb
from ollama import chat, embed

collection = chromadb.PersistentClient(path="db").get_collection("shop")

tests = [
    ("When does the shop open?", "9"),
    ("How much is delivery?", "3000"),
    ("What payment methods do you accept?", "cash"),
]

score = 0
for question, expected in tests:
    q = embed(model="nomic-embed-text", input=question).embeddings[0]
    info = "\n".join(collection.query(query_embeddings=[q], n_results=2)["documents"][0])
    prompt = f"Information:\n{info}\n\nUsing the information above, answer this question: {question}"
    answer = chat(model="llama3.2:1b", messages=[{"role": "user", "content": prompt}]).message.content

    found = expected in info
    correct = expected.lower() in answer.lower()
    score += correct
    print(question, "| retrieval:", found, "| answer:", correct)
    print("  AI:", answer)

print("Score:", score, "/", len(tests))
