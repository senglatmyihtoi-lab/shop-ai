from ollama import chat, embed

docs = [
    "Our shop opens at 9 AM and closes at 6 PM.",
    "The shop is closed every Sunday.",
    "Delivery costs 3000 kyats inside Yangon.",
]

def get_vector(text):
    return embed(model="nomic-embed-text", input=text).embeddings[0]

def similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    size_a = sum(x * x for x in a) ** 0.5
    size_b = sum(y * y for y in b) ** 0.5
    return dot / (size_a * size_b)

doc_vectors = [get_vector(d) for d in docs]

while True:
    question = input("You: ")
    if question == "exit":
        break

    q = get_vector(question)
    scores = [similarity(q, v) for v in doc_vectors]
    best = docs[scores.index(max(scores))]
    print("Found:", best)

    prompt = f"Answer using only this information.\nInformation: {best}\nQuestion: {question}"
    response = chat(model="llama3.2:1b", messages=[{"role": "user", "content": prompt}])
    print("AI:", response.message.content)
