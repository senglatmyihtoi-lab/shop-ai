import json, time
import chromadb
from ollama import chat, embed

collection = chromadb.PersistentClient(path="db").get_collection("shop")

while True:
    question = input("You: ")
    if question == "exit":
        break

    start = time.time()
    q = embed(model="nomic-embed-text", input=question).embeddings[0]
    info = "\n".join(collection.query(query_embeddings=[q], n_results=2)["documents"][0])
    prompt = f"Information:\n{info}\n\nUsing the information above, answer this question: {question}"
    response = chat(model="llama3.2:3b", messages=[{"role": "user", "content": prompt}])
    seconds = round(time.time() - start, 2)
    answer = response.message.content

    print("AI:", answer)
    print("Time:", seconds, "s | Tokens in:", response.prompt_eval_count, "| out:", response.eval_count)

    feedback = input("Good answer? (y/n): ")

    log = {"question": question, "found": info, "answer": answer,
           "seconds": seconds, "good": feedback == "y"}
    with open("log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")
