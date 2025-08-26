import google.generativeai as gem
from langchain.prompts import ChatPromptTemplate

SYSTEM_PROMPT = "You are a helpful assistant. Answer only from the provided context."

def make_chain(vs):
    gem.configure()
    model = gem.GenerativeModel("gemini-1.5-pro")

    def run(question):
        retrieved_docs = vs.similarity_search(question, k=3)
        context = "\n\n".join([d.page_content for d in retrieved_docs])
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "Context:\n{context}\n\nQuestion: {question}")
        ])
        formatted = prompt.format(context=context, question=question)
        resp = model.generate_content(formatted)
        answer = resp.text
        sources = [d.metadata.get("source", "") for d in retrieved_docs]
        return {"answer": answer, "sources": sources}

    return run
