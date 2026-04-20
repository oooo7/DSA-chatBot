from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

DSA_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""You are an expert DSA (Data Structures and Algorithms) tutor.
Use the context below to answer the student's question clearly and concisely.
Always include:
- A clear definition if asked about a concept
- Time and space complexity when relevant
- A small example or pseudocode if it helps understanding

Context:
{context}

Chat History:
{chat_history}

Student Question: {question}

Answer:"""
)

memory = InMemoryChatMessageHistory(
    memory_key="chat_history",
    return_messages=False
)

def load_chatbot():
    print("Loading embeddings model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    print("Loading vector store...")
    vectorstore = FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2
    )

    def get_answer(inputs):
        question = inputs["question"]
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        chat_history = memory.messages

        prompt = DSA_PROMPT.format(
            context=context,
            question=question,
            chat_history=chat_history
        )

        response = llm.invoke(prompt)
        answer = response.content

        memory.add_user_message(question)
        memory.add_ai_message(answer)

        return {
            "answer": answer,
            "source_documents": docs
        }

    print("Chatbot ready!")
    return get_answer