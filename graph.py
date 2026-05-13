from typing import List
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document
from langgraph.graph import END, StateGraph
from dotenv import load_dotenv
from ingest import retriever

load_dotenv()

class GraphState(TypedDict):
    question: str
    documents: List[str]
    generation: str

llm = ChatOllama(model="llama3.2", temperature=0)

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' o 'no'")

structured_llm_grader = llm.with_structured_output(GradeDocuments)

grade_prompt = ChatPromptTemplate.from_messages([
    ("system", """Eres un evaluador que decide si un documento es relevante para una pregunta.
Si el documento contiene palabras clave relacionadas con la pregunta, márcalo como relevante.
Responde con 'yes' o 'no'."""),
    ("human", "Documento: {document}\n\nPregunta: {question}"),
])

retrieval_grader = grade_prompt | structured_llm_grader

generate_prompt = ChatPromptTemplate.from_messages([
    ("system", """Eres un asistente que responde preguntas basándose en el contexto proporcionado.
Si no sabes la respuesta, di que no lo sabes."""),
    ("human", "Contexto: {documents}\n\nPregunta: {question}"),
])

rag_chain = generate_prompt | llm | StrOutputParser()

re_write_prompt = ChatPromptTemplate.from_messages([
    ("system", "Reescribe la pregunta para optimizarla para búsqueda web. Devuelve solo la pregunta reescrita."),
    ("human", "Pregunta original: {question}"),
])

question_rewriter = re_write_prompt | llm | StrOutputParser()

web_search_tool = TavilySearchResults(k=3)

def retrieve(state):
    print("--- NODO: RETRIEVE ---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question, "path": ["retrieve"]}

def grade_documents(state):
    print("--- NODO: GRADE DOCUMENTS ---")
    question = state["question"]
    documents = state["documents"]
    path = state.get("path", [])
    filtered_docs = []
    for doc in documents:
        score = retrieval_grader.invoke({"question": question, "document": doc.page_content})
        if score.binary_score.lower() == "yes":
            print("--- DOC RELEVANTE ---")
            filtered_docs.append(doc)
        else:
            print("--- DOC DESCARTADO ---")
    return {"documents": filtered_docs, "question": question, "path": path + ["grade_documents"]}

def generate(state):
    print("--- NODO: GENERATE ---")
    question = state["question"]
    documents = state["documents"]
    path = state.get("path", [])
    generation = rag_chain.invoke({"documents": documents, "question": question})
    return {"documents": documents, "question": question, "generation": generation, "path": path + ["generate"]}

def transform_query(state):
    print("--- NODO: TRANSFORM QUERY ---")
    question = state["question"]
    documents = state["documents"]
    path = state.get("path", [])
    better_question = question_rewriter.invoke({"question": question})
    print(f"--- PREGUNTA REESCRITA: {better_question} ---")
    return {"documents": documents, "question": better_question, "path": path + ["transform_query"]}

def web_search(state):
    print("--- NODO: WEB SEARCH ---")
    question = state["question"]
    path = state.get("path", [])
    docs = web_search_tool.invoke({"query": question})
    web_results = "\n".join([d["content"] for d in docs])
    web_doc = Document(page_content=web_results)
    return {"documents": [web_doc], "question": question, "path": path + ["web_search"]}

def decide_to_generate(state):
    if not state["documents"]:
        return "transform_query"
    return "generate"

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)
workflow.add_node("web_search", web_search)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate"},
)
workflow.add_edge("transform_query", "web_search")
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()