# CRAG - Corrective Retrieval-Augmented Generation

Sistema de preguntas y respuestas que integra recuperación de documentos con búsqueda web adaptativa. Evalúa la relevancia de documentos locales y, si son insuficientes, reformula la pregunta y busca en internet.

## Arquitectura

El sistema implementa un grafo de flujo (LanggGraph) con lógica condicional:

```
retrieve → grade_documents → [generate | transform_query → web_search → generate]
```

- **retrieve**: Obtiene k documentos del vector store
- **grade_documents**: Evalúa relevancia usando LLM estructurado
- **decide_to_generate**: Condicional - si hay docs relevantes, genera; sino, transforma query
- **transform_query**: Reescribe la pregunta para optimizar búsqueda web
- **web_search**: Consulta Tavily Search API
- **generate**: Produce respuesta basada en contexto

## Stack técnico

- **LLM**: Llama 3.2 (Ollama)
- **Orquestación**: LangChain + LanggGraph
- **Vector Store**: SKLearnVectorStore con OllamaEmbeddings
- **Búsqueda**: Tavily Search API
- **UI**: Streamlit
- **Ingesta**: WebBaseLoader + RecursiveCharacterTextSplitter

## Instalación

```bash
python -m venv crag-env
source crag-env/bin/activate
pip install -r requirements.txt

# Descargar modelo
ollama pull llama3.2
```

## Configuración

```bash
# .env
TAVILY_API_KEY=your_key
```

## Uso

```bash
# Interfaz web
streamlit run app.py

# CLI
python main.py
```

## Estructura

- `app.py`: Interfaz Streamlit con visualización del flujo (SVG dinámico)
- `graph.py`: Definición del grafo y nodos
- `ingest.py`: Pipeline de ingesta de documentos y vector store
- `main.py`: Entrada CLI

## Flujo de ingesta

1. WebBaseLoader carga URLs
2. RecursiveCharacterTextSplitter divide en chunks (500 tokens, overlap 100)
3. OllamaEmbeddings genera representaciones vectoriales
4. SKLearnVectorStore indexa los documentos

## Decisiones técnicas

- **Modelos locales**: Ollama permite ejecutar Llama 3.2 sin dependencias cloud
- **SKLearnVectorStore**: Almacenamiento vectorial simple en memoria (mejora futura: persistencia en disco)
- **Evaluación estructurada**: GradeDocuments usa output estructurado (Pydantic) para garantizar formato binario
- **Reescritura de queries**: Question Rewriter optimiza preguntas ambiguas para web search

## Requisitos

- Python 3.10+
- Ollama con Llama 3.2
- TAVILY_API_KEY

## Licencia

MIT
