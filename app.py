import streamlit as st
from streamlit.components.v1 import html
from graph import app

st.title("CRAG - Corrective RAG")
st.caption("Responde preguntas sobre agentes LLM. Si no sabe, busca en internet.")

question = st.text_input("Haz una pregunta:")

if st.button("Preguntar"):
    with st.spinner("Pensando..."):
        result = app.invoke({"question": question})

    st.write(result["generation"])
    st.divider()

    path = result.get("path", [])
    used_web = "web_search" in path

    nodes = {
        "retrieve": (340, 80),
        "grade_documents": (340, 180),
        "transform_query": (520, 310),
        "web_search": (520, 410),
        "generate": (340, 510),
    }

    def node_color(name):
        if name not in path:
            return "#e0e0e0"
        if name in ("web_search", "transform_query"):
            return "#5DCAA5"
        if name == "generate":
            return "#F0997B"
        return "#AFA9EC"

    svg_nodes = ""
    for name, (x, y) in nodes.items():
        color = node_color(name)
        svg_nodes += f'<rect x="{x-90}" y="{y-22}" width="180" height="44" rx="8" fill="{color}" stroke="#999" stroke-width="0.5"/>'
        svg_nodes += f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="13" font-family="sans-serif" fill="#333">{name}</text>'

    edges = [
        (340, 102, 340, 158),
    ]

    if used_web:
        edges += [
            (430, 202, 520, 288),
            (520, 332, 520, 388),
            (475, 432, 340, 488),
        ]
    else:
        edges += [
            (340, 202, 340, 488),
        ]

    svg_edges = ""
    for x1, y1, x2, y2 in edges:
        svg_edges += f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#666" stroke-width="1.5" marker-end="url(#arrow)"/>'

    svg = f"""
    <svg width="680" height="580" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M2 1L8 5L2 9" fill="none" stroke="#666" stroke-width="1.5"/>
        </marker>
      </defs>
      {svg_edges}
      {svg_nodes}
    </svg>
    """

    html(svg, height=600)

    if used_web:
        st.warning("El sistema fue a buscar en internet porque los documentos no eran suficientes.")
    else:
        st.success("El sistema respondió con los documentos del vector store.")