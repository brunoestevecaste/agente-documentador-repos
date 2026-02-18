import pandas as pd
import streamlit as st

from documentation_agent import run_documentation_agent


st.set_page_config(
    page_title="Generador Autonomo de Documentacion Tecnica",
    page_icon="DOC",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Marcellus&family=Rubik:wght@500;700;800&family=Wallpoet&display=swap');

    :root {
        --brand-navy: #082438;
        --brand-gold: #ecc178;
        --brand-navy-soft: #0f334d;
        --brand-border: rgba(236, 193, 120, 0.45);
    }

    .stApp {
        background: linear-gradient(165deg, var(--brand-navy) 0%, var(--brand-navy-soft) 60%, var(--brand-navy) 100%);
        color: var(--brand-gold);
        font-family: "Marcellus", serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    h1 {
        color: var(--brand-gold) !important;
        font-family: "Rubik", sans-serif !important;
        font-weight: 800 !important;
        letter-spacing: 0.01em;
    }

    h2, h3, .stCaption, [data-testid="stExpander"] summary, label {
        color: var(--brand-gold) !important;
        font-family: "Wallpoet", cursive !important;
        letter-spacing: 0.03em;
    }

    p, li, div, span, input, textarea {
        font-family: "Marcellus", serif !important;
    }

    [data-testid="stForm"] {
        background: rgba(8, 36, 56, 0.55);
        border: 1px solid var(--brand-border);
        border-radius: 14px;
        padding: 1rem;
    }

    div[data-baseweb="input"] > div {
        background: rgba(236, 193, 120, 0.1);
        border: 1px solid var(--brand-border);
    }

    div[data-baseweb="input"] input {
        color: var(--brand-gold) !important;
    }

    .stButton > button, .stDownloadButton > button {
        background: var(--brand-gold);
        color: var(--brand-navy);
        border: 1px solid var(--brand-gold);
        border-radius: 10px;
        font-family: "Rubik", sans-serif !important;
        font-weight: 700;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: transparent;
        color: var(--brand-gold);
        border: 1px solid var(--brand-gold);
    }

    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
        color: var(--brand-gold) !important;
        font-family: "Rubik", sans-serif !important;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--brand-border);
        border-radius: 10px;
        background: rgba(8, 36, 56, 0.5);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Generador Autonomo de Documentacion Tecnica")
st.caption("Agente con LangGraph: explorador de codigo + ejecutor de snippets + escritor de docs.")

with st.form("doc-agent-form"):
    google_api_key = st.text_input("Google API Key", type="password")
    repo_url = st.text_input(
        "URL del repositorio de GitHub",
        placeholder="https://github.com/usuario/repositorio",
    )
    branch = st.text_input("Rama", value="main")
    github_token = st.text_input(
        "GitHub Token (opcional, para repos privados)",
        type="password",
    )
    model_name = st.text_input("Modelo Gemini", value="gemini-2.5-flash")
    submitted = st.form_submit_button("Generar documentacion")

if submitted:
    if not google_api_key.strip():
        st.error("Debes introducir una Google API Key.")
    elif not repo_url.strip():
        st.error("Debes introducir la URL del repositorio de GitHub.")
    else:
        with st.spinner("Clonando repositorio, analizando codigo y generando documentacion..."):
            result = run_documentation_agent(
                repo_url=repo_url.strip(),
                google_api_key=google_api_key.strip(),
                branch=branch.strip(),
                github_token=github_token.strip() or None,
                model_name=model_name.strip(),
            )

        errors = result.get("errors", [])
        documentation = result.get("documentation", "")
        file_summaries = result.get("file_summaries", [])
        snippet_results = result.get("snippet_results", [])
        preflight_report = result.get("preflight_report", {})
        quality_metrics = result.get("quality_metrics", {})

        col1, col2, col3 = st.columns(3)
        col1.metric("Archivos analizados", len(file_summaries))
        col2.metric("Snippets ejecutados", len(snippet_results))
        col3.metric("Errores/advertencias", len(errors))

        if errors:
            st.warning("Se detectaron incidencias durante la ejecucion.")
            for error in errors:
                st.write(f"- {error}")

        if documentation:
            st.subheader("Documentacion generada")
            st.markdown(documentation)
            st.download_button(
                label="Descargar Markdown",
                data=documentation,
                file_name="DOCUMENTACION_TECNICA.md",
                mime="text/markdown",
            )
        else:
            st.error("No se pudo generar documentacion.")

        with st.expander("Detalles de exploracion"):
            if file_summaries:
                st.dataframe(pd.DataFrame(file_summaries), use_container_width=True)
            else:
                st.info("No hay datos de exploracion.")

        with st.expander("Reporte de preflight"):
            if preflight_report:
                st.json(preflight_report)
            else:
                st.info("No hay datos de preflight.")

        with st.expander("Metricas de calidad estatica"):
            if quality_metrics:
                st.json(quality_metrics)
            else:
                st.info("No hay metricas de calidad.")

        with st.expander("Resultados de snippets"):
            if snippet_results:
                st.dataframe(pd.DataFrame(snippet_results), use_container_width=True)
            else:
                st.info("No hay resultados de ejecucion.")
