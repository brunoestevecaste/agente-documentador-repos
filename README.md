# Generador Autonomo de Documentacion Tecnica

Aplicacion `Streamlit` con un agente en `LangGraph` que:

1. Explora archivos `.py` y `.js` del repositorio.
2. Ejecuta snippets automaticos de funciones Python y JavaScript sin argumentos (cuando es posible).
3. Genera documentacion tecnica en Markdown con Gemini.

## Requisitos

- Python 3.10+
- Google API Key (Gemini)
- Acceso al repositorio de GitHub (publico o privado con token)

## Instalacion

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecucion

```bash
streamlit run app.py
```

## Flujo del agente

- `preflight`: valida el repo, detecta stack y define estrategia de analisis.
- `static_quality` (condicional): usa `radon` para complejidad y mantenibilidad en Python.
- `explore_code`: resume modulos, clases y funciones priorizando archivos clave.
- `execute_snippets`: ejecuta snippets Python/JavaScript sin argumentos con presupuesto dinamico.
- `write_docs`: redacta un primer borrador de documentacion tecnica.
- `doc_reviewer`: revisa y mejora el borrador con checklist de calidad.

## Entrada del usuario en la UI

- Google API Key
- URL del repositorio GitHub
- Rama (por defecto `main`)
- GitHub token (opcional, para repos privados)
- Modelo Gemini (por defecto `gemini-2.5-flash`)

## Nota de seguridad

El ejecutor de snippets **ejecuta codigo del repositorio** en subprocess con timeout.
Usalo solo con repositorios de confianza.

No subas secretos a GitHub. Este proyecto ignora `.venv`, `.env` y `.streamlit/secrets.toml` via `.gitignore`.
