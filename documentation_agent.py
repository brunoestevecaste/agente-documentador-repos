from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Optional, TypedDict

from git import Repo
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph


IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "venv",
    "node_modules",
    "dist",
    "build",
}
SOURCE_EXTENSIONS = {".py", ".js"}
TEST_NAME_HINTS = ("test", "tests", "spec")
KEY_FILE_HINTS = (
    "main",
    "app",
    "server",
    "index",
    "api",
    "routes",
    "controller",
    "service",
    "core",
)


class AgentState(TypedDict, total=False):
    repo_url: str
    branch: str
    github_token: Optional[str]
    google_api_key: str
    model_name: str
    local_repo_path: str
    preflight_report: dict[str, Any]
    source_scan_limit: int
    snippet_file_budget: int
    file_summaries: list[dict[str, Any]]
    exploration_notes: str
    snippet_results: list[dict[str, Any]]
    quality_metrics: dict[str, Any]
    documentation_draft: str
    documentation: str
    errors: list[str]


def _inject_token_in_url(repo_url: str, github_token: Optional[str]) -> str:
    if not github_token:
        return repo_url
    if repo_url.startswith("https://"):
        return repo_url.replace("https://", f"https://{github_token}@", 1)
    return repo_url


def _sanitize_error_message(message: str, secrets: list[Optional[str]]) -> str:
    sanitized = message
    for secret in secrets:
        if not secret:
            continue
        sanitized = sanitized.replace(secret, "***")
    sanitized = re.sub(r"https://[^@\s]+@", "https://***@", sanitized)
    return sanitized


def _clone_repository(repo_url: str, branch: str, github_token: Optional[str]) -> str:
    temp_root = tempfile.mkdtemp(prefix="doc-agent-")
    repo_path = Path(temp_root) / "repo"
    clone_url = _inject_token_in_url(repo_url, github_token)
    clone_kwargs: dict[str, Any] = {"depth": 1}
    if branch:
        clone_kwargs["branch"] = branch
    try:
        Repo.clone_from(clone_url, str(repo_path), **clone_kwargs)
    except Exception as exc:
        shutil.rmtree(temp_root, ignore_errors=True)
        safe_error = _sanitize_error_message(str(exc), [github_token])
        raise RuntimeError(f"No se pudo clonar el repositorio: {safe_error}") from exc
    return str(repo_path)


def _list_source_files(repo_path: Path) -> list[Path]:
    source_files: list[Path] = []
    for path in repo_path.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix not in SOURCE_EXTENSIONS:
            continue
        rel_parts = path.relative_to(repo_path).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        source_files.append(path)
    return sorted(source_files)


def _list_repo_files(repo_path: Path) -> list[Path]:
    files: list[Path] = []
    for path in repo_path.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_path).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        files.append(path)
    return files


def _is_test_path(path: Path, repo_root: Path) -> bool:
    rel = str(path.relative_to(repo_root)).lower()
    filename = path.name.lower()
    if any(hint in filename for hint in TEST_NAME_HINTS):
        return True
    return any(f"/{hint}/" in f"/{rel}/" for hint in TEST_NAME_HINTS)


def _score_source_file(path: Path, repo_root: Path) -> int:
    rel = str(path.relative_to(repo_root)).lower()
    filename = path.stem.lower()
    score = 0
    if any(hint in filename for hint in KEY_FILE_HINTS):
        score += 4
    if "/src/" in f"/{rel}/":
        score += 2
    if _is_test_path(path, repo_root):
        score -= 3
    if rel.count("/") <= 2:
        score += 1
    return score


def _prioritize_source_files(source_files: list[Path], repo_root: Path) -> list[Path]:
    return sorted(
        source_files,
        key=lambda path: (
            -_score_source_file(path, repo_root),
            len(str(path.relative_to(repo_root))),
            str(path.relative_to(repo_root)),
        ),
    )


def _load_package_json(repo_root: Path) -> dict[str, Any]:
    package_json = repo_root / "package.json"
    if not package_json.exists():
        return {}
    try:
        return json.loads(package_json.read_text(encoding="utf-8", errors="ignore"))
    except json.JSONDecodeError:
        return {}


def _radon_available() -> bool:
    return importlib.util.find_spec("radon") is not None


def _analyze_python_quality(repo_root: Path, python_files: list[Path]) -> dict[str, Any]:
    from radon.complexity import cc_rank, cc_visit
    from radon.metrics import mi_visit

    high_complexity_blocks: list[dict[str, Any]] = []
    low_mi_files: list[dict[str, Any]] = []
    mi_values: list[float] = []
    parse_errors = 0

    for path in python_files:
        rel_path = str(path.relative_to(repo_root))
        code = _read_text(path, max_chars=50000)
        try:
            blocks = cc_visit(code)
            for block in blocks:
                rank = cc_rank(block.complexity)
                if block.complexity >= 10:
                    high_complexity_blocks.append(
                        {
                            "path": rel_path,
                            "name": block.name,
                            "type": block.__class__.__name__,
                            "line": block.lineno,
                            "complexity": block.complexity,
                            "rank": rank,
                        }
                    )
            mi_score = float(mi_visit(code, multi=True))
            mi_values.append(mi_score)
            if mi_score < 65:
                low_mi_files.append({"path": rel_path, "mi": round(mi_score, 2)})
        except Exception:
            parse_errors += 1

    high_complexity_blocks.sort(key=lambda item: item["complexity"], reverse=True)
    low_mi_files.sort(key=lambda item: item["mi"])
    avg_mi = round(sum(mi_values) / len(mi_values), 2) if mi_values else None

    return {
        "tool": "radon",
        "enabled": True,
        "python_files_analyzed": len(python_files),
        "avg_mi": avg_mi,
        "high_complexity_blocks": high_complexity_blocks[:30],
        "low_mi_files": low_mi_files[:30],
        "parse_errors": parse_errors,
    }


def _read_text(path: Path, max_chars: int = 12000) -> str:
    content = path.read_text(encoding="utf-8", errors="ignore")
    return content[:max_chars]


def _build_preflight_report(repo_root: Path, branch_requested: str) -> dict[str, Any]:
    all_files = _list_repo_files(repo_root)
    source_files = _list_source_files(repo_root)
    package_meta = _load_package_json(repo_root)
    py_files = [path for path in source_files if path.suffix == ".py"]
    js_files = [path for path in source_files if path.suffix == ".js"]
    tests_detected = any(_is_test_path(path, repo_root) for path in all_files)

    suggested_source_scan_limit = min(400, max(120, len(source_files)))
    suggested_snippet_budget = min(20, max(8, len(source_files) // 12))
    stack = "mixed"
    if py_files and not js_files:
        stack = "python"
    elif js_files and not py_files:
        stack = "javascript"

    report = {
        "requested_branch": branch_requested or "default",
        "source_files_total": len(source_files),
        "python_files": len(py_files),
        "javascript_files": len(js_files),
        "tests_detected": tests_detected,
        "node_available": shutil.which("node") is not None,
        "radon_available": _radon_available(),
        "stack_detected": stack,
        "has_requirements_txt": (repo_root / "requirements.txt").exists(),
        "has_pyproject_toml": (repo_root / "pyproject.toml").exists(),
        "has_package_json": (repo_root / "package.json").exists(),
        "has_package_lock": (repo_root / "package-lock.json").exists(),
        "has_yarn_lock": (repo_root / "yarn.lock").exists(),
        "has_pnpm_lock": (repo_root / "pnpm-lock.yaml").exists(),
        "package_type": package_meta.get("type", "unknown"),
        "suggested_source_scan_limit": suggested_source_scan_limit,
        "suggested_snippet_budget": suggested_snippet_budget,
    }
    return report


def _extract_python_functions(tree: ast.Module) -> list[str]:
    function_names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_names.append(node.name)
    return function_names


def _extract_zero_arg_functions(tree: ast.Module) -> list[str]:
    zero_arg_functions: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        args = node.args
        positional_total = len(args.posonlyargs) + len(args.args)
        positional_required = positional_total - len(args.defaults)
        has_kwonly_required = any(default is None for default in args.kw_defaults)
        if (
            positional_required == 0
            and not has_kwonly_required
            and args.vararg is None
            and args.kwarg is None
        ):
            zero_arg_functions.append(node.name)
    return zero_arg_functions


def _summarize_python_code(code: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"description": "Archivo Python", "functions": [], "probe_functions": []}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        summary["description"] = f"Archivo Python con sintaxis no parseable ({exc.msg})"
        return summary

    classes = [node.name for node in tree.body if isinstance(node, ast.ClassDef)]
    functions = _extract_python_functions(tree)
    probe_functions = _extract_zero_arg_functions(tree)
    module_doc = (ast.get_docstring(tree) or "").splitlines()

    pieces: list[str] = []
    if module_doc:
        pieces.append(f"Docstring: {module_doc[0]}")
    if classes:
        pieces.append(f"Clases: {', '.join(classes[:8])}")
    if functions:
        pieces.append(f"Funciones: {', '.join(functions[:10])}")
    if not pieces:
        pieces.append("Sin simbolos principales detectados.")

    summary["description"] = " | ".join(pieces)
    summary["functions"] = functions
    summary["probe_functions"] = probe_functions
    return summary


def _summarize_js_code(code: str) -> dict[str, Any]:
    classes = re.findall(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)", code)
    functions = re.findall(r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
    arrow_functions = re.findall(
        r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\([^)]*\)\s*=>", code
    )
    probe_functions = _extract_zero_arg_js_functions(code)
    all_functions = list(dict.fromkeys(functions + arrow_functions))
    pieces: list[str] = []
    if classes:
        pieces.append(f"Clases: {', '.join(classes[:8])}")
    if all_functions:
        pieces.append(f"Funciones: {', '.join(all_functions[:10])}")
    if not pieces:
        pieces.append("Sin simbolos principales detectados.")
    return {
        "description": " | ".join(pieces),
        "functions": all_functions,
        "probe_functions": probe_functions,
    }


def _extract_zero_arg_js_functions(code: str) -> list[str]:
    declared = re.findall(r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)", code)
    arrows = re.findall(
        r"\b(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\(\s*\)\s*=>", code
    )
    unique: list[str] = []
    for name in declared + arrows:
        if name.startswith("_"):
            continue
        if name not in unique:
            unique.append(name)
    return unique


def _probe_python_functions(
    repo_root: Path, file_path: Path, function_names: list[str], timeout_seconds: int = 8
) -> list[dict[str, Any]]:
    marker = "__PROBE_JSON__:"
    script = textwrap.dedent(
        """
        import importlib.util
        import json
        import traceback
        import sys

        file_path = sys.argv[1]
        function_names = json.loads(sys.argv[2])
        results = []

        try:
            spec = importlib.util.spec_from_file_location("probe_module", file_path)
            if spec is None or spec.loader is None:
                raise RuntimeError("No se pudo crear loader del modulo")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            results.append({
                "status": "module_error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=2),
            })
            print("__PROBE_JSON__:" + json.dumps(results))
            sys.exit(0)

        for name in function_names:
            fn = getattr(module, name, None)
            if fn is None:
                results.append({"function": name, "status": "not_found"})
                continue
            if not callable(fn):
                results.append({"function": name, "status": "not_callable"})
                continue
            try:
                value = fn()
                results.append({"function": name, "status": "ok", "output": repr(value)})
            except Exception as exc:
                results.append({
                    "function": name,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        print("__PROBE_JSON__:" + json.dumps(results))
        """
    ).strip()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    cmd = [sys.executable, "-c", script, str(file_path), json.dumps(function_names)]
    completed = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=env,
        check=False,
    )
    if completed.returncode != 0:
        return [
            {
                "status": "runner_error",
                "error": completed.stderr.strip() or "Error en ejecucion del proceso de pruebas.",
            }
        ]
    json_payload = ""
    for line in completed.stdout.splitlines()[::-1]:
        if line.startswith(marker):
            json_payload = line[len(marker) :]
            break
    if not json_payload:
        return [
            {
                "status": "decode_error",
                "error": "No se encontro payload JSON del proceso.",
                "raw_output": completed.stdout[:500],
            }
        ]
    try:
        decoded = json.loads(json_payload.strip() or "[]")
    except json.JSONDecodeError:
        return [
            {
                "status": "decode_error",
                "error": "No se pudo interpretar la salida del proceso.",
                "raw_output": json_payload[:500],
            }
        ]
    return decoded if isinstance(decoded, list) else [{"status": "invalid_probe_output"}]


def _probe_js_functions(
    repo_root: Path, file_path: Path, function_names: list[str], timeout_seconds: int = 8
) -> list[dict[str, Any]]:
    if shutil.which("node") is None:
        return [{"status": "runner_error", "error": "Node.js no disponible en el entorno."}]

    marker = "__PROBE_JSON__:"
    script = textwrap.dedent(
        """
        import { pathToFileURL } from "url";
        import { createRequire } from "module";

        const filePath = process.argv[1];
        const functionNames = JSON.parse(process.argv[2]);
        const results = [];
        const require = createRequire(import.meta.url);

        const safeOutput = (value) => {
          if (value === undefined) return "undefined";
          if (value === null) return "null";
          if (typeof value === "string") return value;
          try {
            return JSON.stringify(value);
          } catch {
            return String(value);
          }
        };

        try {
          let moduleRef = null;
          let importError = null;
          try {
            moduleRef = await import(pathToFileURL(filePath).href);
          } catch (err) {
            importError = err;
          }

          if (!moduleRef) {
            try {
              const cjs = require(filePath);
              if (typeof cjs === "function") {
                moduleRef = { default: cjs };
              } else if (cjs && typeof cjs === "object") {
                moduleRef = { ...cjs, default: cjs.default ?? cjs };
              } else {
                moduleRef = { default: cjs };
              }
            } catch (requireErr) {
              results.push({
                status: "module_error",
                error: `${requireErr.name}: ${requireErr.message}`,
                import_error: importError ? `${importError.name}: ${importError.message}` : undefined,
              });
              moduleRef = null;
            }
          }

          if (!moduleRef) {
            console.log("__PROBE_JSON__:" + JSON.stringify(results));
            process.exit(0);
          }

          const defaultObject =
            moduleRef.default && typeof moduleRef.default === "object" ? moduleRef.default : null;

          for (const fnName of functionNames) {
            let fn = moduleRef[fnName];
            if (fn === undefined && defaultObject) {
              fn = defaultObject[fnName];
            }
            if (typeof fn !== "function") {
              results.push({ function: fnName, status: "not_found" });
              continue;
            }
            try {
              const value = await fn();
              results.push({ function: fnName, status: "ok", output: safeOutput(value) });
            } catch (err) {
              results.push({
                function: fnName,
                status: "error",
                error: `${err.name}: ${err.message}`,
              });
            }
          }
        } catch (err) {
          results.push({ status: "module_error", error: `${err.name}: ${err.message}` });
        }

        console.log("__PROBE_JSON__:" + JSON.stringify(results));
        """
    ).strip()

    cmd = [
        "node",
        "--input-type=module",
        "-e",
        script,
        str(file_path),
        json.dumps(function_names),
    ]
    completed = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        return [
            {
                "status": "runner_error",
                "error": completed.stderr.strip() or "Error en ejecucion del proceso JS.",
            }
        ]

    json_payload = ""
    for line in completed.stdout.splitlines()[::-1]:
        if line.startswith(marker):
            json_payload = line[len(marker) :]
            break
    if not json_payload:
        return [
            {
                "status": "decode_error",
                "error": "No se encontro payload JSON del proceso JS.",
                "raw_output": completed.stdout[:500],
            }
        ]
    try:
        decoded = json.loads(json_payload.strip() or "[]")
    except json.JSONDecodeError:
        return [
            {
                "status": "decode_error",
                "error": "No se pudo interpretar la salida del proceso JS.",
                "raw_output": json_payload[:500],
            }
        ]
    return decoded if isinstance(decoded, list) else [{"status": "invalid_probe_output"}]


def _build_exploration_notes(file_summaries: list[dict[str, Any]]) -> str:
    lines = ["Resumen de codigo analizado:"]
    for file_info in file_summaries:
        lines.append(f"- {file_info['path']}: {file_info['summary']}")
    return "\n".join(lines)


def _format_preflight_report(report: dict[str, Any]) -> str:
    if not report:
        return "- Sin datos de preflight."
    lines = [
        f"- Stack detectado: {report.get('stack_detected', 'desconocido')}",
        f"- Archivos fuente: {report.get('source_files_total', 0)}",
        f"- Python: {report.get('python_files', 0)} | JavaScript: {report.get('javascript_files', 0)}",
        f"- Tests detectados: {report.get('tests_detected', False)}",
        f"- Node disponible: {report.get('node_available', False)}",
        f"- Limite analisis recomendado: {report.get('suggested_source_scan_limit', 0)}",
        f"- Presupuesto snippets recomendado: {report.get('suggested_snippet_budget', 0)}",
    ]
    return "\n".join(lines)


def _format_quality_metrics(metrics: dict[str, Any]) -> str:
    if not metrics:
        return "- Sin metricas de calidad."
    if not metrics.get("enabled", False):
        return f"- Analisis de calidad omitido: {metrics.get('reason', 'sin motivo')}"

    high_blocks = metrics.get("high_complexity_blocks", [])
    low_mi = metrics.get("low_mi_files", [])
    lines = [
        "- Tool: radon",
        f"- Python analizados: {metrics.get('python_files_analyzed', 0)}",
        f"- Maintainability Index promedio: {metrics.get('avg_mi', 'n/a')}",
        f"- Bloques complejos detectados: {len(high_blocks)}",
        f"- Archivos con MI bajo: {len(low_mi)}",
    ]
    for block in high_blocks[:8]:
        lines.append(
            f"- Complejidad {block['complexity']} ({block['rank']}): "
            f"{block['path']}::{block['name']} (linea {block['line']})"
        )
    return "\n".join(lines)


def _fallback_documentation(state: AgentState) -> str:
    lines: list[str] = []
    lines.append("# Documentacion tecnica (modo fallback)")
    lines.append("")
    lines.append("## Resumen")
    lines.append(f"- Repositorio: `{state.get('repo_url', '')}`")
    lines.append(f"- Archivos analizados: {len(state.get('file_summaries', []))}")
    lines.append("")
    lines.append("## Preflight")
    lines.append(_format_preflight_report(state.get("preflight_report", {})))
    lines.append("")
    lines.append("## Calidad estatica")
    lines.append(_format_quality_metrics(state.get("quality_metrics", {})))
    lines.append("")
    lines.append("## Estructura detectada")
    for file_info in state.get("file_summaries", []):
        lines.append(f"- `{file_info['path']}`: {file_info['summary']}")
    lines.append("")
    lines.append("## Resultados de pruebas automaticas")
    snippet_results = state.get("snippet_results", [])
    if not snippet_results:
        lines.append("- No se ejecutaron pruebas de snippets.")
    else:
        for result in snippet_results:
            lines.append(
                f"- `{result['file']}` -> `{result.get('function', 'modulo')}`: {result['status']}"
            )
    if state.get("errors"):
        lines.append("")
        lines.append("## Errores y advertencias")
        for error in state["errors"]:
            lines.append(f"- {error}")
    return "\n".join(lines)


def preflight_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    repo_url = state.get("repo_url", "").strip()
    branch = state.get("branch", "").strip()
    github_token = state.get("github_token")
    if not repo_url:
        errors.append("No se recibio URL de repositorio.")
        return {"errors": errors, "preflight_report": {}}

    local_repo_path = state.get("local_repo_path")
    try:
        if not local_repo_path:
            try:
                local_repo_path = _clone_repository(repo_url, branch, github_token)
            except Exception as branch_exc:
                if branch:
                    local_repo_path = _clone_repository(repo_url, "", github_token)
                    errors.append(
                        f"No se pudo usar la rama '{branch}'. Se uso la rama por defecto del repo."
                    )
                    safe_branch_error = _sanitize_error_message(str(branch_exc), [github_token])
                    errors.append(f"Detalle del intento fallido: {safe_branch_error}")
                else:
                    raise

        repo_root = Path(local_repo_path)
        preflight_report = _build_preflight_report(repo_root, branch)
        if preflight_report.get("python_files", 0) > 0 and not preflight_report.get(
            "has_requirements_txt"
        ) and not preflight_report.get("has_pyproject_toml"):
            errors.append("No se detectaron archivos de dependencias Python en el repositorio.")
        if preflight_report.get("javascript_files", 0) > 0 and not preflight_report.get(
            "has_package_json"
        ):
            errors.append("Hay archivos JavaScript pero no se detecto package.json.")
        return {
            "local_repo_path": local_repo_path,
            "preflight_report": preflight_report,
            "source_scan_limit": preflight_report.get("suggested_source_scan_limit", 200),
            "snippet_file_budget": preflight_report.get("suggested_snippet_budget", 8),
            "errors": errors,
        }
    except Exception as exc:
        safe_error = _sanitize_error_message(str(exc), [github_token])
        errors.append(f"Error en preflight: {safe_error}")
        return {"errors": errors, "preflight_report": {}}


def static_quality_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    preflight_report = state.get("preflight_report", {})
    local_repo_path = state.get("local_repo_path")
    if not local_repo_path:
        errors.append("No hay repositorio local para analisis de calidad.")
        return {"quality_metrics": {"enabled": False, "reason": "missing_repo"}, "errors": errors}

    if preflight_report.get("python_files", 0) <= 0:
        return {"quality_metrics": {"enabled": False, "reason": "no_python_files"}, "errors": errors}

    if not preflight_report.get("radon_available", False):
        return {"quality_metrics": {"enabled": False, "reason": "radon_not_available"}, "errors": errors}

    try:
        repo_root = Path(local_repo_path)
        source_scan_limit = int(state.get("source_scan_limit", 200))
        python_files = [p for p in _prioritize_source_files(_list_source_files(repo_root), repo_root) if p.suffix == ".py"]
        selected_files = python_files[:source_scan_limit]
        quality_metrics = _analyze_python_quality(repo_root, selected_files)
        return {"quality_metrics": quality_metrics, "errors": errors}
    except Exception as exc:
        errors.append(f"Error en analisis de calidad estatica: {exc}")
        return {"quality_metrics": {"enabled": False, "reason": "analysis_error"}, "errors": errors}


def route_after_preflight(state: AgentState) -> str:
    preflight_report = state.get("preflight_report", {})
    should_run_quality = (
        preflight_report.get("python_files", 0) > 0
        and preflight_report.get("radon_available", False)
    )
    return "static_quality" if should_run_quality else "explore_code"


def route_after_snippets(state: AgentState) -> str:
    has_summaries = bool(state.get("file_summaries"))
    has_google_key = bool(state.get("google_api_key", "").strip())
    if not has_summaries:
        return "doc_reviewer"
    if not has_google_key:
        return "doc_reviewer"
    return "write_docs"


def explore_code_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    local_repo_path = state.get("local_repo_path")
    if not local_repo_path:
        errors.append("No hay repositorio local disponible para exploracion.")
        return {"errors": errors, "file_summaries": [], "exploration_notes": ""}

    try:
        repo_root = Path(local_repo_path)
        source_files = _prioritize_source_files(_list_source_files(repo_root), repo_root)
        source_scan_limit = int(state.get("source_scan_limit", 200))
        file_summaries: list[dict[str, Any]] = []
        for file_path in source_files[:source_scan_limit]:
            relative_path = str(file_path.relative_to(repo_root))
            code = _read_text(file_path)
            if file_path.suffix == ".py":
                info = _summarize_python_code(code)
            else:
                info = _summarize_js_code(code)
            file_summaries.append(
                {
                    "path": relative_path,
                    "language": file_path.suffix.replace(".", ""),
                    "summary": info["description"],
                    "functions": info["functions"],
                    "probe_functions": info["probe_functions"],
                    "probe_priority": _score_source_file(file_path, repo_root),
                }
            )
        return {
            "local_repo_path": local_repo_path,
            "file_summaries": file_summaries,
            "exploration_notes": _build_exploration_notes(file_summaries),
            "errors": errors,
        }
    except Exception as exc:
        errors.append(str(exc))
        return {"errors": errors, "file_summaries": [], "exploration_notes": ""}


def execute_snippets_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    local_repo_path = state.get("local_repo_path")
    file_summaries = state.get("file_summaries", [])
    if not local_repo_path:
        errors.append("No hay repositorio local para ejecutar snippets.")
        return {"snippet_results": [], "errors": errors}

    repo_root = Path(local_repo_path)
    snippet_results: list[dict[str, Any]] = []
    files_tested = 0
    snippet_file_budget = int(state.get("snippet_file_budget", 8))
    js_warning_added = False
    candidate_files = [
        info
        for info in file_summaries
        if info.get("probe_functions")
        and info.get("language") in {"py", "js"}
    ]
    candidate_files.sort(
        key=lambda info: (
            -int(info.get("probe_priority", 0)),
            -len(info.get("probe_functions", [])),
            info.get("path", ""),
        )
    )

    for file_info in candidate_files:
        probe_functions = file_info.get("probe_functions", [])[:4]
        if not probe_functions:
            continue
        if files_tested >= snippet_file_budget:
            break
        file_path = repo_root / file_info["path"]
        language = file_info.get("language")

        if language == "js" and shutil.which("node") is None:
            if not js_warning_added:
                errors.append("Node.js no esta disponible. Se omiten snippets de JavaScript.")
                js_warning_added = True
            continue

        try:
            if language == "py":
                probe_output = _probe_python_functions(repo_root, file_path, probe_functions)
            elif language == "js":
                probe_output = _probe_js_functions(repo_root, file_path, probe_functions)
            else:
                continue
            for result in probe_output:
                snippet_results.append(
                    {
                        "file": file_info["path"],
                        "function": result.get("function", "module"),
                        "status": result.get("status", "unknown"),
                        "output": result.get("output"),
                        "error": result.get("error"),
                    }
                )
        except subprocess.TimeoutExpired:
            snippet_results.append(
                {
                    "file": file_info["path"],
                    "function": "module",
                    "status": "timeout",
                    "error": "La prueba supero el tiempo maximo.",
                }
            )
        except Exception as exc:
            snippet_results.append(
                {
                    "file": file_info["path"],
                    "function": "module",
                    "status": "error",
                    "error": f"Error al ejecutar pruebas: {exc}",
                }
            )
        files_tested += 1

    if not snippet_results:
        errors.append("No se pudieron ejecutar snippets utiles en los archivos analizados.")

    return {"snippet_results": snippet_results, "errors": errors}


def write_docs_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    google_api_key = state.get("google_api_key", "").strip()
    model_name = state.get("model_name", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    preflight_report = state.get("preflight_report", {})
    quality_metrics = state.get("quality_metrics", {})
    file_summaries = state.get("file_summaries", [])
    snippet_results = state.get("snippet_results", [])

    exploration_context = "\n".join(
        f"- {item['path']}: {item['summary']}" for item in file_summaries[:180]
    )
    snippets_context = "\n".join(
        f"- {item['file']}::{item.get('function')} -> {item['status']} "
        f"{item.get('output') or item.get('error') or ''}"
        for item in snippet_results[:180]
    )
    if not exploration_context:
        exploration_context = "- Sin datos de exploracion."
    if not snippets_context:
        snippets_context = "- Sin resultados de snippets."
    preflight_context = _format_preflight_report(preflight_report)
    quality_context = _format_quality_metrics(quality_metrics)

    prompt = textwrap.dedent(
        f"""
        Eres un arquitecto de software. Redacta documentacion tecnica clara en Markdown.
        Debes basarte EXCLUSIVAMENTE en estos datos del repositorio.
        Incluye referencias explicitas a rutas de archivos en cada seccion relevante.

        Repositorio: {state.get("repo_url", "")}
        Rama: {state.get("branch", "")}

        Preflight:
        {preflight_context}

        Calidad estatica:
        {quality_context}

        Estructura analizada:
        {exploration_context}

        Resultados de ejecucion de snippets:
        {snippets_context}

        Requisitos de salida:
        1. Titulo del proyecto.
        2. Resumen funcional.
        3. Arquitectura y componentes clave.
        4. Flujos principales del sistema.
        5. Guia de instalacion/ejecucion inferida.
        6. Tabla de modulos o archivos mas importantes.
        7. Limitaciones, riesgos y recomendaciones.
        8. No inventes funcionalidades no respaldadas por los datos.
        """
    ).strip()

    if not google_api_key:
        errors.append("No se proporciono Google API Key. Se devuelve documentacion fallback.")
        fallback = _fallback_documentation(state)
        return {"documentation_draft": fallback, "documentation": fallback, "errors": errors}

    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=google_api_key,
            temperature=0.25,
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        if isinstance(response.content, str):
            documentation_draft = response.content
        else:
            documentation_draft = str(response.content)
        return {"documentation_draft": documentation_draft, "documentation": documentation_draft, "errors": errors}
    except Exception as exc:
        safe_error = _sanitize_error_message(str(exc), [google_api_key])
        errors.append(f"Error al generar documentacion con LLM: {safe_error}")
        fallback = _fallback_documentation(state)
        return {"documentation_draft": fallback, "documentation": fallback, "errors": errors}


def doc_reviewer_node(state: AgentState) -> AgentState:
    errors = list(state.get("errors", []))
    google_api_key = state.get("google_api_key", "").strip()
    model_name = state.get("model_name", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    documentation_draft = state.get("documentation_draft") or state.get("documentation", "")
    if not documentation_draft:
        if not google_api_key:
            return {"documentation": _fallback_documentation(state), "errors": errors}
        errors.append("No hay borrador de documentacion para revisar.")
        return {"documentation": _fallback_documentation(state), "errors": errors}
    if not google_api_key:
        return {"documentation": documentation_draft, "errors": errors}

    preflight_context = _format_preflight_report(state.get("preflight_report", {}))
    quality_context = _format_quality_metrics(state.get("quality_metrics", {}))
    reviewer_prompt = textwrap.dedent(
        f"""
        Eres un revisor tecnico senior. Mejora el siguiente borrador de documentacion.
        Mantener formato Markdown.

        Checklist obligatorio:
        1. Eliminar ambiguedades y contradicciones.
        2. Asegurar trazabilidad con rutas de archivo cuando se describan componentes.
        3. Corregir pasos de ejecucion potencialmente incompletos.
        4. Incluir riesgos reales detectables por preflight/snippets.
        5. No inventar informacion.

        Datos de preflight:
        {preflight_context}

        Datos de calidad estatica:
        {quality_context}

        Borrador a revisar:
        {documentation_draft[:24000]}
        """
    ).strip()

    try:
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=google_api_key,
            temperature=0.1,
        )
        response = llm.invoke([HumanMessage(content=reviewer_prompt)])
        if isinstance(response.content, str):
            reviewed_documentation = response.content
        else:
            reviewed_documentation = str(response.content)
        if not reviewed_documentation.strip():
            return {"documentation": documentation_draft, "errors": errors}
        return {"documentation": reviewed_documentation, "errors": errors}
    except Exception as exc:
        safe_error = _sanitize_error_message(str(exc), [google_api_key])
        errors.append(f"Error en revision de documentacion: {safe_error}")
        return {"documentation": documentation_draft, "errors": errors}


def _build_graph():
    graph_builder = StateGraph(AgentState)
    graph_builder.add_node("preflight", preflight_node)
    graph_builder.add_node("static_quality", static_quality_node)
    graph_builder.add_node("explore_code", explore_code_node)
    graph_builder.add_node("execute_snippets", execute_snippets_node)
    graph_builder.add_node("write_docs", write_docs_node)
    graph_builder.add_node("doc_reviewer", doc_reviewer_node)
    graph_builder.add_edge(START, "preflight")
    graph_builder.add_conditional_edges(
        "preflight",
        route_after_preflight,
        {
            "static_quality": "static_quality",
            "explore_code": "explore_code",
        },
    )
    graph_builder.add_edge("static_quality", "explore_code")
    graph_builder.add_edge("explore_code", "execute_snippets")
    graph_builder.add_conditional_edges(
        "execute_snippets",
        route_after_snippets,
        {
            "write_docs": "write_docs",
            "doc_reviewer": "doc_reviewer",
        },
    )
    graph_builder.add_edge("write_docs", "doc_reviewer")
    graph_builder.add_edge("doc_reviewer", END)
    return graph_builder.compile()


def run_documentation_agent(
    *,
    repo_url: str,
    google_api_key: str,
    branch: str = "main",
    github_token: Optional[str] = None,
    model_name: str = "gemini-2.5-flash",
) -> AgentState:
    graph = _build_graph()
    initial_state: AgentState = {
        "repo_url": repo_url,
        "branch": branch,
        "github_token": github_token,
        "google_api_key": google_api_key,
        "model_name": model_name,
        "errors": [],
    }
    final_state: AgentState = graph.invoke(initial_state)
    local_repo_path = final_state.get("local_repo_path")
    if local_repo_path:
        shutil.rmtree(Path(local_repo_path).parent, ignore_errors=True)
    return final_state
