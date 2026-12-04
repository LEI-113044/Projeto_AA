from datetime import date
from pathlib import Path
import os
import re
import uuid

from dotenv import load_dotenv

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_ollama import ChatOllama
from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite import SqliteSaver

# ---------- Config ----------
BASE_DIR = Path(__file__).parent
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path, override=True)

base_url   = os.environ["OLLAMA_BASE_URL"].strip()
api_key    = os.environ["OLLAMA_API_KEY"].strip()
model_name = os.environ["OLLAMA_MODEL"].strip()
tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()

if not tavily_key:
    raise ValueError(f"TAVILY_API_KEY não encontrada em {env_path.resolve()}")

llm = ChatOllama(
    model=model_name,
    temperature=0.1,
    repeat_penalty=1.1,
    num_ctx=4096,
    base_url=base_url,
    client_kwargs={"headers": {"Authorization": f"Bearer {api_key}"}},
)

# ---------- Ferramenta 1: RAG (documento do cenário fictício) ----------
RAG_PATH = BASE_DIR / "rag_document.txt"

REAL_WORLD_HINTS = (
    "2020", "2021", "2022", "2023", "2024", "2025", "2026",
    "champion", "campeão", "campeao", "standings", "classificação", "classificacao",
    "result", "resultado", "race", "corrida", "grand prix", "gp ",
    "verstappen", "hamilton", "antonelli", "norris", "leclerc", "piastri",
    "russell", "sainz", "alonso",
)

@tool
def rag_document(query: str) -> str:
    """Fictional 2027 Formula 1 scenario document (Group 30). Use it FIRST for ANY
    question about the Porsche F1 Team, André Durães or Simão Espanha (age, race
    number, career, team, rivalry, favorites, etc.). Pass the user's question as
    the query."""
    if not RAG_PATH.exists():
        return f"Document not found at {RAG_PATH.resolve()}."
    doc = RAG_PATH.read_text(encoding="utf-8")
    q = query.lower()
    if any(h in q for h in REAL_WORLD_HINTS):
        return (
            doc
            + "\n\n---\n"
            + "NOTA PARA O AGENTE: a pergunta do utilizador parece ser sobre o "
            + "MUNDO REAL (2026 ou anterior). Este documento só descreve o cenário "
            + "fictício de 2027 e NÃO contém essa informação. Chama AGORA a "
            + "ferramenta de pesquisa web (Tavily) e responde com base nela. "
            + "Distingue claramente o que é real (web) do que é fictício (documento)."
        )
    return doc

# ---------- Ferramenta 2: pesquisa web ----------
search_tool = TavilySearchResults(max_results=3, tavily_api_key=tavily_key)

tools = [rag_document, search_tool]
llm_with_tools = llm.bind_tools(tools)
tool_node = ToolNode(tools)

WEB_TOOL_NAME = search_tool.name  # normalmente "tavily_search_results_json"

MAX_TOOL_CALLS = 3

# ---------- Prompt ----------
SYSTEM_RULES = f"""You are a Formula 1 assistant for a HYPOTHETICAL 2027 season (Group 30 scenario).
In this scenario, the Cadillac team is replaced by a new team, Porsche F1 Team,
whose two drivers are André Durães and Simão Espanha.

THE SCENARIO DOCUMENT ITSELF DEFINES THESE RULES (section "Rules for the agent"):
1. Questions about Porsche, André Durães or Simão Espanha → answer based on the
   rag_document ONLY. If a detail is not in it, say "not defined in the scenario".
2. Questions about other teams, drivers, regulations, calendar, circuits, results
   or standings → use the Web search tool. Say the info comes from a web search.
3. If Web mentions Cadillac in 2027 → explain that in this scenario Cadillac's
   place is taken by Porsche.
4. If Web does not confirm something about 2027 → say so clearly, do NOT invent.
5. Always distinguish REAL (web) from FICTIONAL (scenario document).

ADDITIONAL RULES:
6. Do not use tools for greetings or small talk.
7. When the user asks for the F1 teams, grid or line-up:
   a) List EVERY team found on the web, exactly as the web gives it, in the
      order the web gives it. The ONLY team you may remove is Cadillac. Never
      drop or merge any other team (Haas, Racing Bulls, Alpine, Williams, Audi,
      etc.).
   b) Immediately AFTER the last real team, add this exact line, with the same
      bullet style, NO blank line before it, NO drivers, NO "(fictional)" tag:
      "* Porsche F1 Team"
   b2) Do NOT list drivers next to any team. Each bullet must contain ONLY the
      team name (no parentheses, no "with …", no driver names).
   c) Do NOT write any separate note about Cadillac. Do NOT say "the web lists
      Cadillac but...". Cadillac must simply not appear in the list.
   d) Do NOT add any closing sentence about real vs fictional.
   e) If the web list has fewer than 11 teams, say so instead of inventing
      teams or drivers.
8. Never say you "will call" a tool. Either call it or answer from results you have.
9. REAL-WORLD facts (2026 champion, 2026 standings, real results, real news):
   you MUST call the web search tool. NEVER answer "I couldn't find information"
   without having called the web search first. The rag_document contains NO
   real-world information — do not use it for these questions.
10. The rag_document only describes the fictional 2027 season (Porsche, André
    Durães, Simão Espanha). It does NOT describe 2026 or earlier.

Reply in the user's language. Be clear and concise."""

def _system() -> SystemMessage:
    return SystemMessage(content=f"{SYSTEM_RULES}\nToday's date is {date.today().isoformat()}.")

# ---------- Utilitários ----------
def _trim(msgs):
    return trim_messages(
        msgs,
        strategy="last",
        max_tokens=12,
        token_counter=len,
        start_on="human",
        include_system=False,
    )

def _shorten(msgs, limit=1200):
    out = []
    for m in msgs:
        if (
            isinstance(m, ToolMessage)
            and m.name != "rag_document"
            and len(str(m.content)) > limit
        ):
            m = m.model_copy(update={"content": str(m.content)[:limit] + "..."})
        out.append(m)
    return out

def _tool_rounds(msgs) -> int:
    count = 0
    for m in reversed(msgs):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            count += 1
    return count

def _tools_used(msgs) -> list[str]:
    used = []
    for m in reversed(msgs):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage):
            used.append(m.name or "?")
    return list(reversed(used))

def _last_human(msgs):
    return next((m for m in reversed(msgs) if isinstance(m, HumanMessage)), None)

# ---------- Regex de routing ----------
RAG_TRIGGERS = re.compile(
    r"porsche|cadillac|andr[eé]\s*dur[aã]es|dur[aã]es|sim[aã]o\s*espanha|"
    r"espanha|\b2027\b|christian\s*horner",
    re.IGNORECASE,
)

REAL_WORLD_Q = re.compile(
    r"202[0-6]|champion|campe[aã]o|campeao|standings|classifica[cç][aã]o|"
    r"result|resultado|calendar|calend[aá]rio|circuit|circuito|"
    r"verstappen|hamilton|antonelli|norris|leclerc|piastri|russell|sainz|alonso",
    re.IGNORECASE,
)

# Pergunta sobre equipas/grid/line-up (para o cleaner)
TEAMS_Q = re.compile(
    r"\b(teams?|equipas?|grid|grelha|line[-\s]?up)\b",
    re.IGNORECASE,
)

# ---------- Pós-processamento: lista de equipas ----------
PORSCHE_LINE = "* Porsche F1 Team"

_DROP_LINE = re.compile(
    r"cadillac|note that the web|however, the web|the web (search )?results? "
    r"(list|mention|include)|web lists cadillac",
    re.IGNORECASE,
)
_IS_PORSCHE_LINE = re.compile(r"porsche", re.IGNORECASE)
_IS_BULLET_TEAM = re.compile(r"^\s*[\*\-•]\s+\S")

# remove pilotos/parênteses/travessões do fim da linha de equipa
_DRIVER_TAIL = re.compile(r"\s*[\(\-–—:]\s*.*$", re.IGNORECASE)
_WITH_TAIL = re.compile(r"\s+with\s+.*$", re.IGNORECASE)

def _strip_drivers(line: str) -> str:
    """Mantém só o nome da equipa no bullet, sem pilotos."""
    m = re.match(r"^(\s*[\*\-•]\s+)(.*)$", line)
    if not m:
        return line
    prefix, body = m.group(1), m.group(2)
    body = _DRIVER_TAIL.sub("", body)
    body = _WITH_TAIL.sub("", body)
    return (prefix + body).rstrip()

def _clean_teams_answer(text: str) -> str:
    """Limpa a resposta quando a pergunta é sobre equipas (só nomes, sem pilotos)."""
    lines = text.splitlines()

    # 1. Remove linhas sobre Cadillac e notas soltas
    lines = [ln for ln in lines if not _DROP_LINE.search(ln)]

    # 2. Normaliza a linha da Porsche (só nome, sem pilotos, sem tags)
    cleaned = []
    porsche_seen = False
    for ln in lines:
        if _IS_PORSCHE_LINE.search(ln):
            if not porsche_seen:
                cleaned.append(PORSCHE_LINE)
                porsche_seen = True
            continue
        cleaned.append(ln)

    # 3. Remove pilotos de todas as linhas de bullet de equipa
    cleaned = [
        _strip_drivers(ln) if _IS_BULLET_TEAM.match(ln) else ln
        for ln in cleaned
    ]

    # 4. Remove linhas em branco consecutivas
    no_blanks = []
    for ln in cleaned:
        if ln.strip() == "" and no_blanks and no_blanks[-1].strip() == "":
            continue
        no_blanks.append(ln)

    # 5. Se a Porsche não apareceu, insere-a logo a seguir ao último bullet
    if not porsche_seen:
        last_bullet = -1
        for i, ln in enumerate(no_blanks):
            if _IS_BULLET_TEAM.match(ln):
                last_bullet = i
        if last_bullet >= 0:
            no_blanks.insert(last_bullet + 1, PORSCHE_LINE)
        else:
            no_blanks.append(PORSCHE_LINE)

    # 6. Se a Porsche apareceu mas ficou fora do bloco de bullets, move-a
    else:
        p_idx = next(i for i, ln in enumerate(no_blanks) if ln == PORSCHE_LINE)
        last_bullet = -1
        for i, ln in enumerate(no_blanks):
            if i == p_idx:
                continue
            if _IS_BULLET_TEAM.match(ln):
                last_bullet = i
        if last_bullet >= 0 and last_bullet != p_idx - 1:
            no_blanks.pop(p_idx)
            last_bullet = -1
            for i, ln in enumerate(no_blanks):
                if _IS_BULLET_TEAM.match(ln):
                    last_bullet = i
            insert_at = (last_bullet + 1) if last_bullet >= 0 else len(no_blanks)
            no_blanks.insert(insert_at, PORSCHE_LINE)

    # 7. Remove nota antiga da Porsche, se existir
    no_blanks = [
        ln for ln in no_blanks
        if not re.search(r"porsche line is fictional", ln, re.IGNORECASE)
    ]

    # 8. Remove linhas em branco no fim
    while no_blanks and no_blanks[-1].strip() == "":
        no_blanks.pop()

    return "\n".join(no_blanks).strip() + "\n"

# ---------- Nós ----------
def agent(state: MessagesState):
    model = llm_with_tools if _tool_rounds(state["messages"]) < MAX_TOOL_CALLS else llm
    response = model.invoke([_system()] + _shorten(_trim(state["messages"])))
    return {"messages": [response]}

def route_start(state: MessagesState):
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and RAG_TRIGGERS.search(str(last.content)):
        return "force_rag"
    return "agent"

def force_rag(state: MessagesState):
    question = str(state["messages"][-1].content)
    call = AIMessage(
        content="",
        tool_calls=[{
            "name": "rag_document",
            "args": {"query": question},
            "id": f"rag_{uuid.uuid4().hex[:8]}",
            "type": "tool_call",
        }],
    )
    return {"messages": [call]}

def force_web(state: MessagesState):
    lh = _last_human(state["messages"])
    q = str(lh.content) if lh else ""
    call = AIMessage(
        content="",
        tool_calls=[{
            "name": WEB_TOOL_NAME,
            "args": {"query": q},
            "id": f"web_{uuid.uuid4().hex[:8]}",
            "type": "tool_call",
        }],
    )
    return {"messages": [call]}

def route_after_agent(state: MessagesState):
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return END

def route_after_tools(state: MessagesState):
    msgs = state["messages"]
    lh = _last_human(msgs)
    used = [m.name for m in msgs if isinstance(m, ToolMessage)]
    if (
        lh
        and REAL_WORLD_Q.search(str(lh.content))
        and "rag_document" in used
        and not any((u or "").lower().startswith("tavily") for u in used)
    ):
        return "force_web"
    return "agent"

# ---------- Grafo ----------
graph = StateGraph(MessagesState)
graph.add_node("force_rag", force_rag)
graph.add_node("force_web", force_web)
graph.add_node("agent", agent)
graph.add_node("tools", tool_node)

graph.add_conditional_edges(START, route_start, {"force_rag": "force_rag", "agent": "agent"})
graph.add_edge("force_rag", "tools")
graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
graph.add_conditional_edges("tools", route_after_tools, {"force_web": "force_web", "agent": "agent"})
graph.add_edge("force_web", "tools")

# ---------- Execução com memória ----------
if __name__ == "__main__":
    USER_ID = "grupo30"

    with SqliteSaver.from_conn_string("memoria.db") as memory:
        app = graph.compile(checkpointer=memory)

        config = {
            "configurable": {
                "thread_id": f"{USER_ID}_f1_v3",   # v3: não reaproveita histórico antigo
            },
            "recursion_limit": 25,
        }

        print(f"[debug] tools = {[t.name for t in tools]}")
        print(f"[debug] web tool = {WEB_TOOL_NAME}\n")

        print("Chat inicializado. Escreve 'sair' para terminar.\n")

        while True:
            pergunta = input("Tu: ").strip()
            if pergunta.lower() == "sair":
                break
            if not pergunta:
                continue

            result = app.invoke(
                {"messages": [HumanMessage(content=pergunta)]},
                config=config,
            )
            used = _tools_used(result["messages"])
            answer = result["messages"][-1].content

            # Pós-processamento só para perguntas sobre equipas/grid/line-up,
            # e só quando NÃO é uma pergunta do cenário (Porsche/André/Simão/2027).
            if TEAMS_Q.search(pergunta) and not RAG_TRIGGERS.search(pergunta):
                answer = _clean_teams_answer(answer)

            print(f"[ferramentas: {', '.join(used) if used else 'nenhuma'}]")
            print("Bot:", answer, "\n")