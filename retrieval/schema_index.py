"""
Schema linking by embedding retrieval: find the tables a question needs.

Runs entirely on this machine. The embedding model (all-MiniLM-L6-v2, through
chromadb's default ONNX embedding function) needs no API and spends no model
tokens, which matters on the free tier: V1 sends only the linked tables to
the model, so it is cheaper per question than V0, not dearer.

Two steps:

    1. retrieve   embed each table's text and the question, take the k
                  nearest tables by cosine similarity
    2. expand     add the bridge tables needed to JOIN the retrieved ones,
                  by following foreign keys

Step 2 exists because similarity alone misses connector tables. "Students in
CS-301" needs course_offerings and sections to link students to a course,
and neither sounds like the question. Expansion adds every table on any
shortest foreign-key path between two retrieved tables, up to MAX_HOPS long.

Two ways of describing a table to the index are supported, for the indexing
benchmark in the proposal:

    summary   table name and its description
    full      the same plus every column name and column description
"""

from __future__ import annotations

import re
from collections import deque
from itertools import combinations

import chromadb
from chromadb.utils import embedding_functions

MAX_HOPS = 3
ALWAYS_INCLUDE = ["semesters"]
ROLE_ANCHOR = {"student": ["enrolments"], "teacher": ["section_teachers"]}
_FK = re.compile(r"FOREIGN KEY \((\w+)\) REFERENCES (\w+)\((\w+)\)", re.I)


def table_text(table: dict, style: str) -> str:
    name = table["table"].replace("_", " ")
    text = f"{table['table']} ({name}): {table['description']}"
    if style == "full":
        cols = "; ".join(
            f"{c['name']}" + (f" ({c['description']})" if c["description"] else "")
            for c in table["columns"])
        text += f" Columns: {cols}"
    return text


def fk_graph(tables: list[dict]) -> dict[str, set[str]]:
    """Undirected adjacency: two tables are linked if either references the other."""
    graph = {t["table"]: set() for t in tables}
    for t in tables:
        for definition in t["foreign_keys"]:
            m = _FK.search(definition)
            if m and m.group(2) in graph and m.group(2) != t["table"]:
                graph[t["table"]].add(m.group(2))
                graph[m.group(2)].add(t["table"])
    return graph


def distances(graph: dict[str, set[str]], start: str) -> dict[str, int]:
    """Breadth-first hop counts from start to every reachable table."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in sorted(graph[node]):
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                queue.append(nxt)
    return dist


def on_shortest_paths(graph: dict[str, set[str]], a: str, b: str) -> set[str]:
    """
    Every table lying on ANY shortest path between a and b.

    Taking one shortest path made results change between runs: when several
    paths tie, which one breadth-first search found first depended on set
    iteration order, which Python randomises per process. Taking all tied
    paths gives the same answer every time, at the cost of a table or two.
    A table v is on a shortest path exactly when d(a,v) + d(v,b) = d(a,b).
    """
    da, db = distances(graph, a), distances(graph, b)
    if b not in da:
        return set()
    best = da[b]
    return {v for v in da if v in db and da[v] + db[v] == best}


class SchemaIndex:
    def __init__(self, tables: list[dict], style: str = "full"):
        self.tables = {t["table"]: t for t in tables}
        self.graph = fk_graph(tables)
        self.style = style
        client = chromadb.EphemeralClient()
        self._col = client.get_or_create_collection(
            f"schema_{style}",
            embedding_function=embedding_functions.DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        if self._col.count() != len(tables):
            self._col.upsert(ids=list(self.tables),
                             documents=[table_text(t, style) for t in tables])

    def retrieve(self, question: str, k: int) -> list[str]:
        """The k tables most similar to the question, best first."""
        hits = self._col.query(query_texts=[question], n_results=min(k, len(self.tables)))
        return hits["ids"][0]

    def expand(self, tables: list[str]) -> list[str]:
        """Add bridge tables on short foreign-key paths between the given tables."""
        result = list(dict.fromkeys(tables))
        for a, b in combinations(list(result), 2):
            bridge = on_shortest_paths(self.graph, a, b)
            hops = distances(self.graph, a).get(b)
            if bridge and hops is not None and hops <= MAX_HOPS:
                for t in sorted(bridge):
                    if t not in result:
                        result.append(t)
        return result

    def link(self, question: str, k: int, expand: bool = True,
             role: str | None = None, extras: bool = False) -> list[str]:
        """
        Tables to give the model for this question.

        extras=True adds two tables for principled reasons rather than
        because they scored well:
          * semesters, always: the instructions define "the current
            semester" as its highest semester_id, so any question about
            "this semester" needs it, yet the word alone rarely retrieves it
          * the table linking the logged-in user to their own records:
            enrolments for a student, section_teachers for a teacher
        """
        found = self.retrieve(question, k)
        if extras:
            found += ALWAYS_INCLUDE + ROLE_ANCHOR.get(role or "", [])
        found = list(dict.fromkeys(found))
        return self.expand(found) if expand else found
