from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

from .config import settings
from .schemas import CitationEntry, CitationLibrary, FolderInfo, Paper


class PaperRepository:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    published TEXT,
                    updated TEXT,
                    pdf_url TEXT,
                    entry_url TEXT,
                    primary_category TEXT,
                    categories TEXT,
                    query TEXT,
                    full_text TEXT DEFAULT '',
                    local_pdf_path TEXT DEFAULT '',
                    source_type TEXT DEFAULT 'arxiv',
                    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS folders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_folders (
                    paper_id TEXT NOT NULL,
                    folder_id INTEGER NOT NULL,
                    PRIMARY KEY (paper_id, folder_id),
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE,
                    FOREIGN KEY (folder_id) REFERENCES folders(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS citation_libraries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS citations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    library_id INTEGER NOT NULL,
                    source_key TEXT NOT NULL,
                    entry_type TEXT DEFAULT 'journal-article',
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    year TEXT DEFAULT '',
                    doi TEXT DEFAULT '',
                    url TEXT DEFAULT '',
                    journal TEXT DEFAULT '',
                    publisher TEXT DEFAULT '',
                    volume TEXT DEFAULT '',
                    issue TEXT DEFAULT '',
                    pages TEXT DEFAULT '',
                    citation_apa TEXT DEFAULT '',
                    citation_mla TEXT DEFAULT '',
                    citation_chicago TEXT DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(library_id, source_key),
                    FOREIGN KEY (library_id) REFERENCES citation_libraries(id) ON DELETE CASCADE
                )
                """
            )
            self._ensure_column(conn, "papers", "full_text", "TEXT DEFAULT ''")
            self._ensure_column(conn, "papers", "local_pdf_path", "TEXT DEFAULT ''")
            self._ensure_column(conn, "papers", "source_type", "TEXT DEFAULT 'arxiv'")
            conn.commit()

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table_name: str, column_name: str, definition: str) -> None:
        row = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        existing = {item[1] for item in row}
        if column_name not in existing:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}")

    def create_folder(self, folder_name: str) -> str:
        cleaned = folder_name.strip()
        if not cleaned:
            raise ValueError("Folder name cannot be empty.")
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO folders(name) VALUES (?)", (cleaned,))
            conn.commit()
        return cleaned

    def list_folders(self) -> List[FolderInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.name, COUNT(pf.paper_id) AS paper_count
                FROM folders f
                LEFT JOIN paper_folders pf ON pf.folder_id = f.id
                GROUP BY f.id, f.name
                ORDER BY LOWER(f.name)
                """
            ).fetchall()
        return [FolderInfo(name=row["name"], paper_count=int(row["paper_count"] or 0)) for row in rows]

    def _get_folder_id(self, conn: sqlite3.Connection, folder_name: str) -> int:
        cleaned = folder_name.strip()
        if not cleaned:
            raise ValueError("Folder name cannot be empty.")
        conn.execute("INSERT OR IGNORE INTO folders(name) VALUES (?)", (cleaned,))
        row = conn.execute("SELECT id FROM folders WHERE name = ?", (cleaned,)).fetchone()
        if row is None:
            raise ValueError(f"Folder '{folder_name}' does not exist.")
        return int(row["id"])

    def upsert_papers(self, papers: Iterable[Paper], folder_names: Optional[List[str]] = None) -> int:
        count = 0
        folders = [folder.strip() for folder in (folder_names or []) if folder.strip()]
        with self._connect() as conn:
            for paper in papers:
                conn.execute(
                    """
                    INSERT INTO papers (
                        paper_id, title, authors, abstract, published, updated,
                        pdf_url, entry_url, primary_category, categories, query,
                        full_text, local_pdf_path, source_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(paper_id) DO UPDATE SET
                        title=excluded.title,
                        authors=excluded.authors,
                        abstract=excluded.abstract,
                        published=excluded.published,
                        updated=excluded.updated,
                        pdf_url=excluded.pdf_url,
                        entry_url=excluded.entry_url,
                        primary_category=excluded.primary_category,
                        categories=excluded.categories,
                        query=excluded.query,
                        full_text=excluded.full_text,
                        local_pdf_path=excluded.local_pdf_path,
                        source_type=excluded.source_type
                    """,
                    (
                        paper.paper_id,
                        paper.title,
                        json.dumps(paper.authors),
                        paper.abstract,
                        paper.published,
                        paper.updated,
                        paper.pdf_url,
                        paper.entry_url,
                        paper.primary_category,
                        json.dumps(paper.categories),
                        paper.query,
                        paper.full_text,
                        paper.local_pdf_path,
                        paper.source_type,
                    ),
                )
                if folders:
                    self._set_paper_folders(conn, paper.paper_id, folders)
                count += 1
            conn.commit()
        return count

    def _set_paper_folders(self, conn: sqlite3.Connection, paper_id: str, folder_names: List[str]) -> None:
        conn.execute("DELETE FROM paper_folders WHERE paper_id = ?", (paper_id,))
        for folder_name in folder_names:
            folder_id = self._get_folder_id(conn, folder_name)
            conn.execute(
                "INSERT OR IGNORE INTO paper_folders(paper_id, folder_id) VALUES (?, ?)",
                (paper_id, folder_id),
            )

    def update_paper_folders(self, paper_id: str, folder_names: List[str]) -> None:
        folders = [folder.strip() for folder in folder_names if folder.strip()]
        with self._connect() as conn:
            self._set_paper_folders(conn, paper_id, folders)
            conn.commit()

    def list_papers(self, folder_name: Optional[str] = None) -> List[Paper]:
        with self._connect() as conn:
            if folder_name:
                rows = conn.execute(
                    """
                    SELECT DISTINCT p.*
                    FROM papers p
                    JOIN paper_folders pf ON pf.paper_id = p.paper_id
                    JOIN folders f ON f.id = pf.folder_id
                    WHERE f.name = ?
                    ORDER BY p.added_at DESC, p.published DESC
                    """,
                    (folder_name,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM papers ORDER BY added_at DESC, published DESC").fetchall()
        return [self._row_to_paper(row) for row in rows]

    def get_paper(self, paper_id: str) -> Optional[Paper]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
        return self._row_to_paper(row) if row else None

    def get_paper_folders(self, paper_id: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.name
                FROM folders f
                JOIN paper_folders pf ON pf.folder_id = f.id
                WHERE pf.paper_id = ?
                ORDER BY LOWER(f.name)
                """,
                (paper_id,),
            ).fetchall()
        return [row["name"] for row in rows]

    def delete_paper(self, paper_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_folders WHERE paper_id = ?", (paper_id,))
            cursor = conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
            conn.commit()
            return cursor.rowcount > 0

    def export_csv(self, output_path: Path | None = None) -> Path:
        path = output_path or settings.library_export_path
        papers = self.list_papers()
        rows = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "authors": "; ".join(p.authors),
                "published": p.published,
                "primary_category": p.primary_category,
                "source_type": p.source_type,
                "folders": "; ".join(p.folders),
                "pdf_url": p.pdf_url,
                "entry_url": p.entry_url,
                "query": p.query,
                "abstract": p.abstract,
            }
            for p in papers
        ]
        pd.DataFrame(rows).to_csv(path, index=False)
        return path

    def create_citation_library(self, library_name: str) -> str:
        cleaned = library_name.strip()
        if not cleaned:
            raise ValueError("Citation library name cannot be empty.")
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO citation_libraries(name) VALUES (?)", (cleaned,))
            conn.commit()
        return cleaned

    def list_citation_libraries(self) -> List[CitationLibrary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT cl.name, COUNT(c.id) AS citation_count
                FROM citation_libraries cl
                LEFT JOIN citations c ON c.library_id = cl.id
                GROUP BY cl.id, cl.name
                ORDER BY LOWER(cl.name)
                """
            ).fetchall()
        return [CitationLibrary(name=row["name"], citation_count=int(row["citation_count"] or 0)) for row in rows]

    def _get_citation_library_id(self, conn: sqlite3.Connection, library_name: str) -> int:
        cleaned = library_name.strip()
        if not cleaned:
            raise ValueError("Citation library name cannot be empty.")
        conn.execute("INSERT OR IGNORE INTO citation_libraries(name) VALUES (?)", (cleaned,))
        row = conn.execute("SELECT id FROM citation_libraries WHERE name = ?", (cleaned,)).fetchone()
        if row is None:
            raise ValueError(f"Citation library '{library_name}' does not exist.")
        return int(row["id"])

    def upsert_citations(self, library_name: str, citations: Iterable[CitationEntry]) -> int:
        items = list(citations)
        if not items:
            return 0
        with self._connect() as conn:
            library_id = self._get_citation_library_id(conn, library_name)
            for item in items:
                conn.execute(
                    """
                    INSERT INTO citations (
                        library_id, source_key, entry_type, title, authors, year, doi, url, journal,
                        publisher, volume, issue, pages, citation_apa, citation_mla, citation_chicago
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(library_id, source_key) DO UPDATE SET
                        entry_type=excluded.entry_type,
                        title=excluded.title,
                        authors=excluded.authors,
                        year=excluded.year,
                        doi=excluded.doi,
                        url=excluded.url,
                        journal=excluded.journal,
                        publisher=excluded.publisher,
                        volume=excluded.volume,
                        issue=excluded.issue,
                        pages=excluded.pages,
                        citation_apa=excluded.citation_apa,
                        citation_mla=excluded.citation_mla,
                        citation_chicago=excluded.citation_chicago
                    """,
                    (
                        library_id,
                        item.source_key,
                        item.entry_type,
                        item.title,
                        json.dumps(item.authors),
                        item.year,
                        item.doi,
                        item.url,
                        item.journal,
                        item.publisher,
                        item.volume,
                        item.issue,
                        item.pages,
                        item.citation_apa,
                        item.citation_mla,
                        item.citation_chicago,
                    ),
                )
            conn.commit()
        return len(items)

    def list_citations(self, library_name: str) -> List[CitationEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, cl.name AS library_name
                FROM citations c
                JOIN citation_libraries cl ON cl.id = c.library_id
                WHERE cl.name = ?
                ORDER BY c.created_at DESC, LOWER(c.title)
                """,
                (library_name,),
            ).fetchall()
        return [self._row_to_citation(row) for row in rows]

    def delete_citation(self, citation_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM citations WHERE id = ?", (citation_id,))
            conn.commit()
            return cursor.rowcount > 0

    def _row_to_citation(self, row: sqlite3.Row) -> CitationEntry:
        return CitationEntry(
            id=int(row["id"] or 0),
            library_name=row["library_name"] or "",
            source_key=row["source_key"] or "",
            entry_type=row["entry_type"] or "journal-article",
            title=row["title"] or "",
            authors=json.loads(row["authors"] or "[]"),
            year=row["year"] or "",
            doi=row["doi"] or "",
            url=row["url"] or "",
            journal=row["journal"] or "",
            publisher=row["publisher"] or "",
            volume=row["volume"] or "",
            issue=row["issue"] or "",
            pages=row["pages"] or "",
            citation_apa=row["citation_apa"] or "",
            citation_mla=row["citation_mla"] or "",
            citation_chicago=row["citation_chicago"] or "",
        )

    def _row_to_paper(self, row: sqlite3.Row) -> Paper:
        paper = Paper(
            paper_id=row["paper_id"],
            title=row["title"],
            authors=json.loads(row["authors"] or "[]"),
            abstract=row["abstract"] or "",
            published=row["published"] or "",
            updated=row["updated"] or "",
            pdf_url=row["pdf_url"] or "",
            entry_url=row["entry_url"] or "",
            primary_category=row["primary_category"] or "",
            categories=json.loads(row["categories"] or "[]"),
            query=row["query"] or "",
            full_text=row["full_text"] or "",
            local_pdf_path=row["local_pdf_path"] or "",
            source_type=row["source_type"] or "arxiv",
        )
        paper.folders = self.get_paper_folders(paper.paper_id)
        return paper
