import json
import logging
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("uvicorn.error")

DOCUMENT_EXTENSIONS = (".txt", ".md")


class TradingKnowledgeBase:
    def __init__(self, data_folder="data", index_path="faiss_index.bin", docs_path="docs.json"):
        self.data_folder = data_folder
        self.index_path = index_path
        self.docs_path = docs_path
        self.documents = []
        self.index = None
        self.model = None
        self._load_or_create_index()

    def _load_or_create_index(self):
        documents = self._read_documents()
        if not documents:
            return

        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = documents

        # Reuse the saved index only if the documents have not changed since it was built.
        if self._read_saved_documents() == documents and os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            logger.info("Loaded saved index for %d document(s).", len(documents))
        else:
            self.create_index()

    def _read_documents(self):
        """Return the text of each document in the data folder, in file name order."""
        location = os.path.abspath(self.data_folder)
        if not os.path.isdir(self.data_folder):
            logger.warning(
                "Document folder %s does not exist. The chatbot will answer without documents. "
                "Create the folder, add .txt or .md files, and restart.", location
            )
            return []

        documents = []
        for name in sorted(os.listdir(self.data_folder)):
            path = os.path.join(self.data_folder, name)
            if name.startswith(".") or not os.path.isfile(path):
                continue
            if not name.lower().endswith(DOCUMENT_EXTENSIONS):
                logger.warning("Skipped %s: only .txt and .md files are supported.", path)
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read().strip()
            except UnicodeDecodeError:
                logger.warning("Skipped %s: the file is not UTF-8 text.", path)
                continue
            if text:
                documents.append(text)
            else:
                logger.warning("Skipped %s: the file is empty.", path)

        if not documents:
            logger.warning(
                "No usable documents in %s. The chatbot will answer without documents. "
                "Add .txt or .md files and restart.", location
            )
        return documents

    def _read_saved_documents(self):
        try:
            with open(self.docs_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, ValueError):
            return None

    def create_index(self):
        embeddings = np.array(self.model.encode(self.documents))
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)

        faiss.write_index(self.index, self.index_path)
        # JSON keeps each document whole, including its line breaks.
        with open(self.docs_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False)
        logger.info("Indexed %d document(s).", len(self.documents))

    def retrieve_context(self, query, top_k=2):
        if self.index is None:
            return ""

        query_embedding = np.array(self.model.encode([query]))
        # FAISS pads with -1 when asked for more results than there are documents.
        top_k = min(top_k, len(self.documents))
        _, indices = self.index.search(query_embedding, top_k)
        return "\n\n".join(self.documents[i] for i in indices[0])
