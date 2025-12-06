"""
RLS Production Dataset Builder
Loads all public datasets used in Titans++:
    - GSM8K
    - MATH
    - NarrativeQA
    - Needle-in-a-Haystack (synthetic)
    - VQAv2
    - ScienceQA-IMG

Writes into:
    - Neo4j Graph DB (Bolt protocol)
    - ChromaDB Vector Store (HTTP server)

This module strictly uses enterprise fail-fast behavior:
    If Neo4j / Chroma / dataset path is not available → Crash immediately.
"""

import os
import json
from glob import glob
from typing import List, Dict, Any

from neo4j import GraphDatabase, basic_auth
import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings


class DatasetDBBuilder:
    """
    Production-grade loader that establishes:
        1. Neo4j graph structure
        2. ChromaDB vector embeddings

    All backend connections use strict protocols.
    No fallback or mock behavior exists.
    """

    def __init__(self):
        # --- Load configuration and validate mandatory settings ---
        if not settings.neo4j_uri:
            raise ValueError("NEO4J_URI is missing in .env")

        # --- Connect to Neo4j ---
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=basic_auth(settings.neo4j_user, settings.neo4j_password),
        )
        self.driver.verify_connectivity()
        print(f"[DB] Connected to Neo4j at {settings.neo4j_uri}")

        # --- Connect to ChromaDB ---
        self.chroma = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port
        )
        self.collection = self.chroma.get_or_create_collection("rls_corpus")
        print(f"[DB] Connected to ChromaDB at {settings.chroma_host}:{settings.chroma_port}")

        # --- Load embedding model ---
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # -------------------------------------------------------------------------
    # Neo4j helpers
    # -------------------------------------------------------------------------
    def _neo4j_write(self, cypher: str, params: Dict[str, Any]):
        """Execute a Cypher command and fail fast if any write error occurs."""
        with self.driver.session() as session:
            session.run(cypher, **params)

    def write_document(self, dataset: str, doc_id: str, text: str):
        cypher = """
        MERGE (d:Document {id: $id})
        SET d.dataset = $dataset, d.text = $text
        """
        self._neo4j_write(cypher, {"id": doc_id, "dataset": dataset, "text": text})

    def write_qa(self, dataset: str, qa_id: str, question: str, answer: str):
        cypher = """
        MERGE (q:QA {id: $id})
        SET q.dataset=$dataset, q.question=$question, q.answer=$answer
        """
        self._neo4j_write(cypher, {
            "id": qa_id,
            "dataset": dataset,
            "question": question,
            "answer": answer
        })

    def link_doc_to_qa(self, doc_id: str, qa_id: str):
        cypher = """
        MATCH (d:Document {id: $doc_id})
        MATCH (q:QA {id: $qa_id})
        MERGE (d)-[:HAS_QUESTION]->(q)
        """
        self._neo4j_write(cypher, {"doc_id": doc_id, "qa_id": qa_id})

    def write_image_node(self, img_id: str, path: str, question: str):
        cypher = """
        MERGE (i:Image {id: $id})
        SET i.path=$path, i.question=$question
        """
        self._neo4j_write(cypher, {"id": img_id, "path": path, "question": question})

    # -------------------------------------------------------------------------
    # ChromaDB ingest
    # -------------------------------------------------------------------------
    def index_texts(self, texts: List[str], ids: List[str]):
        embeddings = self.embedder.encode(texts).tolist()
        self.collection.add(
            documents=texts,
            ids=ids,
            embeddings=embeddings
        )

    # -------------------------------------------------------------------------
    # Dataset Loaders (Public, Required by Titans++)
    # -------------------------------------------------------------------------
    def ingest_gsm8k(self, path: str):
        jsonl_files = glob(os.path.join(path, "*.jsonl"))
        if not jsonl_files:
            raise FileNotFoundError("GSM8K dataset not found")

        docs, ids = [], []

        for file in jsonl_files:
            for line in open(file, "r"):
                item = json.loads(line)
                qa_id = "gsm8k_" + item["question"][:40].replace(" ", "_")

                self.write_qa("GSM8K", qa_id, item["question"], item["answer"])
                docs.append(item["question"] + "\n" + item["answer"])
                ids.append(qa_id)

        self.index_texts(docs, ids)
        print("✔ GSM8K loaded")

    def ingest_math(self, path: str):
        files = glob(os.path.join(path, "*.json"))
        if not files:
            raise FileNotFoundError("MATH dataset not found")

        docs, ids = [], []

        for file in files:
            item = json.load(open(file))
            qa_id = "math_" + item["problem"][:40].replace(" ", "_")

            self.write_qa("MATH", qa_id, item["problem"], item["solution"])
            docs.append(item["problem"] + "\n" + item["solution"])
            ids.append(qa_id)

        self.index_texts(docs, ids)
        print("✔ MATH loaded")

    def ingest_narrativeqa(self, summary_file: str, qa_file: str):
        if not os.path.exists(summary_file) or not os.path.exists(qa_file):
            raise FileNotFoundError("NarrativeQA dataset missing files")

        summaries = json.load(open(summary_file))
        qas = json.load(open(qa_file))

        for story in summaries:
            doc_id = "nqa_story_" + story["id"]
            self.write_document("NarrativeQA", doc_id, story["summary"])

        for qa in qas:
            qa_id = "nqa_q_" + qa["question_id"]
            self.write_qa("NarrativeQA", qa_id, qa["question"], qa["answers"][0])

            story_id = "nqa_story_" + qa["document_id"]
            self.link_doc_to_qa(story_id, qa_id)

        print("✔ NarrativeQA loaded")

    def ingest_needle(self, base_text: str, needle: str):
        longdoc = (base_text * 20000).replace("\n", " ") + " " + needle
        doc_id = "needle_1m"

        self.write_document("Needle", doc_id, longdoc)
        self.index_texts([longdoc], [doc_id])

        print("✔ Needle-in-a-Haystack loaded")

    def ingest_vqav2(self, questions_json: str, annotations_json: str):
        if not os.path.exists(questions_json) or not os.path.exists(annotations_json):
            raise FileNotFoundError("VQAv2 dataset missing")

        qlist = json.load(open(questions_json))
        alist = json.load(open(annotations_json))

        docs, ids = [], []

        for q, a in zip(qlist["questions"], alist["annotations"]):
            img_id = f"vqav2_{q['image_id']}"
            text = q["question"] + " " + a["multiple_choice_answer"]

            self.write_image_node(img_id, f"images/{q['image_id']}.jpg", q["question"])
            docs.append(text)
            ids.append(img_id)

        self.index_texts(docs, ids)
        print("✔ VQAv2 loaded")

    def ingest_scienceqa(self, json_dataset: str):
        if not os.path.exists(json_dataset):
            raise FileNotFoundError("ScienceQA dataset missing")

        data = json.load(open(json_dataset))
        docs, ids = [], []

        for qid, entry in data.items():
            text = entry["question"] + " " + entry["answer"]
            img_id = f"scienceqa_{qid}"

            self.write_image_node(img_id, entry.get("image_path"), entry["question"])
            docs.append(text)
            ids.append(img_id)

        self.index_texts(docs, ids)
        print("✔ ScienceQA loaded")
