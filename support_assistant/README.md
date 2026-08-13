# Zepto Support Assistant

## Overview

This module implements a Retrieval-Augmented Generation (RAG) based customer support assistant using Zepto policy documents.

---

## Features

- FastAPI REST API
- ChromaDB Vector Database
- HuggingFace Embeddings
- Document Retrieval
- Swagger API Documentation

---

## Architecture

1. Load policy documents
2. Split documents into chunks
3. Generate embeddings
4. Store embeddings in ChromaDB
5. Retrieve relevant documents
6. Return the most relevant answer

---

## Technologies

- FastAPI
- LangChain
- ChromaDB
- HuggingFace Embeddings
- Python

---

## Create Vector Database

```bash
python rag.py
```

---

## Start API

```bash
python -m uvicorn main:app --reload
```

---

## API

Home

```
GET /
```

Returns:

```json
{
  "message": "Zepto Support Assistant API is Running!"
}
```

---

Ask Question

```
POST /ask
```

Example Request

```json
{
  "question": "What is the delivery fee?"
}
```

Example Response

```json
{
  "answer": "Standard delivery is free on orders above INR 149. Orders below INR 149 incur a flat INR 25 delivery fee.",
  "sources": [
    "doc_01"
  ],
  "confidence": 1.0
}
```

---

## Swagger UI

```
http://127.0.0.1:8000/docs
```