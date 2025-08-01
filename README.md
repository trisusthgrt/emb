# PostgreSQL + pgvector + OpenAI Embeddings

A comprehensive guide to building semantic search and AI-powered applications using PostgreSQL with pgvector extension and OpenAI embeddings.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Core Concepts](#core-concepts)
- [Implementation Guide](#implementation-guide)
- [Examples](#examples)
- [Performance Optimization](#performance-optimization)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [Advanced Use Cases](#advanced-use-cases)
- [Resources](#resources)

## Overview

This project demonstrates how to build powerful semantic search applications by combining:

- **PostgreSQL**: Robust, extensible relational database
- **pgvector**: PostgreSQL extension for vector operations
- **OpenAI Embeddings**: State-of-the-art text-to-vector conversion

### What You Can Build

- 🔍 **Semantic Search**: Find content by meaning, not just keywords
- 🤖 **RAG Systems**: Retrieval-Augmented Generation for chatbots
- 📊 **Content Recommendations**: Suggest similar articles, products, or media
- 🏷️ **Intelligent Classification**: Automatically categorize content
- 📈 **Analytics**: Cluster and analyze text data patterns

## Prerequisites

### System Requirements

- PostgreSQL 11+ (recommended: 15+)
- Python 3.8+
- OpenAI API key

### Knowledge Requirements

- Basic SQL knowledge
- Python programming fundamentals
- Understanding of REST APIs
- Basic machine learning concepts (helpful but not required)

## Installation & Setup

### 1. Install PostgreSQL with pgvector

#### Using Docker (Recommended)

```bash
# Pull PostgreSQL with pgvector pre-installed
docker run --name postgres-vector \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=vectordb \
  -p 5432:5432 \
  -d pgvector/pgvector:pg15
```

#### Manual Installation

**On Ubuntu/Debian:**
```bash
# Install PostgreSQL
sudo apt update
sudo apt install postgresql postgresql-contrib

# Install pgvector
sudo apt install postgresql-15-pgvector
```

**On macOS:**
```bash
# Using Homebrew
brew install postgresql@15
brew install pgvector
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install psycopg2-binary openai python-dotenv numpy
```

### 3. Configure Environment

Create a `.env` file:
```env
# Database Configuration
DATABASE_URL=postgresql://postgres:password@localhost:5432/vectordb

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=text-embedding-3-small
```

### 4. Initialize Database

```sql
-- Connect to PostgreSQL and run these commands
CREATE EXTENSION IF NOT EXISTS vector;

-- Verify installation
SELECT * FROM pg_extension WHERE extname = 'vector';
```

## Core Concepts

### 1. Embeddings Explained

Embeddings are numerical representations (vectors) that capture semantic meaning:

```python
# Example: These sentences have similar embeddings
sentence1 = "The cat is sleeping"      # → [0.1, 0.8, 0.3, ...]
sentence2 = "A feline is resting"      # → [0.2, 0.7, 0.4, ...]
sentence3 = "Cars are fast"            # → [0.9, 0.1, 0.2, ...]

# sentence1 and sentence2 are semantically similar
# sentence3 is semantically different
```

### 2. Vector Similarity

pgvector supports three distance metrics:

```sql
-- L2 Distance (Euclidean) - measures straight-line distance
SELECT embedding <-> '[0.1, 0.2, 0.3]' as l2_distance FROM items;

-- Cosine Distance - measures angle between vectors (0 = identical, 2 = opposite)
SELECT embedding <=> '[0.1, 0.2, 0.3]' as cosine_distance FROM items;

-- Inner Product (Dot Product) - measures alignment
SELECT embedding <#> '[0.1, 0.2, 0.3]' as inner_product FROM items;
```

### 3. Database Schema Design

```sql
-- Basic document storage with embeddings
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(1536),  -- OpenAI text-embedding-3-small dimension
    metadata JSONB,          -- Additional structured data
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Index for fast similarity search
CREATE INDEX documents_embedding_idx 
ON documents USING ivfflat (embedding vector_cosine_ops) 
WITH (lists = 100);
```

## Implementation Guide

### Step 1: Basic Setup

```python
import os
import psycopg2
import openai
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI client
openai.api_key = os.getenv('OPENAI_API_KEY')

# Database connection
conn = psycopg2.connect(os.getenv('DATABASE_URL'))
cursor = conn.cursor()
```

### Step 2: Generate Embeddings

```python
def get_embedding(text, model="text-embedding-3-small"):
    """Generate embedding for given text."""
    try:
        response = openai.embeddings.create(
            model=model,
            input=text.replace("\n", " ")  # Clean text
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None

# Example usage
text = "PostgreSQL is a powerful open-source database"
embedding = get_embedding(text)
print(f"Embedding dimension: {len(embedding)}")
```

### Step 3: Store Documents

```python
def store_document(title, content, metadata=None):
    """Store document with its embedding."""
    try:
        # Generate embedding
        embedding = get_embedding(content)
        if not embedding:
            return None
        
        # Insert into database
        cursor.execute("""
            INSERT INTO documents (title, content, embedding, metadata)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (title, content, embedding, metadata))
        
        doc_id = cursor.fetchone()[0]
        conn.commit()
        return doc_id
    
    except Exception as e:
        print(f"Error storing document: {e}")
        conn.rollback()
        return None
```

### Step 4: Semantic Search

```python
def search_similar_documents(query, limit=5, threshold=0.8):
    """Find documents similar to the query."""
    try:
        # Generate query embedding
        query_embedding = get_embedding(query)
        if not query_embedding:
            return []
        
        # Search for similar documents
        cursor.execute("""
            SELECT 
                id,
                title,
                content,
                1 - (embedding <=> %s) as similarity,
                metadata
            FROM documents
            WHERE 1 - (embedding <=> %s) > %s
            ORDER BY embedding <=> %s
            LIMIT %s
        """, (query_embedding, query_embedding, threshold, query_embedding, limit))
        
        results = cursor.fetchall()
        return [
            {
                'id': row[0],
                'title': row[1],
                'content': row[2],
                'similarity': row[3],
                'metadata': row[4]
            }
            for row in results
        ]
    
    except Exception as e:
        print(f"Error searching documents: {e}")
        return []
```

## Examples

### Example 1: Document Search Engine

```python
# Store sample documents
documents = [
    ("Machine Learning Basics", "Introduction to neural networks and deep learning algorithms"),
    ("Database Optimization", "Techniques for improving PostgreSQL query performance"),
    ("Web Development", "Building modern web applications with React and Node.js"),
    ("Data Science", "Statistical analysis and machine learning for business insights")
]

for title, content in documents:
    doc_id = store_document(title, content)
    print(f"Stored document: {title} (ID: {doc_id})")

# Search for similar content
query = "artificial intelligence and neural networks"
results = search_similar_documents(query, limit=3)

print(f"\nSearch results for: '{query}'")
for result in results:
    print(f"- {result['title']} (Similarity: {result['similarity']:.3f})")
```

### Example 2: Content Recommendation System

```python
def recommend_content(document_id, num_recommendations=3):
    """Recommend similar content based on a document."""
    try:
        # Get the reference document's embedding
        cursor.execute("""
            SELECT title, embedding FROM documents WHERE id = %s
        """, (document_id,))
        
        result = cursor.fetchone()
        if not result:
            return []
        
        title, embedding = result
        
        # Find similar documents
        cursor.execute("""
            SELECT 
                id, title, content,
                1 - (embedding <=> %s) as similarity
            FROM documents
            WHERE id != %s
            ORDER BY embedding <=> %s
            LIMIT %s
        """, (embedding, document_id, embedding, num_recommendations))
        
        return cursor.fetchall()
    
    except Exception as e:
        print(f"Error generating recommendations: {e}")
        return []
```

### Example 3: Hybrid Search (Text + Vector)

```python
def hybrid_search(query, alpha=0.7):
    """Combine traditional text search with vector similarity."""
    query_embedding = get_embedding(query)
    
    cursor.execute("""
        SELECT 
            id, title, content,
            ts_rank(to_tsvector('english', content), plainto_tsquery('english', %s)) as text_score,
            1 - (embedding <=> %s) as vector_score,
            (
                %s * (1 - (embedding <=> %s)) + 
                %s * ts_rank(to_tsvector('english', content), plainto_tsquery('english', %s))
            ) as hybrid_score
        FROM documents
        WHERE 
            to_tsvector('english', content) @@ plainto_tsquery('english', %s)
            OR (1 - (embedding <=> %s)) > 0.3
        ORDER BY hybrid_score DESC
        LIMIT 10
    """, (query, query_embedding, alpha, query_embedding, 1-alpha, query, query, query_embedding))
    
    return cursor.fetchall()
```

## Performance Optimization

### 1. Index Configuration

```sql
-- IVFFlat Index (good for most use cases)
CREATE INDEX documents_embedding_ivfflat_idx 
ON documents USING ivfflat (embedding vector_cosine_ops) 
WITH (lists = 100);

-- HNSW Index (better for high-dimensional data, requires more memory)
CREATE INDEX documents_embedding_hnsw_idx 
ON documents USING hnsw (embedding vector_cosine_ops);

-- Analyze index usage
EXPLAIN (ANALYZE, BUFFERS) 
SELECT * FROM documents 
ORDER BY embedding <=> '[0.1, 0.2, ...]' 
LIMIT 10;
```

### 2. Batch Processing

```python
def batch_generate_embeddings(texts, batch_size=100):
    """Generate embeddings in batches for efficiency."""
    embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        try:
            response = openai.embeddings.create(
                model="text-embedding-3-small",
                input=batch
            )
            
            batch_embeddings = [data.embedding for data in response.data]
            embeddings.extend(batch_embeddings)
            
        except Exception as e:
            print(f"Error processing batch {i//batch_size + 1}: {e}")
            # Add None for failed embeddings
            embeddings.extend([None] * len(batch))
    
    return embeddings
```

### 3. Connection Pooling

```python
from psycopg2 import pool

# Create connection pool
connection_pool = psycopg2.pool.ThreadedConnectionPool(
    minconn=1,
    maxconn=20,
    host="localhost",
    database="vectordb",
    user="postgres",
    password="password"
)

def get_db_connection():
    return connection_pool.getconn()

def return_db_connection(conn):
    connection_pool.putconn(conn)
```

## Best Practices

### 1. Data Preprocessing

```python
import re
from html import unescape

def clean_text(text):
    """Clean and prepare text for embedding generation."""
    if not text:
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Unescape HTML entities
    text = unescape(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove very short or very long texts
    if len(text) < 10 or len(text) > 8000:
        return ""
    
    return text
```

### 2. Chunking Strategy

```python
def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into overlapping chunks for better search granularity."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind('.')
            if last_period > chunk_size * 0.8:  # If period is in last 20%
                end = start + last_period + 1
                chunk = text[start:end]
        
        chunks.append(chunk.strip())
        start = end - overlap
        
        if end >= len(text):
            break
    
    return chunks
```

### 3. Error Handling & Monitoring

```python
import logging
from functools import wraps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def retry_on_failure(max_retries=3, delay=1):
    """Decorator for retrying failed operations."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error(f"Function {func.__name__} failed after {max_retries} attempts: {e}")
                        raise
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(delay)
            return None
        return wrapper
    return decorator

@retry_on_failure(max_retries=3)
def robust_get_embedding(text):
    """Generate embedding with retry logic."""
    return get_embedding(text)
```

## Troubleshooting

### Common Issues

1. **Slow Queries**
   ```sql
   -- Check if index is being used
   EXPLAIN (ANALYZE, BUFFERS) 
   SELECT * FROM documents 
   ORDER BY embedding <=> '[...]' LIMIT 10;
   ```

2. **High Memory Usage**
   ```sql
   -- Monitor index size
   SELECT 
       schemaname, 
       tablename, 
       indexname, 
       pg_size_pretty(pg_relation_size(indexrelid)) as size
   FROM pg_stat_user_indexes 
   WHERE tablename = 'documents';
   ```

3. **API Rate Limits**
   ```python
   import time
   
   def rate_limited_embedding(text, delay=0.1):
       """Add delay between API calls to respect rate limits."""
       result = get_embedding(text)
       time.sleep(delay)
       return result
   ```

### Performance Tuning

```sql
-- Adjust PostgreSQL settings for vector workloads
-- In postgresql.conf:

shared_preload_libraries = 'vector'
max_connections = 200
shared_buffers = '256MB'
effective_cache_size = '1GB'
work_mem = '16MB'
maintenance_work_mem = '64MB'
```

## Advanced Use Cases

### 1. Multi-modal Embeddings

```python
def store_multimodal_content(title, text_content, image_url=None):
    """Store content with both text and image embeddings."""
    text_embedding = get_embedding(text_content)
    
    # Placeholder for image embedding (would use CLIP or similar)
    image_embedding = None
    if image_url:
        # image_embedding = get_image_embedding(image_url)
        pass
    
    cursor.execute("""
        INSERT INTO multimodal_documents 
        (title, text_content, text_embedding, image_url, image_embedding)
        VALUES (%s, %s, %s, %s, %s)
    """, (title, text_content, text_embedding, image_url, image_embedding))
```

### 2. Clustering Analysis

```python
def analyze_content_clusters(num_clusters=5):
    """Analyze document clusters using K-means."""
    cursor.execute("SELECT id, title, embedding FROM documents")
    docs = cursor.fetchall()
    
    # Convert to numpy array for clustering
    embeddings = np.array([doc[2] for doc in docs])
    
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    clusters = kmeans.fit_predict(embeddings)
    
    # Group documents by cluster
    cluster_groups = {}
    for i, (doc_id, title, _) in enumerate(docs):
        cluster_id = clusters[i]
        if cluster_id not in cluster_groups:
            cluster_groups[cluster_id] = []
        cluster_groups[cluster_id].append((doc_id, title))
    
    return cluster_groups
```

### 3. RAG (Retrieval-Augmented Generation)

```python
def generate_rag_response(question, context_limit=3):
    """Generate response using retrieved context."""
    # Find relevant documents
    relevant_docs = search_similar_documents(question, limit=context_limit)
    
    # Build context from retrieved documents
    context = "\n\n".join([doc['content'] for doc in relevant_docs])
    
    # Generate response using OpenAI (example)
    prompt = f"""
    Context: {context}
    
    Question: {question}
    
    Please answer the question based on the provided context.
    """
    
    # This would call OpenAI's chat completion API
    # response = openai.chat.completions.create(...)
    
    return {
        'answer': "Generated answer would go here",
        'sources': [doc['title'] for doc in relevant_docs],
        'confidence': min([doc['similarity'] for doc in relevant_docs])
    }
```

## Resources

### Documentation
- [PostgreSQL Official Docs](https://www.postgresql.org/docs/)
- [pgvector GitHub Repository](https://github.com/pgvector/pgvector)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

### Tutorials & Examples
- [pgvector Examples](https://github.com/pgvector/pgvector/tree/master/examples)
- [OpenAI Cookbook](https://github.com/openai/openai-cookbook)

### Tools & Libraries
- [LangChain](https://python.langchain.com/) - Framework for LLM applications
- [Weaviate](https://weaviate.io/) - Vector database alternative
- [Pinecone](https://www.pinecone.io/) - Managed vector database service

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Quick Start Commands

```bash
# 1. Start PostgreSQL with pgvector
docker run --name postgres-vector -e POSTGRES_PASSWORD=password -d pgvector/pgvector:pg15

# 2. Install Python dependencies
pip install psycopg2-binary openai python-dotenv numpy

# 3. Set up environment variables
export OPENAI_API_KEY="your_key_here"
export DATABASE_URL="postgresql://postgres:password@localhost:5432/postgres"

# 4. Initialize database
psql $DATABASE_URL -c "CREATE EXTENSION vector;"

# 5. Run your first embedding search!
```

Happy coding! 🚀