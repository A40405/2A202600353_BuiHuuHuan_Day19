# Lab Day 19: GraphRAG với Tech Company Corpus

**Sinh viên:** Bùi Hữu Huấn  
**MSV:** 2A202600353

Project này xây dựng một hệ thống GraphRAG hoàn chỉnh cho corpus về các công ty công nghệ. Bài nộp thể hiện rõ ba hướng triển khai graph backend:

- **NetworkX**: backend mặc định, chạy offline, dùng Matplotlib để xuất ảnh đồ thị.
- **Neo4j**: backend optional để lưu graph vào graph database và xem bằng Neo4j Browser.
- **NodeRAG**: backend optional/experimental, có wrapper thử import và fallback sang NetworkX nếu package/API không sẵn sàng.

Bản tối thiểu không cần OpenAI API key, Neo4j server hoặc NodeRAG. Nếu thiếu LLM, project dùng rule-based triple extraction. Flat RAG dùng ChromaDB local với local embedding nếu máy có model cache, và tự fallback sang TF-IDF nếu không có.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

Tuỳ chọn:

```bash
copy .env.example .env  # Windows
cp .env.example .env    # macOS/Linux
```

Retrieval config:

```env
RETRIEVAL_BACKEND=auto
VECTOR_STORE_BACKEND=auto
USE_OPENAI_EMBEDDINGS=false
LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL=text-embedding-3-small
```

`LOCAL_EMBEDDING_MODEL` là embedding model local cho Flat RAG. `VECTOR_STORE_BACKEND=auto` sẽ ưu tiên ChromaDB nếu đã cài. `EMBEDDING_MODEL` là OpenAI embedding model được khai báo trong `.env`, nhưng pipeline không gọi OpenAI embedding API trừ khi đặt `USE_OPENAI_EMBEDDINGS=true`.

## Run NetworkX Backend

NetworkX là backend mặc định và bắt buộc chạy offline:

```bash
python main.py --backend networkx
```

Output chính:

- `outputs/graph_networkx.png`
- `outputs/graph_triples.csv`

## Run Benchmark

```bash
python run_benchmark.py --backend networkx
```

## Real Web Data + Real OpenAI Embeddings

Crawl a source-attributed web corpus from Wikipedia summaries:

```bash
python crawl_web_corpus.py
```

Run demo with crawled corpus:

```bash
python main.py --backend networkx --corpus web
```

Run benchmark using real OpenAI embeddings in ChromaDB:

```bash
$env:RETRIEVAL_BACKEND="auto"
$env:VECTOR_STORE_BACKEND="chroma"
$env:USE_OPENAI_EMBEDDINGS="false"
$env:USE_LLM_EXTRACTION="false"
$env:USE_LLM_ANSWER="false"
python run_benchmark.py --backend networkx --corpus web
```

This uses local `LOCAL_EMBEDDING_MODEL` and ChromaDB. Turn on `USE_LLM_ANSWER=true` only if you also want OpenAI chat answers; benchmark will cost more tokens.

Benchmark so sánh Flat RAG và GraphRAG trên 20 câu hỏi, xuất:

- `outputs/benchmark_results.csv`
- `outputs/benchmark_results.md`
- `outputs/cost_report.md`

## Optional Neo4j Backend

Chạy Neo4j bằng Docker:

```bash
docker run --name neo4j-lab19 -p7474:7474 -p7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest
```

Cấu hình `.env`:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=password
```

Chạy:

```bash
python main.py --backend neo4j
```

Nếu thiếu config hoặc server chưa chạy, project chỉ warning và không crash.

### How To Visualize Graph In Neo4j Browser

Mở `http://localhost:7474`, đăng nhập bằng user/password đã cấu hình, rồi chạy:

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
LIMIT 100;
```

## Optional NodeRAG Backend

NodeRAG là framework GraphRAG all-in-one giúp đóng gói nhiều bước như indexing, graph retrieval và answer generation. Trong project này, NodeRAG được đặt ở mức experimental vì API/package có thể khác nhau giữa các phiên bản.

Chạy thử:

```bash
python main.py --backend noderag
```

Nếu import `noderag` thất bại hoặc API không tương thích, wrapper sẽ fallback sang NetworkX và ghi warning. NetworkX được chọn làm backend mặc định vì dễ chạy offline, dễ debug thuật toán BFS, và dễ xuất ảnh bằng Matplotlib cho bài lab.

## Pipeline

Corpus chính là `data/tech_company_corpus.jsonl` để lưu dữ liệu có cấu trúc theo `id/company/topic/text/relations/difficulty`. File `data/tech_company_corpus.txt` vẫn được giữ như bản plain-text export vì đề gốc yêu cầu có file `.txt`.

```text
Corpus -> Triple Extraction -> Deduplication -> Graph Construction -> 2-hop Retrieval -> Textualization -> Answer Generation
Corpus -> Chunking -> ChromaDB/Faiss-style Vector Search -> Answer Generation
```

## Flat RAG vs GraphRAG

Flat RAG tìm chunk văn bản gần câu hỏi nhất bằng ChromaDB local với sentence-transformer embeddings nếu có model cache; nếu không có thì dùng TF-IDF. Cách này tốt khi câu trả lời nằm nguyên trong một đoạn.

GraphRAG trích triple `(subject, relation, object)`, xây graph, tìm entity trong câu hỏi, duyệt BFS 2-hop, textualize subgraph và trả lời. Cách này tốt hơn với câu hỏi multi-hop như “company nào vừa đầu tư OpenAI vừa sở hữu GitHub?”.

## Output Files

- `outputs/graph_networkx.png`: ảnh knowledge graph từ NetworkX/Matplotlib.
- `outputs/graph_triples.csv`: triples đã extract.
- `outputs/benchmark_results.csv`: bảng benchmark 20 câu.
- `outputs/benchmark_results.md`: bảng benchmark và nhận xét.
- `outputs/cost_report.md`: thời gian, số node/edge/triple, token usage/cost note.
- `outputs/cost_report.md`: cũng ghi retrieval mode, vector store backend, embedding model và embedding dimension.
- `LAB19_REPORT.md`: báo cáo nghiên cứu và phân tích.

## Troubleshooting

- Thiếu OpenAI API key: không sao, project dùng rule-based fallback.
- Neo4j không hiện gì: chỉ backend `neo4j` mới ghi vào Neo4j; backend mặc định là NetworkX local.
- NodeRAG lỗi import: wrapper tự fallback sang NetworkX.
- `matplotlib` thiếu: chạy lại `pip install -r requirements.txt`.
