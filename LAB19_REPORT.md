# LAB DAY 19 REPORT: GraphRAG với Tech Company Corpus

**Sinh viên:** Bùi Hữu Huấn  
**MSV:** 2A202600353

## 1. Mục tiêu bài học

Bài lab xây dựng một pipeline GraphRAG cho corpus về các công ty công nghệ. Mục tiêu là trích xuất thực thể và quan hệ từ văn bản thô, chuyển thành triples, xây knowledge graph, truy vấn multi-hop bằng graph traversal, rồi so sánh với Flat RAG dùng vector search.

## 2. Nghiên cứu lý thuyết

### 2.1 Entity Extraction là gì?

Entity Extraction là bước nhận diện các thực thể quan trọng trong văn bản, ví dụ `OpenAI`, `Microsoft`, `Sam Altman`, `GitHub`. Trong graph, entity thường trở thành node. Attribute là thông tin mô tả node, ví dụ năm thành lập hoặc confidence của edge. Một node có thể có nhiều attribute, nhưng node biểu diễn đối tượng có thể liên kết với node khác.

Ví dụ: trong câu “OpenAI was founded by Sam Altman in 2015”, `OpenAI` và `Sam Altman` là entity/node; `2015` có thể là object của quan hệ `FOUNDED_IN` hoặc attribute tuỳ thiết kế.

### 2.2 Relation Extraction là gì?

Relation Extraction là bước tìm quan hệ giữa các entity và chuẩn hoá thành triple:

```text
(subject, relation, object)
```

Ví dụ:

```text
(OpenAI, FOUNDED_BY, Sam Altman)
(Microsoft, INVESTED_IN, OpenAI)
(GitHub, ACQUIRED_BY, Microsoft)
```

Triple giúp chuyển văn bản phi cấu trúc thành graph có thể truy vấn.

### 2.3 Vì sao Deduplication quan trọng?

Deduplication giúp tránh tạo nhiều node hoặc edge trùng nhau. Nếu corpus có `OpenAI`, `Open AI`, `OpenAI Inc.`, hệ thống có thể tạo ba node khác nhau cho cùng một thực thể nếu không chuẩn hoá. Điều này làm BFS bị thiếu đường đi, benchmark sai và hình graph rối. Project này dedup triple bằng key lowercase `(subject, relation, object)` và dùng danh sách known entities để giảm capture nhiễu từ regex.

### 2.4 BFS khác Vector Search như thế nào?

BFS/graph traversal đi theo các cạnh trong graph. Khi hỏi câu multi-hop, hệ thống bắt đầu từ entity chính rồi duyệt các node lân cận trong phạm vi 2-hop để tìm chuỗi quan hệ.

Vector search tìm đoạn văn gần câu hỏi nhất theo embedding hoặc TF-IDF. Nó không hiểu rõ cấu trúc quan hệ; nếu bằng chứng nằm rải ở nhiều đoạn, Flat RAG dễ trả lời thiếu hoặc lấy nhầm đoạn gần về từ vựng.

### 2.5 So sánh NetworkX, Neo4j, NodeRAG

| Công cụ | Vai trò | Ưu điểm | Nhược điểm | Dùng trong project |
|---|---|---|---|---|
| NetworkX | Prototype graph offline trong Python | Dễ cài, dễ debug BFS, dùng Matplotlib xuất ảnh nhanh | Không phải database, không tối ưu cho graph lớn | Backend mặc định, bắt buộc chạy offline |
| Neo4j | Graph database công nghiệp dùng Cypher | Lưu trữ bền vững, query mạnh, Browser/Bloom trực quan | Cần server, Docker/Desktop, cấu hình URI/user/password | Optional backend, skip nếu thiếu config |
| NodeRAG | Framework GraphRAG all-in-one | Có thể đóng gói indexing/retrieval/answering nhanh | API/package có thể thay đổi, không ổn định bằng NetworkX cho lab offline | Experimental wrapper, fallback sang NetworkX |

NetworkX được chọn làm mặc định vì đáp ứng tiêu chí chạy local không phụ thuộc dịch vụ ngoài. Neo4j phù hợp khi cần trực quan hóa và query graph bằng Cypher. NodeRAG phù hợp để thử hướng framework all-in-one, nhưng trong bài này để optional để không làm hỏng nghiệm thu.

## 3. Thiết kế hệ thống

Pipeline chính:

```text
Corpus -> Triple Extraction -> Deduplication -> Graph Construction -> 2-hop Retrieval -> Textualization -> Answer Generation
```

Pipeline baseline:

```text
Corpus -> Chunking -> ChromaDB/Faiss-style Vector Search -> Extractive Answer
```

GraphRAG nhận câu hỏi, extract entity, tìm node tương ứng, duyệt BFS 2-hop qua backend, textualize các triple, rồi trả lời bằng LLM nếu có hoặc template offline nếu không.

Corpus chính của project là `data/tech_company_corpus.jsonl` để dữ liệu có cấu trúc rõ hơn plain text: mỗi record có `id`, `company`, `topic`, `text`, `relations`, `difficulty`. File `data/tech_company_corpus.txt` được giữ lại như bản export plain-text vì đề/spec yêu cầu có file `.txt`.

Flat RAG dùng `RETRIEVAL_BACKEND=auto`. Nếu máy có `sentence-transformers`, model cache `sentence-transformers/all-MiniLM-L6-v2`, và `chromadb`, hệ thống dùng ChromaDB local với embedding 384 chiều để retrieve chunk. Nếu ChromaDB hoặc model local không khả dụng, hệ thống fallback sang numpy cosine hoặc `sklearn.TfidfVectorizer`. OpenAI embedding model `text-embedding-3-small` chỉ là cấu hình tham khảo trong offline mode và không bị gọi API.

Project cũng có chế độ dữ liệu thật: `crawl_web_corpus.py` crawl Wikipedia summary cho các công ty công nghệ và ghi `data/web_tech_company_corpus.jsonl` kèm `source_url`. Theo cấu hình mặc định, Flat RAG vẫn dùng local embedding model `sentence-transformers/all-MiniLM-L6-v2` và lưu vector vào ChromaDB local. OpenAI embeddings chỉ chạy nếu bật riêng `USE_OPENAI_EMBEDDINGS=true`.

## 4. Cài đặt

Các module chính:

- `src/extraction/triple_extractor.py`: class `TripleExtractor`, hỗ trợ LLM nếu có API key và rule-based fallback.
- `src/extraction/entity_extractor.py`: exact match và fuzzy matching entity trong câu hỏi.
- `src/graph_backends/base.py`: interface chung cho backend.
- `src/graph_backends/networkx_backend.py`: backend mặc định bằng `nx.MultiDiGraph`.
- `src/graph_backends/neo4j_backend.py`: adapter Neo4j optional, dùng Cypher `MERGE`.
- `src/graph_backends/noderag_backend.py`: wrapper NodeRAG optional, fallback sang NetworkX.
- `src/rag/flat_rag.py`: Flat RAG bằng ChromaDB local + sentence-transformer embeddings nếu có, fallback TF-IDF.
- `src/rag/graph_rag.py`: GraphRAG traversal 2-hop.
- `src/rag/textualizer.py`: chuyển triple thành câu tiếng Anh ngắn.
- `src/evaluation/benchmark.py`: chạy benchmark 20 câu.
- `src/evaluation/metrics.py`: keyword match score.

## 5. Kết quả benchmark

Kết quả chi tiết nằm tại:

```text
outputs/benchmark_results.md
outputs/benchmark_results.csv
```

Benchmark có 20 câu gồm single-hop, multi-hop, ambiguous, comparison và các câu dễ làm Flat RAG thiếu thông tin.

## 6. Phân tích Flat RAG vs GraphRAG

Một số nhóm case đáng chú ý:

- Câu “Which company invested in OpenAI and owns GitHub?” cần nối hai quan hệ `Microsoft -> INVESTED_IN -> OpenAI` và `Microsoft -> OWNS -> GitHub`. GraphRAG có lợi thế vì duyệt 2-hop quanh Microsoft/OpenAI/GitHub.
- Câu “Which company owns YouTube and DeepMind?” cần gom hai edge ownership cùng chủ thể `Google`. Flat RAG có thể chỉ lấy một đoạn về YouTube hoặc DeepMind.
- Câu so sánh “Compare Microsoft and Amazon by their AI investments” cần lấy hai facts từ hai vùng corpus khác nhau: Microsoft đầu tư OpenAI, Amazon đầu tư Anthropic. GraphRAG gom facts theo node tốt hơn.

Flat RAG đủ tốt với câu single-hop khi một chunk chứa trực tiếp đáp án, ví dụ CEO hoặc founder. GraphRAG tốt hơn khi câu hỏi cần nối nhiều cạnh hoặc so sánh nhiều entity.

## 7. Chi phí và thời gian

Chi tiết nằm trong:

```text
outputs/cost_report.md
```

Bản mặc định không dùng LLM nên token usage là `N/A` và cost note ghi `LLM disabled, rule-based fallback used`. Khi bật OpenAI, `LLMClient` sẽ cộng token usage trả về từ API.

## 8. Kết luận

GraphRAG nên dùng khi dữ liệu có nhiều quan hệ rõ ràng và câu hỏi cần multi-hop reasoning, ownership, founder, investment hoặc comparison. Flat RAG đủ tốt khi câu trả lời nằm nguyên trong một đoạn văn và không cần nối quan hệ. Với bài lab này, NetworkX là lựa chọn mặc định để đảm bảo chạy offline, Neo4j là lựa chọn trực quan hóa/chuyên nghiệp, còn NodeRAG là hướng thử nghiệm framework all-in-one.
