# LAB DAY 19 REPORT: GraphRAG với Tech Company Corpus

**Sinh viên:** Bùi Hữu Huấn  
**MSV:** 2A202600353  
**Backend chính:** NetworkX  
**Corpus:** `data/tech_company_corpus.jsonl`

## 1. Mục tiêu

Bài lab xây dựng một pipeline GraphRAG cho corpus về các công ty công nghệ. Hệ thống đọc văn bản, trích xuất các quan hệ dạng triple, xây knowledge graph, truy vấn graph theo 2-hop traversal, sau đó so sánh với Flat RAG dùng embedding local.

Mục tiêu chính:

- Biến dữ liệu văn bản thành knowledge graph gồm node và edge.
- Dùng graph traversal để trả lời câu hỏi single-hop và multi-hop.
- So sánh GraphRAG với Flat RAG trên cùng bộ benchmark.
- Theo dõi thời gian chạy, token usage và backend retrieval.

## 2. Cấu hình chạy

Cấu hình `.env` dùng cho lần chạy cuối:

```env
LLM_PROVIDER=github
OPENAI_MODEL=gpt-4o-mini
USE_LLM_EXTRACTION=false
USE_LLM_ANSWER=true
USE_OPENAI_EMBEDDINGS=false
RETRIEVAL_BACKEND=auto
VECTOR_STORE_BACKEND=auto
EMBEDDING_MODEL=text-embedding-3-small
LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Ý nghĩa quan trọng:

- `USE_LLM_EXTRACTION=false`: không dùng API để trích xuất triples. Graph được tạo bằng rule-based extractor.
- `USE_LLM_ANSWER=true`: chỉ dùng API ở bước sinh câu trả lời cuối.
- `USE_OPENAI_EMBEDDINGS=false`: không gọi OpenAI embedding API.
- Flat RAG dùng local model `sentence-transformers/all-MiniLM-L6-v2`.
- `EMBEDDING_MODEL=text-embedding-3-small` chỉ là cấu hình cho OpenAI embedding, nhưng không được gọi trong lần chạy này.

Trong log benchmark có các request đến:

```text
https://models.inference.ai.azure.com/chat/completions
```

Đây là các request chat completion của GitHub Models cho bước trả lời cuối. Phần extract triples và embedding không dùng API.

## 3. Thứ tự chạy thật sự

### 3.1 `python main.py`

Luồng demo chính:

```text
Load corpus
-> Rule-based triple extraction
-> Save graph_triples.csv
-> Build NetworkX graph
-> Visualize graph_networkx.png
-> Retrieve graph facts
-> Call chat model only for final answers
```

File chính:

- `main.py`: entrypoint demo GraphRAG.
- `src/data_loader.py`: đọc `.jsonl`, `.json`, `.txt`.
- `src/extraction/triple_extractor.py`: trích xuất triples bằng rule-based fallback.
- `src/graph_backends/networkx_backend.py`: build graph bằng `nx.MultiDiGraph`.
- `src/rag/graph_rag.py`: retrieve 2-hop neighborhood và trả lời.
- `src/llm_client.py`: gọi chat model khi `USE_LLM_ANSWER=true`.

### 3.2 `python run_benchmark.py`

Luồng benchmark:

```text
Load corpus + benchmark questions
-> Rule-based triple extraction
-> Build NetworkX graph
-> Build Flat RAG local embedding index
-> Run FlatRAG and GraphRAG for 20 questions
-> Save CSV, Markdown, cost report
```

Flat RAG trong lần chạy này dùng:

```text
sentence-transformers/all-MiniLM-L6-v2
ChromaDB ephemeral collection
384-dimensional embeddings
```

## 4. Dữ liệu và graph

Corpus gồm 16 paragraph từ `data/tech_company_corpus.jsonl`, mỗi dòng là một JSON record có thông tin công ty, topic, text và source URL. File này là bản canonical theo tên đề bài "Tech Company Corpus"; `data/tech_company_corpus.txt` là bản plain-text export tương ứng.

Kết quả graph:

| Metric | Value |
|---|---:|
| Corpus paragraphs | 16 |
| Triples extracted | 37 |
| Graph nodes | 41 |
| Graph edges | 37 |

Phân bố relation trong graph:

| Relation | Count |
|---|---:|
| OWNS | 11 |
| FOUNDED_BY | 10 |
| HEADQUARTERED_IN | 9 |
| FOUNDED_IN | 3 |
| ACQUIRED_IN | 2 |
| ACQUIRED_BY | 1 |
| FOUNDED_ON | 1 |

Các file output liên quan:

```text
outputs/graph_triples.csv
outputs/graph_networkx.png
```

## 5. Flat RAG vs GraphRAG

### Flat RAG

Flat RAG retrieve trực tiếp các đoạn văn bản gần câu hỏi nhất. Trong lần chạy cuối, Flat RAG dùng local SentenceTransformer và ChromaDB:

```text
Retrieval mode: chroma_local_sentence_transformers
Vector store backend: chromadb_ephemeral
Embedding model: sentence-transformers/all-MiniLM-L6-v2
Embedding dimension: 384
```

Ưu điểm:

- Tốt khi câu trả lời nằm trong một chunk duy nhất.
- Không cần graph schema.
- Dễ mở rộng với dữ liệu thô.

Hạn chế:

- Dễ thiếu thông tin khi câu hỏi cần nối nhiều quan hệ từ nhiều đoạn khác nhau.
- Không biểu diễn rõ relation như `OWNS`, `ACQUIRED_BY`, `FOUNDED_BY`.

### GraphRAG

GraphRAG retrieve bằng cách tìm entity trong câu hỏi, map vào node graph, sau đó lấy các edge trong vùng 2-hop.

Ưu điểm:

- Tốt hơn với câu hỏi ownership, acquisition, founder và multi-hop.
- Context đưa vào LLM ngắn và có cấu trúc hơn.
- Ít phụ thuộc vào việc một chunk có chứa đủ toàn bộ câu trả lời.

Hạn chế:

- Phụ thuộc chất lượng triple extraction.
- Nếu corpus thiếu relation, GraphRAG cũng không thể trả lời đúng.
- Rule-based extractor chưa bao phủ hết các relation phức tạp như investment, CEO, product integration.

## 6. Kết quả benchmark

Benchmark gồm 20 câu hỏi.

| Metric | Value |
|---|---:|
| Questions | 20 |
| GraphRAG wins | 4 |
| FlatRAG wins | 3 |
| Ties | 13 |
| Average FlatRAG score | 0.3000 |
| Average GraphRAG score | 0.3542 |

Điểm trung bình theo loại câu hỏi:

| Type | FlatRAG | GraphRAG |
|---|---:|---:|
| ambiguous | 0.0000 | 0.0000 |
| comparison | 0.3333 | 0.4722 |
| multi-hop | 0.3000 | 0.4333 |
| single-hop | 0.3333 | 0.2222 |

GraphRAG cải thiện rõ nhất ở nhóm multi-hop. Đây là nhóm câu hỏi cần nối nhiều relation thay vì chỉ lấy một đoạn văn bản gần nhất.

Các case GraphRAG thắng:

| ID | Question | FlatRAG | GraphRAG |
|---:|---|---:|---:|
| 6 | Which company acquired LinkedIn and GitHub? | 0.0000 | 1.0000 |
| 10 | Which company developed AlphaGo and who owns that company? | 0.0000 | 0.6667 |
| 11 | Compare Google and Meta by naming two platforms each owns. | 0.6667 | 0.8333 |
| 18 | Compare Microsoft and Amazon by their AI investments. | 0.0000 | 0.2500 |

Chi tiết nằm trong:

```text
outputs/benchmark_results.md
outputs/benchmark_results.csv
```

## 7. Phân tích một số câu hỏi

### ID 6: Which company acquired LinkedIn and GitHub?

Flat RAG trả lời không đủ thông tin. GraphRAG lấy được các relation quanh Microsoft, LinkedIn và GitHub nên trả lời:

```text
Microsoft acquired LinkedIn and GitHub.
```

Đây là ví dụ tốt cho multi-hop graph retrieval, vì câu hỏi cần gom thông tin từ nhiều entity.

### ID 10: Which company developed AlphaGo and who owns that company?

Flat RAG không tìm được đủ context. GraphRAG nối được:

```text
DeepMind -> developed -> AlphaGo
Alphabet Inc / Google -> owns -> DeepMind
```

Kết quả GraphRAG có điểm cao hơn dù chưa hoàn toàn khớp mọi keyword kỳ vọng.

### ID 11: Compare Google and Meta by naming two platforms each owns.

GraphRAG retrieve được các ownership edge của Google và Meta nên trả lời đầy đủ hơn Flat RAG. Đây là dạng comparison, cần gom facts từ nhiều node.

## 8. Chi phí và thời gian

Kết quả từ `outputs/cost_report.md`:

| Metric | Value |
|---|---:|
| Indexing time seconds | 18.0116 |
| Benchmark time seconds | 193.8189 |
| Average Flat RAG query seconds | 3.6386 |
| Average GraphRAG query seconds | 6.0522 |
| Graph construction token usage | 0 |
| Chat prompt tokens | 16779 |
| Chat completion tokens | 327 |
| Total token usage | 17106 |
| Estimated GitHub Models cost USD | $0.002713 |

Lưu ý:

- Graph construction không tốn token API vì triple extraction chạy offline/rule-based.
- Token usage 17106 đến từ bước answer generation trong benchmark vì `USE_LLM_ANSWER=true`.
- Estimated cost được tính từ usage GitHub Models API trả về: `16779 * 0.15 / 1,000,000 + 327 * 0.60 / 1,000,000 = $0.002713`.
- Đây là cost ước tính theo metered pricing; thực tế có thể thấp hơn nếu request nằm trong quota miễn phí/rate-limited của GitHub Models.
- Các request bị `429 Too Many Requests` hoặc fallback offline không có usage thành công thì không được tính vào cost.
- Triple extraction không dùng LLM vì `USE_LLM_EXTRACTION=false`.
- Embedding không dùng OpenAI API vì `USE_OPENAI_EMBEDDINGS=false`.
- Log có `429 Too Many Requests`, nhưng SDK đã retry và benchmark hoàn tất thành công.

## 9. Nhận xét về lỗi và giới hạn

Một số câu hỏi vẫn có score 0 cho cả hai phương pháp, ví dụ:

- Amazon và Anthropic investment.
- OpenAI liên quan SpaceX/Tesla qua founder.
- CEO của Microsoft.
- Azure AI và Nvidia infrastructure.

Nguyên nhân chính là corpus web hiện tại chưa có đủ facts hoặc rule-based extractor chưa trích xuất được các relation đó. GraphRAG chỉ mạnh khi graph có edge đúng; nếu thiếu edge thì retrieval không thể tạo ra evidence phù hợp.

Để cải thiện:

- Bổ sung corpus có explicit relation về investment, CEO, product integration.
- Thêm regex/rule cho các mẫu như `invested`, `CEO`, `developed`, `launched`, `integrated`.
- Chuẩn hóa entity tốt hơn, ví dụ `Alphabet Inc.` và `Google`, `Google DeepMind` và `DeepMind`.
- Giảm số lần gọi API khi benchmark bằng cache answer hoặc chạy offline answer cho lần thử nghiệm nhanh.

## 10. Kết luận

Kết quả benchmark cho thấy GraphRAG phù hợp hơn Flat RAG ở các câu hỏi multi-hop và comparison. Flat RAG vẫn hữu ích cho các câu hỏi single-hop khi câu trả lời nằm gọn trong một chunk. Tuy nhiên, với bài toán cần hiểu quan hệ giữa công ty, founder, sản phẩm, acquisition và ownership, graph traversal giúp retrieve context có cấu trúc và chính xác hơn.

Trong lần chạy cuối, hệ thống đã đạt:

- 37 triples từ 16 paragraph.
- 41 graph nodes và 37 graph edges.
- GraphRAG thắng 4 case, FlatRAG thắng 3 case, 13 tie.
- GraphRAG average score 0.3542, cao hơn FlatRAG 0.3000.
- API chỉ được dùng cho bước trả lời cuối, không dùng cho extraction hoặc embeddings.

Vì vậy, thiết kế hiện tại đáp ứng mục tiêu lab: xây được pipeline GraphRAG offline cho indexing, dùng local embedding cho Flat RAG baseline, và chỉ dùng LLM API ở bước final answer để tạo câu trả lời tự nhiên từ context đã retrieve.
