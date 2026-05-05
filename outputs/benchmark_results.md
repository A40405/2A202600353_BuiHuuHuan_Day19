# Benchmark Results

## Summary

- Questions: 20
- GraphRAG wins: 4
- FlatRAG wins: 3
- Ties: 13

## Results Table

| id | question | type | flat_rag_answer | graph_rag_answer | expected_keywords | flat_rag_score | graph_rag_score | winner | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | How is Microsoft connected to GitHub? | single-hop | GitHub is a proprietary developer platform that allows developers to create, store, manage, and share their code. It uses Git to provide distributed version control and GitHub itself provides access control, bug tracking, software feature r... | Microsoft is headquartered in Redmond. Source: Microsoft Corporation is an American multinational technology company headquartered in Redmond, Washington. The company became influential in the rise of personal computers through software lik... | Microsoft, GitHub, acquired | 0.6667 | 0.3333 | FlatRAG | ok |
| 2 | Which company owns YouTube and DeepMind? | multi-hop | DeepMind Technologies Limited, trading as Google DeepMind or simply DeepMind, is a British-American artificial intelligence (AI) research laboratory which serves as a subsidiary of Alphabet Inc. Founded in the UK in 2010, it was acquired by... | Alphabet Inc owns Google. Source: Google LLC is an American multinational technology corporation focused on information technology, online advertising, search engine technology, email, cloud computing, software, quantum computing, e-commerc... | Google, YouTube, DeepMind | 0.6667 | 0.3333 | FlatRAG | ok |
| 3 | What connects Amazon to Anthropic? | single-hop | Amazon.com, Inc. is an American multinational technology company engaged in e-commerce, cloud computing, online advertising, digital streaming, and artificial intelligence. Founded in 1994 by Jeff Bezos in Bellevue, Washington, the company ... | I don't know based on the provided context. | Amazon, Anthropic, invested | 0.3333 | 0.0 | FlatRAG | ok |
| 4 | Which founder connects OpenAI to SpaceX and Tesla? | multi-hop | I don't know based on the provided context. | I don't know based on the provided context. | Elon Musk, OpenAI, SpaceX, Tesla | 0.0 | 0.0 | Tie | ok |
| 5 | What company owns Instagram and WhatsApp? | multi-hop | The company that owns Instagram and WhatsApp is Meta Platforms. | Meta owns Instagram and WhatsApp. | Meta, Instagram, WhatsApp | 1.0 | 1.0 | Tie | ok |
| 6 | Which company acquired LinkedIn and GitHub? | multi-hop | I don't know based on the provided context. | Microsoft acquired LinkedIn and GitHub. | Microsoft, LinkedIn, GitHub | 0.0 | 1.0 | GraphRAG | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 7 | How are GitHub Copilot and OpenAI connected? | multi-hop | I don't know based on the provided context. | I don't know based on the provided context. | GitHub Copilot, OpenAI, GitHub | 0.0 | 0.0 | Tie | ok |
| 8 | Who founded Google? | single-hop | I don't know based on the provided context. | I don't know based on the provided context. | Larry Page, Sergey Brin, Google | 0.0 | 0.0 | Tie | ok |
| 9 | Who is CEO of Microsoft? | single-hop | I don't know based on the provided context. | I don't know based on the provided context. | Satya Nadella, Microsoft | 0.0 | 0.0 | Tie | ok |
| 10 | Which company developed AlphaGo and who owns that company? | multi-hop | I don't know based on the provided context. | DeepMind developed AlphaGo, and the company is owned by Alphabet Inc. | DeepMind, AlphaGo, Google | 0.0 | 0.6667 | GraphRAG | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 11 | Compare Google and Meta by naming two platforms each owns. | comparison | Meta owns Facebook and Instagram. Google owns YouTube and Google Search. | Google owns YouTube and DeepMind. Meta owns Facebook and Instagram. | Google, YouTube, DeepMind, Meta, Instagram, WhatsApp | 0.6667 | 0.8333 | GraphRAG | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 12 | How does Apple connect to OpenAI? | multi-hop | I don't know based on the provided context. | I don't know based on the provided context. | Apple, OpenAI, ChatGPT | 0.0 | 0.0 | Tie | ok |
| 13 | Which company founded by Jensen Huang developed CUDA? | single-hop | Nvidia Corporation is the company founded by Jensen Huang that developed CUDA. | Nvidia is the company founded by Jensen Huang that developed CUDA. | Nvidia, Jensen Huang, CUDA | 1.0 | 1.0 | Tie | ok |
| 14 | Which companies are connected through Azure AI and OpenAI models? | ambiguous | I don't know based on the provided context. | I don't know based on the provided context. | Microsoft, OpenAI, Azure AI | 0.0 | 0.0 | Tie | ok |
| 15 | Which company invested in OpenAI and owns GitHub? | multi-hop | Microsoft invested in OpenAI and owns GitHub. | Microsoft invested in OpenAI and owns GitHub. | Microsoft, OpenAI, GitHub | 1.0 | 1.0 | Tie | ok |
| 16 | Which cloud platform connects Amazon and Anthropic? | multi-hop | I don't know based on the provided context. | I don't know based on the provided context. | AWS, Amazon, Anthropic | 0.0 | 0.0 | Tie | ok |
| 17 | Who founded Anthropic and what did Anthropic develop? | single-hop | I don't know based on the provided context. | I don't know based on the provided context. | Dario Amodei, Daniela Amodei, Anthropic, Claude | 0.0 | 0.0 | Tie | ok |
| 18 | Compare Microsoft and Amazon by their AI investments. | comparison | I don't know based on the provided context. | Microsoft is headquartered in Redmond. Source: Microsoft Corporation is an American multinational technology company headquartered in Redmond, Washington. The company became influential in the rise of personal computers through software lik... | Microsoft, OpenAI, Amazon, Anthropic | 0.0 | 0.25 | GraphRAG | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 19 | Which companies are linked by Nvidia GPU infrastructure for Azure AI? | comparison | Nvidia Corporation is an American technology company headquartered in Santa Clara, California. The company develops graphics processing units (GPUs), systems on chips (SoCs), and application programming interfaces (APIs) for data science, h... | Nvidia is headquartered in Santa Clara. Source: Nvidia Corporation is an American technology company headquartered in Santa Clara, California. The company develops graphics processing units (GPUs), systems on chips (SoCs), and application p... | Nvidia, Microsoft, Azure AI | 0.3333 | 0.3333 | Tie | ok |
| 20 | Which founder links OpenAI with Tesla leadership? | multi-hop | OpenAI Global, LLC is an American artificial intelligence (AI) research organization consisting of a for-profit public benefit corporation (PBC) and a nonprofit foundation, headquartered in San Francisco. OpenAI developed the generative pre... | OpenAI is headquartered in San Francisco. Source: OpenAI Global, LLC is an American artificial intelligence (AI) research organization consisting of a for-profit public benefit corporation (PBC) and a nonprofit foundation, headquartered in ... | Elon Musk, OpenAI, Tesla | 0.3333 | 0.3333 | Tie | ok |

## Flat RAG Failure Cases

These rows are real benchmark outputs where Flat RAG missed expected keywords while GraphRAG answered better from 2-hop graph traversal. In offline mode this is recorded as retrieval miss / hallucination risk, not fabricated generated hallucination.

| id | question | type | flat_rag_score | graph_rag_score | notes |
| --- | --- | --- | --- | --- | --- |
| 6 | Which company acquired LinkedIn and GitHub? | multi-hop | 0.0 | 1.0 | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 10 | Which company developed AlphaGo and who owns that company? | multi-hop | 0.0 | 0.6667 | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 11 | Compare Google and Meta by naming two platforms each owns. | comparison | 0.6667 | 0.8333 | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |
| 18 | Compare Microsoft and Amazon by their AI investments. | comparison | 0.0 | 0.25 | GraphRAG benefits from 2-hop traversal; Flat RAG missed at least one expected keyword |

## Nhan xet

- GraphRAG thuong tot hon o cau hoi multi-hop vi no duyet quan he giua node.
- Flat RAG tot o cau hoi single-hop khi chunk chua truc tiep cau tra loi.
- Flat RAG de sai khi cau hoi can noi nhieu quan he tu nhieu doan khac nhau.
- Cac dong co notes 'Flat RAG missed...' la nhung case Flat RAG thieu keyword ky vong so voi GraphRAG.
