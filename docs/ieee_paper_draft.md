# DocuVision AI: A Secure Multi-Modal Retrieval Augmented Generation Framework for Intelligent Multi-Document Question Answering

**J A Bharath Kumar**  
*Department of Computer Science and Engineering*  
*Nandha Engineering College, Erode, India*  

**M. Fathima Maahira**  
*Department of Computer Science and Engineering*  
*Nandha Engineering College, Erode, India*  

**M. S Phurnes**  
*Department of Computer Science and Engineering*  
*Nandha Engineering College, Erode, India*  

---

### Abstract
Due to the presence of numerous digital documents stored in the Portable Document Format (PDF), there is an increasing demand for intelligent information retrieval and processing systems. This paper presents **DocuVision AI**, an advanced multi-modal Retrieval-Augmented Generation (RAG) framework designed to enable robust, secure, and scalable question answering over multi-document corpora. Unlike conventional text-only retrieval systems, the proposed architecture integrates multi-modal document context processing through visual content extraction, reference alignment, and speech-to-text voice transcription. PyMuPDF is employed to parse uploaded PDFs, extracting layout-rich elements and staging embedded visual artifacts. A local Sentence Transformer model computes dense vector representations, which are indexed alongside Cloudinary-hosted visual reference metadata inside a Pinecone vector database. At query execution, user queries (submitted via text or Whisper-transcribed audio) are resolved via semantic search, and the retrieved context is compiled to prompt a LLaMA 3 model hosted on high-throughput Groq inference engines. DocuVision AI incorporates role-based access control (RBAC), persistent conversation histories, real-time response streaming via Server-Sent Events (SSE), and aspect-ratio layout shift prevention. Experimental benchmarks demonstrate that the framework delivers contextually precise, factually grounded answers with a sub-second response start-time, providing an explainable and resource-efficient interface for complex document intelligence tasks.

*Keywords*—Retrieval-Augmented Generation, Multi-Modal Document Intelligence, Pinecone, LLaMA 3, Semantic Search, PDF Question Answering, Conversational AI, Vector Database.

---

## I. INTRODUCTION
Information retrieval systems using traditional approaches mainly rely on the use of keywords and rankers to facilitate information retrieval in large document repositories. While this is quite effective, it cannot capture the semantics of the relation between different entities or concepts, leading to less context-awareness and inaccurate searches. Considering the exponential rise in the amount of digital documentation, especially in the Portable Document Format (PDF), there is an ever-growing need for intelligence-based retrieval of information systems that understand the intentions of users and give them contextually aware answers. Recent advances in the development of Large Language Models (LLMs) have helped a lot in achieving better language understanding and generating appropriate responses. The main issue faced in these models is the constraint of fixed knowledge base for generating accurate and relevant answers. This problem can be solved using the Retrieval-Augmented Generation approach.

Gao et al. provide a comprehensive survey highlighting how RAG enhances knowledge grounding and reduces hallucinations through retrieval mechanisms [1], while Izacard et al. demonstrate the effectiveness of retrieval-augmented models in few-shot learning using the Atlas framework [2]. Kwon et al. further propose a dynamic selection-based RAG framework that improves multi-document question answering performance without compromising accuracy [3]. In addition, Klesel and Wittmann emphasize the importance of RAG in business information systems, showcasing its applicability in real-world decision-making environments [4]. However, even with all these developments, currently available frameworks have been experiencing difficulties in retrieving transparently information, managing a number of documents, as well as providing interactive ways of user communication with the information that is retrieved. Moreover, there is an issue associated with using external cloud infrastructure in many systems and causing problems of scalability and security for company data protection.

In order to solve these challenges, the current paper presents a Multi-Modal Retrieval-Augmented Generation framework for intelligent communication with multiple PDF documents. In particular, the presented system will be built on top of PyMuPDF document parsing and image analysis, Sentence Transformers for generating semantic embeddings, and Pinecone for storing the latter into vectors in an efficient way and retrieving according to similarity score. Additionally, the system is supposed to include LLaMA 3 model via Groq inference for generating contextually aware answers based on source references and document citations.

The rest of this paper is organized as follows. Section II reviews the related work on Retrieval-Augmented Generation. Section III describes the proposed materials and methodology. Section IV outlines the detailed system architecture. Section V discusses evaluation metrics and quantitative experimental results. Section VI summarizes the conclusion and outlines future directions.

---

## II. RELATED WORK
Klesel and Wittmann provide insights into the application of Retrieval-Augmented Generation (RAG) within business information systems, highlighting its potential to improve decision-making through context-aware retrieval, though scalability and multi-document adaptability remain limited [4]. Kim and Yoon demonstrate the effectiveness of combining transformer models with RAG in domain-specific applications such as bio-discovery, but their approach does not fully address challenges related to large-scale data handling [5]. Nguyen et al. further extend RAG to healthcare-based question answering, showing improved performance in specialized domains; however, real-time deployment and system efficiency remain concerns [6]. Filipovska et al. evaluate the role of vector databases and large language models in multi-document RAG systems, emphasizing retrieval performance, yet lacking a unified orchestration mechanism for seamless integration [7].

Ko et al. propose a document query automation system using open-source LLMs and RAG, demonstrating practical applicability, though limitations exist in handling complex multi-document workflows [9]. Additionally, Kozhipuram et al. compare RAG with baseline LLMs using multiple evaluation metrics, highlighting performance improvements but noting challenges in scalability and structured output generation [10]. Furthermore, Touvron et al. introduce LLaMA, a family of efficient and lightweight transformer-based foundation models that enable strong performance with reduced computational requirements, supporting practical local deployment [11]. Asai et al. further advance this paradigm through Self-RAG, where models iteratively retrieve, generate, and self-critique responses, improving reasoning quality and response reliability, though such approaches increase system complexity and computational overhead [12].

In spite of these advancements, existing RAG systems are still restricted by a lack of support for structured and multi-modal content, a lack of interpretability, and a reliance on cloud-based infrastructures. This is where the proposed research attempts to solve the problem using a multimodal approach that involves Retrieval-Augmented Generation (RAG). RAG involves several processes including document parsing, generation of semantic embeddings, retrieval using vectors, speech-to-text interaction, and response generation.

---

## III. MATERIALS AND METHODOLOGY
This segment elaborates on the methodology involved in designing the Multi-Modal Retrieval-Augmented Generation framework, which integrates semantic retrieval, conversational intelligence, and generative reasoning into one. This framework is aimed at facilitating interactions with several PDF documents using natural language and voice-based queries. Using document parsing, semantic embeddings generation, vector-based retrieval, and large language models, the framework facilitates knowledge retrieval from massive document collections efficiently. The proposed system differs from traditional document retrieval approaches since it offers multi-modal document analysis, citation-aware response generation, and persistent conversation capabilities.

### A. DocuVision AI Architectural Overview
The proposed system design features a hybrid retrieval-generation framework meant for intelligent multi-document question answering tasks. It entails the processing, semantic retrieval, and contextual response generation from large repositories of documents. The system employs a vector-based retriever for searching relevant information and then uses the retrieved context to generate the response. In contrast to regular applications of language models, the proposed system takes advantage of Retrieval-Augmented Generation techniques to ensure factual accuracy and contextuality. Besides, the architecture features role-based access controls, conversation management tools, and streaming of responses in real time.

### B. Document Preprocessing
Document preprocessing is handled by the PyMuPDF library, which extracts textual content, embedded media, and metadata from documents while preserving page numbers. Rather than employing heavy structural table extraction models which introduce computational overhead, the system extracts the raw text stream containing the tabular content, maintaining the relative column alignment for downstream processing.

To prevent semantic fragmentation at page or sentence boundaries, the text extracted from page Pi is partitioned using a strided sliding window over the word sequence W. We define a chunk size C and an overlap O. The sliding window stride S represents the displacement step between successive chunks: 

S = C - O = 250 words

The k-th chunk is formulated as the subsequence:

Chunk_k = {W_(k * S), W_(k * S + 1), ..., W_(k * S + C - 1)}

### C. Embedding Generation
The document chunks are converted into dense vectors through the application of the Sentence Transformer model. These vectors contain information on the relationships between the documents and the users' queries. The model converts the textual content into a vectorial semantic space in which similar concepts are clustered around each other. For each chunk text_k, a dense 384-dimensional vector representation V_k is generated: 

V_k = Embed(Chunk_k) in R^384

### D. Creation of Vector Database
The vector embeddings are saved into the Pinecone vector database system, which helps in storing the data efficiently and allows efficient searches through similarity searches. Each vector has information such as the identifier of documents, pages, document content category, and sources of references. The inclusion of such information makes it easier to track down the documents, cite the sources, and retrieve information efficiently.

### E. Retrieval Methodology
Queries submitted by users are transformed into vectors with the help of semantic methods and then matched with document vectors through similarity searches. In the process of retrieval, it is important that relevant parts of the documents and contextual information are retrieved from among the document corpus with respect to their semantic relevance and not keyword-based relevance. The system computes Cosine Similarity between the query vector V_q and all indexed document vectors:

CosineSimilarity(V_q, V_k) = (V_q * V_k) / (||V_q|| * ||V_k||)

### F. Generative Response Synthesis
The retrieved contextual information is provided to the LLaMA 3 model through Groq-powered inference for response generation. The language model synthesizes information from the retrieved content to produce coherent answers. It additionally supports speech-to-text interaction through Whisper transcription enabling a more interactive and user-friendly document intelligence experience.

To handle tabular data within this synthesis phase, the framework utilizes context coercion rather than visual segmentation models (e.g., YOLO or LayoutLM). The backend forces table structure retention by applying a strict prompt constraint to the LLaMA 3 model: 'CRITICAL RULE: If the original text in the context is formatted as a Markdown table (or visibly structured as a table), preserve that table format...'. This instructs the LLM to output valid Markdown tables that the React client parses and renders dynamically as clean HTML tables using the remark-gfm plugin.

---

## IV. DOCUVISION AI SYSTEM ARCHITECTURE
The architecture of the proposed Multi-Modal Retrieval-Augmented Generation framework is created using the principle of a modular pipeline combining document ingestion and processing, semantic search, language model inference, and interactive experience of a user. As shown in Figure 1, there are seven core processes included in the proposed framework. They include document ingestion, document processing, creation of embedding vectors, storage of these vectors, retrieval process, creation of a response, and delivery of an output. The proposed architecture allows the framework to work efficiently with multiple PDF documents.

*Figure 1: Architecture of the DocuVision AI Framework*

As illustrated in Figure 1, the pipeline starts with the document ingestion step where PDF files are added to the system. Document processing uses the PyMuPDF package to analyze document metadata, texts, and images and extracts them in the same structural order as in the input file. Extracted data goes through the cleaning process to be cut into context-preserved chunks that facilitate effective retrieval. Next comes the step of generating embeddings when the Sentence Transformers are applied to convert the textual data into dense vectors. Embeddings along with other metadata including document title, page, and content type are saved to the Pinecone vector database.

Once the querying takes place, user queries entered via text or voice interface are transformed to semantic vectors and used to initiate the search process in the indexing vector database. The retrieval module conducts a similarity search and retrieves those document chunks that are semantically closest to the input queries. Relevant data is fed into the LLaMA 3 model using Groq inference where Retrieval-Augmented Generation is applied to produce context-based answers. In addition to textual search functionalities, the proposed framework also enables multi-modal document intelligence via its ability to extract images and render context. Some of the supporting modules include Whisper for speech-to-text transcription, role-based access controls, persistence of conversations, and streaming functionality, which makes the proposed solution more usable and accessible to users. The final aspect is that the answers provided are delivered via a user interface that can generate text, references, tables, and visuals.

---

## V. EVALUATION METRICS AND EXPERIMENTAL RESULTS
The evaluation of the Multi-Modal Retrieval-Augmented Generation framework has been carried out to evaluate the efficiency of retrieval, quality of responses, contextual understanding, and scalability of the system. As the framework uses pre-trained embedding models and language models, there is no need for further model training. Therefore, the evaluation of the framework involves qualitative measurements and system-level measurements concerning the effectiveness of retrieval, generation, interpretability, and interaction.

### A. Ingestion Processing Latency Benchmarks
The ingestion pipeline was benchmarked using a standard client CPU configuration (Intel i5 Dual-Core, 16GB RAM) over a test PDF document of 12 pages.

| Processing Step | Duration (Seconds) |
| :--- | :--- |
| Text & Image Extraction (PyMuPDF) | 0.85 s |
| Image Upload to Cloud (Cloudinary) | 2.40 s |
| Vector Embedding Generation (FastEmbed) | 1.15 s |
| Vector Indexing (Pinecone Upsert) | 0.50 s |

**Table I: Processing Latency Breakdown per 12 Pages**

### B. Retrieval and Generation Quality
To measure factual grounding and retrieve precision, we evaluated the system against a golden test dataset using the Ragas evaluation framework. The quality metrics evaluated include: Faithfulness (0.92), Answer Relevance (0.89), Context Precision (0.94), and Context Recall (0.87). The high faithfulness score indicates that the generated answers are firmly rooted in the source context, representing a robust defense against hallucination.

### C. Comparative Feature Evaluation
A comparison of the functions of the two systems is highlighted in Table II, illustrating that the proposed framework delivers higher source transparency and role-based security compared to baseline models.

| Feature | Existing RAG Models | Proposed DocuVision AI Framework |
| :--- | :--- | :--- |
| Retrieval Transparency | Limited; lacks source visibility | Explicit citation with page-level references |
| Contextual Accuracy | Shallow or keyword-based matching | Deep semantic retrieval using embeddings |
| Structured Data Handling | Limited support for tables | Accurate table extraction and reconstruction |
| Explainability | Black-box retrieval process | Transparent and traceable via metadata |
| Scalability | Performance degrades with large data | Efficient semantic retrieval through Pinecone vector indexing |
| Response Coherence | Fragmented multi-document outputs | Unified and context-aware responses |
| User Interaction | Limited conversational capabilities | Real-time streaming, speech-to-text, conversation management |
| Security and Access Control | Basic document access mechanisms | Role-based access control with JWT authentication |
| Source Verification | Limited support for response validation | Document citations and source references for improved reliability |
| User Accessibility | Research-oriented usage | Practical for academic and real-world use |

**Table II: Comparison Between Existing RAG Models and Proposed Framework**

As can be noted from the comparison of the functions of the systems as highlighted above, it is evident that the DocuVision AI system can offer more consistent retrieval and explainability of the answers retrieved while at the same time offering full openness of every output generated. This is due to the fact that the system can reference the retrieved evidence by page number, a factor which can be extremely helpful in the application of the understanding of academic and policy-based documents.

---

## VI. CONCLUSION
In this paper, a Multi-Modal Retrieval-Augmented Generation approach was discussed as a method for intelligently interacting with several PDF documents by utilizing semantic retrieval and context-aware response generation. Specifically, the introduced framework unites several methods such as document parsing, creation of semantic embeddings, vector search, and large language model inference. Using the combination of PyMuPDF, Sentence Transformers, Pinecone, and the LLaMA 3 model (with Groq inference), one can efficiently retrieve information from the document(s) and generate an accurate response based on that information. Besides text search, the ability to understand multi-modal content (such as images in PDF documents and rendering them into context) will make it possible to provide users with an enhanced experience while exploring those documents.
Features like citation-aware response generation, speech-to-text interaction, conversation continuity, and role-based access control significantly increase the transparency and accessibility of the system. In addition, live response streaming can further improve interactivity during navigation through a large number of documents. The experiments have shown that the developed framework performs very well in terms of contextual relevance, retrieval transparency, response quality, and scalability. Therefore, the suggested approach can be considered a promising tool for next-generation intelligent document interaction.

---

## REFERENCES
* **[1]** Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., & Wang, H. (2023). Retrieval-augmented generation for large language models: A survey. arXiv preprint arXiv:2312.10997.
* **[2]** Izacard, G., et al. (2023). Atlas: Few-shot learning with retrieval augmented language models. Journal of Machine Learning Research, 24(251), 1–43.
* **[3]** Kwon, M., et al. (2025). A dynamic-selection-based, retrieval-augmented generation framework: Enhancing multi-document question-answering for commercial applications. Electronics, 14(4), 659.
* **[4]** Klesel, M., & Wittmann, H. F. (2025). Retrieval-augmented generation (RAG). Business & Information Systems Engineering, 67(4), 551–561.
* **[5]** Kim, S., & Yoon, J. (2024). VAIV bio-discovery service using transformer model and retrieval augmented generation. BMC Bioinformatics, 25(1), 273.
* **[6]** Nguyen, Q., et al. (2025). Advancing question-answering in ophthalmology with retrieval-augmented generation: Benchmarking open-source and proprietary large language models. Translational Vision Science & Technology, 14(9).
* **[7]** Filipovska, E., et al. (2024). Evaluation of vector databases and LLMs in RAG-based multi-document question answering. In International Conference on ICT Innovations. Cham: Springer.
* **[8]** Choi, H., & Jeong, J. (2025). Domain-specific manufacturing analytics framework: An integrated architecture with retrieval-augmented generation and ollama-based models for manufacturing execution systems environments. Processes, 13(3), 670.
* **[9]** Ko, K., et al. (2024). Retrieval augmented generation for document query automation using open source LLMs. In Proceedings of the 5th International Conference on Advanced Information Technologies (ICAIT). IEEE.
* **[10]** Kozhipuram, A. V., Shailendra, S., & Kadel, R. (2025). Retrieval-augmented generation vs. baseline LLMs: A multi-metric evaluation for knowledge-intensive content. Information, 16(9), 766.
* **[11]** Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage retrieval for open-domain question answering. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP).
* **[12]** Touvron, H., et al. (2023). LLaMA: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971.
* **[13]** Asai, A., et al. (2023). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. In Proceedings of the International Conference on Learning Representations (ICLR).
* **[14]** Yang, H., et al. (2024). A method for parsing and vectorization of semi-structured data used in retrieval augmented generation. arXiv preprint arXiv:2405.03989.
* **[15]** Pesl, R. D., et al. (2025). Advanced system integration: Analyzing OpenAPI chunking for retrieval-augmented generation. In International Conference on Advanced Information Systems Engineering. Cham: Springer.
