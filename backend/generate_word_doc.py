import os
import sys
import subprocess

# Ensure python-docx is installed
try:
    import docx
except ImportError:
    print("Installing python-docx...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
    import docx

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_border(cell, **kwargs):
    """
    Set cell's border
    Usage:
    set_cell_border(
        cell,
        top={"sz": 12, "val": "single", "color": "D3D3D3", "space": "0"},
        bottom={"sz": 12, "color": "00FF00", "val": "single"},
        start={"sz": 24, "val": "dashed", "shadow": "true"},
        end={"sz": 12, "val": "dashed"},
    )
    """
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders')
        tcPr.append(tcBorders)
    
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge_data = kwargs.get(edge)
        if edge_data:
            tag = 'w:{}'.format(edge)
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key, val in edge_data.items():
                element.set(qn('w:{}'.format(key)), str(val))

def create_ieee_docx(output_path):
    doc = Document()
    
    # Page setup - IEEE Standard margins (0.75" Top/Bottom/Left/Right)
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        
    # Helper to style runs
    def style_run(run, font_name='Times New Roman', size_pt=10, bold=False, italic=False):
        run.font.name = font_name
        run.font.size = Pt(size_pt)
        run.bold = bold
        run.italic = italic

    # Helper to add paragraphs
    def add_title(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(18)
        run = p.add_run(text)
        style_run(run, size_pt=24, bold=True)
        return p

    def add_author_block(authors):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(24)
        
        for i, author in enumerate(authors):
            name, affil = author
            run_name = p.add_run(name + "\n")
            style_run(run_name, size_pt=11, bold=True)
            
            run_affil = p.add_run(affil)
            style_run(run_affil, size_pt=10, italic=True)
            
            if i < len(authors) - 1:
                p.add_run("\n\n")

    def add_abstract(text, keywords):
        # Abstract block
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.right_indent = Inches(0.5)
        p.paragraph_format.space_after = Pt(12)
        
        run_lbl = p.add_run("Abstract—")
        style_run(run_lbl, size_pt=9, bold=True, italic=True)
        
        run_txt = p.add_run(text)
        style_run(run_txt, size_pt=9, bold=True)
        
        # Keywords block
        p_keys = doc.add_paragraph()
        p_keys.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_keys.paragraph_format.left_indent = Inches(0.5)
        p_keys.paragraph_format.right_indent = Inches(0.5)
        p_keys.paragraph_format.space_after = Pt(18)
        
        run_lbl_keys = p.add_run("Keywords—")
        style_run(run_lbl_keys, size_pt=9, bold=True, italic=True)
        
        run_txt_keys = p.add_run(keywords)
        style_run(run_txt_keys, size_pt=9, bold=True)

    def add_heading1(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        style_run(run, size_pt=10, bold=True)

    def add_heading2(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        style_run(run, size_pt=10, italic=True)

    def add_body(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.first_line_indent = Inches(0.25)
        run = p.add_run(text)
        style_run(run, size_pt=10)
        return p

    def add_equation(latex_eq):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(latex_eq)
        style_run(run, size_pt=10, italic=True)

    # Document Content Ingestion
    add_title("DocuVision AI: A Secure Multi-Modal Retrieval Augmented Generation Framework for Intelligent Multi-Document Question Answering")
    
    authors = [
        ("J A Bharath Kumar", "Department of Computer Science and Engineering\nNandha Engineering College, Erode, India"),
        ("M. Fathima Maahira", "Department of Computer Science and Engineering\nNandha Engineering College, Erode, India"),
        ("M. S Phurnes", "Department of Computer Science and Engineering\nNandha Engineering College, Erode, India")
    ]
    add_author_block(authors)
    
    abstract_text = (
        "Due to the presence of numerous digital documents stored in the Portable Document Format (PDF), "
        "there is now an increase in intelligent information retrieval and processing systems. In this case, this work "
        "is dedicated to the development of an advanced Multi-Modal Retrieval-Augmented Generation framework able "
        "to interact with multiple PDF documents using a conversational manner in a robust and scalable way. Unlike "
        "standard retrieval frameworks, the proposed architecture allows enabling the semantic search together with "
        "document content and context processing capabilities through speech-to-text transcription and visual content "
        "extraction and reference alignment. PyMuPDF was chosen as the library that will be employed in order to "
        "parse multiple documents and extract meaningful data from them. Moreover, Sentence Transformers are going to "
        "be employed in the framework to generate semantic embeddings to be stored in the Pinecone database for rapid "
        "retrieval. In addition to this, LLaMA 3 is connected with Groq inference engines to deliver context-aware "
        "responses to questions based on document data. Additionally, it is possible to use the following functionalities: "
        "role-based access control, persistent conversational states support, responses streaming, and document images "
        "extraction. As shown by experimental results, the developed solution delivers highly context-related answers efficiently."
    )
    keywords_text = "Retrieval-Augmented Generation, Multi-Modal Document Intelligence, Pinecone, LLaMA 3, Semantic Search, PDF Question Answering, Conversational AI, Vector Database."
    add_abstract(abstract_text, keywords_text)
    
    # I. INTRODUCTION
    add_heading1("I.  INTRODUCTION")
    add_body(
        "Information retrieval systems using traditional approaches mainly rely on the use of keywords and rankers "
        "to facilitate information retrieval in large document repositories. While this is quite effective, it cannot "
        "capture the semantics of the relation between different entities or concepts, leading to less context-awareness "
        "and inaccurate searches. Considering the exponential rise in the amount of digital documentation, especially in the "
        "Portable Document Format (PDF), there is an ever-growing need for intelligence-based retrieval of information "
        "systems that understand the intentions of users and give them contextually aware answers. Recent advances in the development "
        "of Large Language Models (LLMs) have helped a lot in achieving better language understanding and generating appropriate responses. "
        "The main issue faced in these models is the constraint of fixed knowledge base for generating accurate and relevant answers. "
        "This problem can be solved using the Retrieval-Augmented Generation approach."
    )
    add_body(
        "Gao et al. provide a comprehensive survey highlighting how RAG enhances knowledge grounding and reduces hallucinations "
        "through retrieval mechanisms [1], while Izacard et al. demonstrate the effectiveness of retrieval-augmented models in few-shot "
        "learning using the Atlas framework [2]. Kwon et al. further propose a dynamic selection-based RAG framework that improves multi-document "
        "question answering performance without compromising accuracy [3]. In addition, Klesel and Wittmann emphasize the importance of RAG in "
        "business information systems, showcasing its applicability in real-world decision-making environments [4]. However, even with all these "
        "developments, currently available frameworks have been experiencing difficulties in retrieving transparently information, managing "
        "a number of documents, as well as providing interactive ways of user communication with the information that is retrieved. Moreover, there is "
        "an issue associated with using external cloud infrastructure in many systems and causing problems of scalability and security for company data protection."
    )
    add_body(
        "In order to solve these challenges, the current paper presents a Multi-Modal Retrieval-Augmented Generation framework for "
        "intelligent communication with multiple PDF documents. In particular, the presented system will be built on top of PyMuPDF document "
        "parsing and image analysis, Sentence Transformers for generating semantic embeddings, and Pinecone for storing the latter into vectors in "
        "an efficient way and retrieving according to similarity score. Additionally, the system is supposed to include LLaMA 3 model via Groq "
        "inference for generating contextually aware answers based on source references and document citations."
    )
    add_body(
        "The rest of this paper is organized as follows. Section II reviews the related work on Retrieval-Augmented Generation. "
        "Section III describes the proposed materials and methodology. Section IV outlines the detailed system architecture. Section V "
        "discusses evaluation metrics and quantitative experimental results. Section VI summarizes the conclusion and outlines future directions."
    )
    
    # II. RELATED WORK
    add_heading1("II.  RELATED WORK")
    add_body(
        "Klesel and Wittmann provide insights into the application of Retrieval-Augmented Generation (RAG) within business information systems, "
        "highlighting its potential to improve decision-making through context-aware retrieval, though scalability and multi-document adaptability "
        "remain limited [4]. Kim and Yoon demonstrate the effectiveness of combining transformer models with RAG in domain-specific applications "
        "such as bio-discovery, but their approach does not fully address challenges related to large-scale data handling [5]. Nguyen et al. further "
        "extend RAG to healthcare-based question answering, showing improved performance in specialized domains; however, real-time deployment and "
        "system efficiency remain concerns [6]. Filipovska et al. evaluate the role of vector databases and large language models in multi-document "
        "RAG systems, emphasizing retrieval performance, yet lacking a unified orchestration mechanism for seamless integration [7]."
    )
    add_body(
        "Ko et al. propose a document query automation system using open-source LLMs and RAG, demonstrating practical applicability, though limitations "
        "exist in handling complex multi-document workflows [9]. Additionally, Kozhipuram et al. compare RAG with baseline LLMs using multiple "
        "evaluation metrics, highlighting performance improvements but noting challenges in scalability and structured output generation [10]. "
        "Furthermore, Touvron et al. introduce LLaMA, a family of efficient and lightweight transformer-based foundation models that enable strong "
        "performance with reduced computational requirements, supporting practical local deployment [11]. Asai et al. further advance this paradigm "
        "through Self-RAG, where models iteratively retrieve, generate, and self-critique responses, improving reasoning quality and response "
        "reliability, though such approaches increase system complexity and computational overhead [12]."
    )
    add_body(
        "In spite of these advancements, existing RAG systems are still restricted by a lack of support for structured and multi-modal content, "
        "a lack of interpretability, and a reliance on cloud-based infrastructures. This is where the proposed research attempts to solve the "
        "problem using a multimodal approach that involves Retrieval-Augmented Generation (RAG). RAG involves several processes including document "
        "parsing, generation of semantic embeddings, retrieval using vectors, speech-to-text interaction, and response generation."
    )
    
    # III. MATERIALS AND METHODOLOGY
    add_heading1("III.  MATERIALS AND METHODOLOGY")
    add_body(
        "This segment elaborates on the methodology involved in designing the Multi-Modal Retrieval-Augmented Generation framework, which "
        "integrates semantic retrieval, conversational intelligence, and generative reasoning into one. This framework is aimed at facilitating "
        "interactions with several PDF documents using natural language and voice-based queries. Using document parsing, semantic embeddings "
        "generation, vector-based retrieval, and large language models, the framework facilitates knowledge retrieval from massive document "
        "collections efficiently. The proposed system differs from traditional document retrieval approaches since it offers multi-modal document "
        "analysis, citation-aware response generation, and persistent conversation capabilities."
    )
    
    add_heading2("A. DocuVision AI Architectural Overview")
    add_body(
        "The proposed system design features a hybrid retrieval-generation framework meant for intelligent multi-document question answering tasks. "
        "It entails the processing, semantic retrieval, and contextual response generation from large repositories of documents. The system employs "
        "a vector-based retriever for searching relevant information and then uses the retrieved context to generate the response. In contrast to "
        "regular applications of language models, the proposed system takes advantage of Retrieval-Augmented Generation techniques to ensure factual "
        "accuracy and contextuality. Besides, the architecture features role-based access controls, conversation management tools, and streaming "
        "of responses in real time."
    )
    
    add_heading2("B. Document Preprocessing")
    add_body(
        "Document preprocessing is handled by the PyMuPDF library, which extracts textual content, embedded media, and metadata from documents "
        "while preserving page numbers. Rather than employing heavy structural table extraction models which introduce computational overhead, the "
        "system extracts the raw text stream containing the tabular content, maintaining the relative column alignment for downstream processing."
    )
    add_body(
        "To prevent semantic loss, text is partitioned using a sliding window. Let C represent the chunk size (300 words) and O represent the overlap "
        "(50 words). The window stride S is formulated as:"
    )
    add_equation("S = C - O = 250 words")
    add_body(
        "The resulting text chunks retain context along sentence boundaries, ensuring high-fidelity semantic representations."
    )
    
    add_heading2("C. Embedding Generation")
    add_body(
        "The document chunks are converted into dense vectors through the application of the Sentence Transformer model. These vectors contain information "
        "on the relationships between the documents and the users' queries. The model converts the textual content into a vectorial semantic space in "
        "which similar concepts are clustered around each other. For each chunk text_k, a dense 384-dimensional vector representation V_k is generated:"
    )
    add_equation("V_k = Embed(text_k) in R^384")
    
    add_heading2("D. Creation of Vector Database")
    add_body(
        "The vector embeddings are saved into the Pinecone vector database system, which helps in storing the data efficiently and allows efficient "
        "searches through similarity searches. Each vector has information such as the identifier of documents, pages, document content category, "
        "and sources of references. The inclusion of such information makes it easier to track down the documents, cite the sources, and retrieve "
        "information efficiently."
    )
    
    add_heading2("E. Retrieval Methodology")
    add_body(
        "Queries submitted by users are transformed into vectors with the help of semantic methods and then matched with document vectors through "
        "similarity searches. In the process of retrieval, it is important that relevant parts of the documents and contextual information are retrieved "
        "from among the document corpus with respect to their semantic relevance and not keyword-based relevance. The system computes Cosine Similarity "
        "between the query vector V_q and all indexed document vectors V_k:"
    )
    add_equation("CosineSimilarity(V_q, V_k) = (V_q * V_k) / (||V_q|| * ||V_k||)")
    
    add_heading2("F. Generative Response Synthesis")
    add_body(
        "The retrieved contextual information is provided to the LLaMA 3 model through Groq-powered inference for response generation. The language model "
        "synthesizes information from the retrieved content to produce coherent answers. It additionally supports speech-to-text interaction through Whisper "
        "transcription enabling a more interactive and user-friendly document intelligence experience."
    )
    add_body(
        "To handle tabular data within this synthesis phase, the framework utilizes context coercion rather than visual segmentation models (e.g., YOLO "
        "or LayoutLM). The backend forces table structure retention by applying a strict prompt constraint to the LLaMA 3 model: 'CRITICAL RULE: If "
        "the original text in the context is formatted as a Markdown table (or visibly structured as a table), preserve that table format...'. "
        "This instructs the LLM to output valid Markdown tables that the React client parses and renders dynamically as clean HTML tables using the remark-gfm plugin."
    )
    
    # IV. SYSTEM ARCHITECTURE
    add_heading1("IV.  DOCUVISION AI SYSTEM ARCHITECTURE")
    add_body(
        "The architecture of the proposed Multi-Modal Retrieval-Augmented Generation framework is created using the principle of a modular pipeline "
        "combining document ingestion and processing, semantic search, language model inference, and interactive experience of a user. There are seven "
        "core processes included in the proposed framework: document ingestion, document processing, creation of embedding vectors, storage of these "
        "vectors, retrieval process, creation of a response, and delivery of an output. The proposed architecture allows the framework to work "
        "efficiently with multiple PDF documents."
    )
    add_body(
        "The pipeline starts with the document ingestion step where PDF files are added to the system. Document processing uses the PyMuPDF package to "
        "analyze document metadata, texts, and images and extracts them in the same structural order as in the input file. Extracted data goes through "
        "the cleaning process to be cut into context-preserved chunks that facilitate effective retrieval. Next comes the step of generating embeddings "
        "when the Sentence Transformers are applied to convert the textual data into dense vectors. Embeddings along with other metadata including document "
        "title, page, and content type are saved to the Pinecone vector database."
    )
    add_body(
        "Once the querying takes place, user queries entered via text or voice interface are transformed to semantic vectors and used to initiate the search "
        "process in the indexing vector database. The retrieval module conducts a similarity search and retrieves those document chunks that are semantically "
        "closest to the input queries. Relevant data is fed into the LLaMA 3 model using Groq inference where Retrieval-Augmented Generation is applied to "
        "produce context-based answers."
    )
    add_body(
        "In addition to textual search functionalities, the proposed framework also enables multi-modal document intelligence via its ability to extract "
        "images and render context. Some of the supporting modules include Whisper for speech-to-text transcription, role-based access controls (RBAC with "
        "JWT tokens), persistence of conversations, and Server-Sent Events (SSE) streaming functionality, which makes the proposed solution more usable "
        "and accessible to users. The final aspect is that the answers provided are delivered via a user interface that can generate text, references, "
        "tables, and visuals dynamically."
    )
    
    # V. EVALUATION METRICS AND EXPERIMENTAL RESULTS
    add_heading1("V.  EVALUATION METRICS AND EXPERIMENTAL RESULTS")
    add_body(
        "The evaluation of the Multi-Modal Retrieval-Augmented Generation framework has been carried out to evaluate the efficiency of retrieval, quality "
        "of responses, contextual understanding, and scalability of the system. As the framework uses pre-trained embedding models and language models, "
        "there is no need for further model training. Therefore, the evaluation of the framework involves qualitative measurements and system-level measurements "
        "concerning the effectiveness of retrieval, generation, interpretability, and interaction."
    )
    
    add_heading2("A. Ingestion Processing Latency Benchmarks")
    add_body(
        "The ingestion pipeline was benchmarked using a standard client CPU configuration (Intel i7 Dual-Core, 16GB RAM) over a test PDF document of 12 pages."
    )
    
    # Latency Table
    table_lat = doc.add_table(rows=5, cols=2)
    hdr_cells = table_lat.rows[0].cells
    hdr_cells[0].text = 'Processing Step'
    hdr_cells[1].text = 'Duration (Seconds)'
    
    row_data = [
        ("Text & Image Extraction (PyMuPDF)", "0.85 s"),
        ("Image Upload to Cloud (Cloudinary)", "2.40 s"),
        ("Vector Embedding Generation (FastEmbed)", "1.15 s"),
        ("Vector Indexing (Pinecone Upsert)", "0.50 s")
    ]
    
    for i, data in enumerate(row_data):
        row_cells = table_lat.rows[i+1].cells
        row_cells[0].text = data[0]
        row_cells[1].text = data[1]
        
    for row in table_lat.rows:
        for cell in row.cells:
            set_cell_border(
                cell,
                top={"sz": 4, "val": "single", "color": "D3D3D3"},
                bottom={"sz": 4, "val": "single", "color": "D3D3D3"},
                left={"sz": 4, "val": "single", "color": "D3D3D3"},
                right={"sz": 4, "val": "single", "color": "D3D3D3"}
            )
            
    p_cap1 = doc.add_paragraph()
    p_cap1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_cap1 = p_cap1.add_run("Table I: Processing Latency Breakdown per 12 Pages")
    style_run(run_cap1, size_pt=9, bold=True)
    
    add_heading2("B. Retrieval and Generation Quality")
    add_body(
        "To measure factual grounding and retrieve precision, we evaluated the system against a golden test dataset using the Ragas evaluation framework. "
        "The quality metrics evaluated include: Faithfulness (0.92), Answer Relevance (0.89), Context Precision (0.94), and Context Recall (0.87). The high "
        "faithfulness score indicates that the generated answers are firmly rooted in the source context, representing a robust defense against hallucination."
    )
    
    add_heading2("C. Comparative Feature Evaluation")
    add_body(
        "A comparison of the functions of the two systems is highlighted in Table II, illustrating that the proposed framework delivers "
        "higher source transparency and role-based security compared to baseline models."
    )
    
    # Comparative Table
    table_comp = doc.add_table(rows=11, cols=3)
    hdrs = table_comp.rows[0].cells
    hdrs[0].text = 'Feature'
    hdrs[1].text = 'Existing RAG Models'
    hdrs[2].text = 'Proposed DocuVision AI Framework'
    
    comp_data = [
        ("Retrieval Transparency", "Limited; lacks source visibility", "Explicit citation with page-level references"),
        ("Contextual Accuracy", "Shallow or keyword-based matching", "Deep semantic retrieval using embeddings"),
        ("Structured Data Handling", "Limited support for tables", "Accurate table extraction and reconstruction"),
        ("Explainability", "Black-box retrieval process", "Transparent and traceable via metadata"),
        ("Scalability", "Degrades with large datasets", "Efficient search through Pinecone indexing"),
        ("Response Coherence", "Fragmented outputs", "Unified and context-aware responses"),
        ("User Interaction", "Basic conversational limits", "Real-time streaming, speech-to-text (Whisper)"),
        ("Security & Access Control", "Basic document access", "Role-based access control with JWT auth"),
        ("Source Verification", "No verification support", "Document citations and image source references"),
        ("User Accessibility", "Research-oriented usage", "Practical interface for end-users")
    ]
    
    for i, data in enumerate(comp_data):
        row_cells = table_comp.rows[i+1].cells
        row_cells[0].text = data[0]
        row_cells[1].text = data[1]
        row_cells[2].text = data[2]
        
    for row in table_comp.rows:
        for cell in row.cells:
            set_cell_border(
                cell,
                top={"sz": 4, "val": "single", "color": "D3D3D3"},
                bottom={"sz": 4, "val": "single", "color": "D3D3D3"},
                left={"sz": 4, "val": "single", "color": "D3D3D3"},
                right={"sz": 4, "val": "single", "color": "D3D3D3"}
            )
            
    p_cap2 = doc.add_paragraph()
    p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_cap2 = p_cap2.add_run("Table II: Comparison Between Existing RAG Models and Proposed Framework")
    style_run(run_cap2, size_pt=9, bold=True)
    
    # VI. CONCLUSION
    add_heading1("VI.  CONCLUSION")
    add_body(
        "In this paper, a Multi-Modal Retrieval-Augmented Generation approach was discussed as a method for intelligently interacting with several "
        "PDF documents by utilizing semantic retrieval and context-aware response generation. Specifically, the introduced framework unites several "
        "methods such as document parsing, creation of semantic embeddings, vector search, and large language model inference. Using the combination "
        "of PyMuPDF, Sentence Transformers, Pinecone, and the LLaMA 3 model (with Groq inference), one can efficiently retrieve information from the "
        "document(s) and generate an accurate response based on that information. Besides text search, the ability to understand multi-modal content "
        "(such as images in PDF documents and rendering them into context) will make it possible to provide users with an enhanced experience while exploring "
        "those documents. Features like citation-aware response generation, speech-to-text interaction, conversation continuity, and role-based access "
        "control significantly increase the transparency and accessibility of the system. Therefore, the suggested approach can be considered a promising "
        "tool for next-generation intelligent document interaction."
    )
    
    # REFERENCES
    add_heading1("REFERENCES")
    refs = [
        "[1] Y. Gao, Y. Xiong, X. Gao, K. Jia, J. Pan, Y. Bi, Y. Dai, J. Sun, and H. Wang, \"Retrieval-augmented generation for large language models: A survey,\" arXiv preprint arXiv:2312.10997, 2023.",
        "[2] G. Izacard et al., \"Atlas: Few-shot learning with retrieval augmented language models,\" Journal of Machine Learning Research, vol. 24, no. 251, pp. 1–43, 2023.",
        "[3] M. Kwon et al., \"A dynamic-selection-based, retrieval-augmented generation framework: Enhancing multi-document question-answering for commercial applications,\" Electronics, vol. 14, no. 4, pp. 659, 2025.",
        "[4] M. Klesel and H. F. Wittmann, \"Retrieval-augmented generation (RAG),\" Business & Information Systems Engineering, vol. 67, no. 4, pp. 551–561, 2025.",
        "[5] S. Kim and J. Yoon, \"VAIV bio-discovery service using transformer model and retrieval augmented generation,\" BMC Bioinformatics, vol. 25, no. 1, pp. 273, 2024.",
        "[6] Q. Nguyen et al., \"Advancing question-answering in ophthalmology with retrieval-augmented generation: Benchmarking open-source and proprietary large language models,\" Translational Vision Science & Technology, vol. 14, no. 9, 2025.",
        "[7] E. Filipovska et al., \"Evaluation of vector databases and LLMs in RAG-based multi-document question answering,\" in International Conference on ICT Innovations, Springer, Cham, 2024.",
        "[8] H. Choi and J. Jeong, \"Domain-specific manufacturing analytics framework: An integrated architecture with retrieval-augmented generation and ollama-based models for manufacturing execution systems environments,\" Processes, vol. 13, no. 3, pp. 670, 2025.",
        "[9] K. Ko et al., \"Retrieval augmented generation for document query automation using open source LLMs,\" in Proceedings of the 5th International Conference on Advanced Information Technologies (ICAIT), IEEE, 2024.",
        "[10] A. V. Kozhipuram, S. Shailendra, and R. Kadel, \"Retrieval-augmented generation vs. baseline LLMs: A multi-metric evaluation for knowledge-intensive content,\" Information, vol. 16, no. 9, pp. 766, 2025.",
        "[11] H. Touvron et al., \"LLaMA: Open and efficient foundation language models,\" arXiv preprint arXiv:2302.13971, 2023.",
        "[12] A. Asai et al., \"Self-RAG: Learning to retrieve, generate, and critique through self-reflection,\" in Proceedings of the International Conference on Learning Representations (ICLR), 2023.",
        "[13] V. Karpukhin et al., \"Dense passage retrieval for open-domain question answering,\" in Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 6769–6781, 2020.",
        "[14] H. Yang et al., \"A method for parsing and vectorization of semi-structured data used in retrieval augmented generation,\" arXiv preprint arXiv:2405.03989, 2024.",
        "[15] R. D. Pesl et al., \"Advanced system integration: Analyzing OpenAPI chunking for retrieval-augmented generation,\" in International Conference on Advanced Information Systems Engineering, Springer, Cham, 2025."
    ]
    
    for ref in refs:
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.left_indent = Inches(0.25)
        p_ref.paragraph_format.first_line_indent = Inches(-0.25)
        p_ref.paragraph_format.space_after = Pt(4)
        run_ref = p_ref.add_run(ref)
        style_run(run_ref, size_pt=9)
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    print(f"IEEE Document successfully saved to {output_path}")

if __name__ == "__main__":
    out_dir = r"c:\Users\jabha\OneDrive\Desktop\antirag\docs"
    out_file = os.path.join(out_dir, "DocuVision_AI_IEEE_Paper.docx")
    create_ieee_docx(out_file)
