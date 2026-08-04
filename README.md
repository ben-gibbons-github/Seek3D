# Seek3D — 3D Multimodal RAG Engine

**[Live Demo on Hugging Face Spaces](https://huggingface.co/spaces/bgibbons-ai/Seek3D)**

![Seek3D screenshot](./Seek3D.png)

Seek3D is an end-to-end multimodal Retrieval-Augmented Generation (RAG) engine designed to solve search and discovery across complex 3D asset libraries. Traditional 3D asset indexing relies heavily on manual file naming conventions, static tags, or incomplete text metadata—frequently breaking down when searching across large-scale repositories.

Seek3D inverts this paradigm by mapping 3D models directly into a unified vector space using vision-language embeddings. By indexing visual and geometric features alongside semantic concepts, the engine enables zero-shot, sub-second natural language queries over physical 3D shapes without requiring pre-tagged metadata.

### Key Architectural Highlights

- **Multimodal Vector Indexing:** Bridges the gap between unstructured 3D mesh assets and natural language by leveraging cross-modal embeddings to index model visual features directly into vector space.
- **Zero-Shot Natural Language Search:** Enables sub-second spatial querying—allowing users to search for complex visual concepts (e.g., *"orange mech robot"*, *"low-poly character"*, or *"blocky avatar"*) across hundreds of 3D models.
- **Deterministic RAG Retrieval:** Executes fast cosine-similarity vector matching against an indexed collection of 400+ 3D assets to surface relevant spatial assets with high relevance.
- **Cloud-Native Deployment:** Fully deployed as an interactive application on Hugging Face Spaces with a Chainlit-based chat interface.

### Technical Stack

- **AI & Retrieval:** Python, PyTorch, OpenCLIP, OpenAI Embeddings, Vector Similarity Search (Cosine)
- **Dataset & Models:** 400+ indexed 3D mesh assets (.obj, .gltf)
- **Deployment & Interface:** Chainlit, Hugging Face Spaces, Hugging Face Hub, WebSockets, Git LFS