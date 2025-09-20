import os
import tempfile
import time
import re
import json
import streamlit as st
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize IBM Granite pipeline
from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="ibm-granite/granite-3.3-2b-instruct",
    device_map="auto",          # lets HF place layers on CPU/GPU
    trust_remote_code=True      # required for IBM models sometimes
)


# Page configuration
st.set_page_config(
    page_title="StudyMate Pro - AI Study Assistant", 
    layout="wide", 
    page_icon="📚",
    initial_sidebar_state="expanded"
)

# CSS styling with visible font colors
st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(0,0,0,0.1);
}
.feature-card {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 1.5rem;
    border-radius: 12px;
    margin: 1rem 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    border-left: 4px solid #667eea;
    color: #000000;
}
.answer-box {
    background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid #f39c12;
    margin: 1rem 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    color: #000000;
}
.mcq-box {
    background: linear-gradient(135deg, #e8f5e8 0%, #b8e6b8 100%);
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid #27ae60;
    margin: 0.5rem 0;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    color: #000000;
}
.error-box {
    background: linear-gradient(135deg, #ffe8e8 0%, #ffb3b3 100%);
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid #e74c3c;
    color: #c0392b;
    margin: 1rem 0;
}
.success-box {
    background: linear-gradient(135deg, #e8f8f5 0%, #a2e6d0 100%);
    padding: 1rem;
    border-radius: 8px;
    border: 1px solid #27ae60;
    color: #1e8449;
    margin: 1rem 0;
}
.metric-card {
    background: white;
    padding: 1rem;
    border-radius: 8px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}
.sidebar-section {
    background: #f8f9fa;
    padding: 1rem;
    border-radius: 8px;
    margin: 1rem 0;
}
.chat-message {
    background: white;
    padding: 1rem;
    border-radius: 8px;
    margin: 0.5rem 0;
    border-left: 3px solid #667eea;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    color: #000000;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    if "documents" not in st.session_state:
        st.session_state.documents = {}
    if "current_doc" not in st.session_state:
        st.session_state.current_doc = None
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []
    if "mcq_history" not in st.session_state:
        st.session_state.mcq_history = []
    if "study_notes" not in st.session_state:
        st.session_state.study_notes = []
    if "embedder" not in st.session_state:
        st.session_state.embedder = None
    if "vectorizer" not in st.session_state:
        st.session_state.vectorizer = None

class DocumentProcessor:
    @staticmethod
    def extract_text_from_pdf(uploaded_file) -> Tuple[str, Dict]:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            doc = fitz.open(tmp_path)
            pages = []
            metadata = {
                "page_count": doc.page_count,
                "title": doc.metadata.get("title", "Unknown"),
                "author": doc.metadata.get("author", "Unknown"),
                "subject": doc.metadata.get("subject", ""),
                "word_count": 0
            }
            for i in range(doc.page_count):
                page = doc[i]
                text = page.get_text("text")
                if text.strip():
                    pages.append(f"[Page {i+1}]\n{text}")
            doc.close()
            os.unlink(tmp_path)
            full_text = "\n\n".join(pages)
            metadata["word_count"] = len(full_text.split())
            return full_text, metadata
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            return "", {"error": str(e)}

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        if not text.strip():
            return []
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            page_match = re.search(r'\[Page (\d+)\]', chunk_text)
            page_num = int(page_match.group(1)) if page_match else 1
            chunks.append({
                "text": chunk_text,
                "chunk_id": len(chunks),
                "page": page_num,
                "word_count": len(chunk_words),
                "start_idx": i
            })
        return chunks

class RetrievalSystem:
    def __init__(self):
        self.embedder = None
        self.vectorizer = None

    @st.cache_resource
    def load_embedder(_self):
        try:
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            return embedder
        except Exception as e:
            logger.error(f"Embedder loading error: {e}")
            return None

    def setup_vectorizers(self, chunks: List[Dict]):
        try:
            self.embedder = self.load_embedder()
            texts = [chunk["text"] for chunk in chunks]
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2)
            )
            self.vectorizer.fit(texts)
        except Exception as e:
            logger.error(f"Vectorizer setup error: {e}")

    def retrieve_contexts(self, query: str, chunks: List[Dict], top_k: int = 3) -> List[Dict]:
        if not chunks:
            return []
        try:
            if self.embedder:
                return self._semantic_retrieval(query, chunks, top_k)
            elif self.vectorizer:
                return self._tfidf_retrieval(query, chunks, top_k)
            else:
                return self._keyword_retrieval(query, chunks, top_k)
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return chunks[:top_k]

    def _semantic_retrieval(self, query: str, chunks: List[Dict], top_k: int) -> List[Dict]:
        texts = [chunk["text"] for chunk in chunks]
        query_embedding = self.embedder.encode([query])
        text_embeddings = self.embedder.encode(texts)
        similarities = cosine_similarity(query_embedding, text_embeddings)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            chunk = chunks[idx].copy()
            chunk["similarity"] = float(similarities[idx])
            results.append(chunk)
        return results

    def _tfidf_retrieval(self, query: str, chunks: List[Dict], top_k: int) -> List[Dict]:
        texts = [chunk["text"] for chunk in chunks]
        tfidf_matrix = self.vectorizer.transform(texts)
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        results = []
        for idx in top_indices:
            chunk = chunks[idx].copy()
            chunk["similarity"] = float(similarities[idx])
            results.append(chunk)
        return results

    def _keyword_retrieval(self, query: str, chunks: List[Dict], top_k: int) -> List[Dict]:
        query_words = set(query.lower().split())
        scored_chunks = []
        for chunk in chunks:
            chunk_words = set(chunk["text"].lower().split())
            overlap = len(query_words.intersection(chunk_words))
            score = overlap / len(query_words) if query_words else 0
            chunk_copy = chunk.copy()
            chunk_copy["similarity"] = score
            scored_chunks.append(chunk_copy)
        scored_chunks.sort(key=lambda x: x["similarity"], reverse=True)
        return scored_chunks[:top_k]

class QASystem:
    def __init__(self, retrieval_system: RetrievalSystem):
        self.retrieval = retrieval_system

    def answer_question(self, question: str, chunks: List[Dict]) -> Dict:
        try:
            contexts = self.retrieval.retrieve_contexts(question, chunks, top_k=3)
            if not contexts:
                return {"answer": "No relevant info found.", "confidence": 0.0, "sources": []}
            combined_context = "\n\n".join([ctx["text"][:500] for ctx in contexts])
            # Use IBM Granite pipeline
            # Use IBM Granite pipeline
            prompt = f"Answer the question based on the context below:\n\nContext: {combined_context}\n\nQuestion: {question}\nAnswer:"
            response = pipe(prompt, max_new_tokens=300, do_sample=True, temperature=0.7)
            answer_text = response[0]["generated_text"] if response else "No answer generated."

            return {
                "answer": answer_text,
                "confidence": sum(ctx.get("similarity", 0) for ctx in contexts) / len(contexts),
                "sources": [{"page": ctx["page"], "text": ctx["text"][:200] + "..."} for ctx in contexts]
            }
        except Exception as e:
            logger.error(f"QA error: {e}")
            return {"answer": f"Error: {e}", "confidence": 0.0, "sources": []}

class MCQGenerator:
    @staticmethod
    def generate_mcqs(text: str, num_questions: int = 3) -> List[Dict]:
        sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 50]
        mcqs = []
        used_sentences = set()
        for i in range(min(num_questions, len(sentences))):
            if i not in used_sentences:
                sentence = sentences[i]
                mcq = MCQGenerator._create_mcq_from_sentence(sentence, i+1)
                if mcq:
                    mcqs.append(mcq)
                    used_sentences.add(i)
        return mcqs

    @staticmethod
    def _create_mcq_from_sentence(sentence: str, question_num: int) -> Optional[Dict]:
        words = sentence.split()
        if len(words) < 8:
            return None
        important_terms = [w for w in words if len(w) > 4 or w[0].isupper()]
        if not important_terms:
            return None
        target_term = important_terms[0]
        question_text = sentence.replace(target_term, "_____")
        options = [target_term, f"Alternative {target_term}", f"Different {target_term}", f"Other {target_term}"]
        return {
            "question_num": question_num,
            "question": f"Fill in the blank: {question_text}",
            "options": {"A": options[0], "B": options[1], "C": options[2], "D": options[3]},
            "correct_answer": "A",
            "explanation": f"The correct answer is '{target_term}'."
        }

# Initialize systems
initialize_session_state()
retrieval_system = RetrievalSystem()
qa_system = QASystem(retrieval_system)

# Main Streamlit UI
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📚 StudyMate Pro - AI Study Assistant</h1>
        <p>Upload PDFs • Ask Questions • Generate MCQs • Take Notes</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 📁 Document Management")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload PDF Document",
            type=["pdf"],
            help="Upload a PDF file to start studying"
        )
        
        if uploaded_file:
            if uploaded_file.name not in st.session_state.documents:
                with st.spinner("Processing document..."):
                    text, metadata = DocumentProcessor.extract_text_from_pdf(uploaded_file)
                    if text:
                        chunks = DocumentProcessor.chunk_text(text)
                        retrieval_system.setup_vectorizers(chunks)
                        st.session_state.documents[uploaded_file.name] = {
                            "text": text,
                            "chunks": chunks,
                            "metadata": metadata
                        }
                        st.session_state.current_doc = uploaded_file.name
                        st.success(f"✅ Processed: {uploaded_file.name}")
            else:
                st.session_state.current_doc = uploaded_file.name
        
        # Document selector
        if st.session_state.documents:
            doc_names = list(st.session_state.documents.keys())
            selected_doc = st.selectbox(
                "Select Document",
                doc_names,
                index=doc_names.index(st.session_state.current_doc) if st.session_state.current_doc in doc_names else 0
            )
            st.session_state.current_doc = selected_doc
    
    # Main content tabs
    if st.session_state.current_doc:
        current_doc_data = st.session_state.documents[st.session_state.current_doc]
        
        tab1, tab2, tab3, tab4 = st.tabs(["📖 Q&A", "❓ MCQ Generator", "📝 Study Notes", "📊 Document Info"])
        
        with tab1:
            st.markdown("### 🤖 Ask Questions About Your Document")
            
            question = st.text_input(
                "Enter your question:",
                placeholder="What is the main topic of this document?"
            )
            
            if st.button("🔍 Get Answer", type="primary"):
                if question.strip():
                    with st.spinner("Generating answer..."):
                        result = qa_system.answer_question(question, current_doc_data["chunks"])
                        
                        st.markdown(f"""
                        <div class="answer-box">
                            <h4>💡 Answer:</h4>
                            <p>{result['answer']}</p>
                            <small>Confidence: {result['confidence']:.2f}</small>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Store in history
                        st.session_state.qa_history.append({
                            "question": question,
                            "answer": result["answer"],
                            "confidence": result["confidence"],
                            "timestamp": time.time()
                        })
            
            # Show Q&A history
            if st.session_state.qa_history:
                st.markdown("### 📚 Q&A History")
                for i, qa in enumerate(reversed(st.session_state.qa_history[-5:])):
                    st.markdown(f"""
                    <div class="chat-message">
                        <strong>Q:</strong> {qa['question']}<br>
                        <strong>A:</strong> {qa['answer'][:200]}...
                    </div>
                    """, unsafe_allow_html=True)
        
        with tab2:
            st.markdown("### 🎯 Generate Multiple Choice Questions")
            
            num_mcqs = st.slider("Number of Questions", 1, 10, 3)
            
            if st.button("🎲 Generate MCQs", type="primary"):
                with st.spinner("Creating questions..."):
                    mcqs = MCQGenerator.generate_mcqs(current_doc_data["text"], num_mcqs)
                    st.session_state.mcq_history.extend(mcqs)
                    
                    for mcq in mcqs:
                        st.markdown(f"""
                        <div class="mcq-box">
                            <h4>Question {mcq['question_num']}</h4>
                            <p><strong>{mcq['question']}</strong></p>
                            <ul>
                                <li>A) {mcq['options']['A']}</li>
                                <li>B) {mcq['options']['B']}</li>
                                <li>C) {mcq['options']['C']}</li>
                                <li>D) {mcq['options']['D']}</li>
                            </ul>
                            <p><small><strong>Answer:</strong> {mcq['correct_answer']} - {mcq['explanation']}</small></p>
                        </div>
                        """, unsafe_allow_html=True)
        
        with tab3:
            st.markdown("### 📝 Study Notes")
            
            note_title = st.text_input("Note Title:")
            note_content = st.text_area("Note Content:", height=200)
            
            if st.button("💾 Save Note"):
                if note_title and note_content:
                    st.session_state.study_notes.append({
                        "title": note_title,
                        "content": note_content,
                        "document": st.session_state.current_doc,
                        "timestamp": time.time()
                    })
                    st.success("✅ Note saved successfully!")
            
            # Display saved notes
            if st.session_state.study_notes:
                st.markdown("### 📚 Saved Notes")
                for i, note in enumerate(reversed(st.session_state.study_notes)):
                    with st.expander(f"📄 {note['title']}"):
                        st.write(note["content"])
                        st.caption(f"Document: {note['document']} | Created: {time.ctime(note['timestamp'])}")
        
        with tab4:
            st.markdown("### 📊 Document Information")
            
            metadata = current_doc_data["metadata"]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("📄 Pages", metadata.get("page_count", "N/A"))
            
            with col2:
                st.metric("📝 Words", f"{metadata.get('word_count', 0):,}")
            
            with col3:
                st.metric("🧩 Chunks", len(current_doc_data["chunks"]))
            
            with col4:
                st.metric("❓ Questions", len(st.session_state.qa_history))
            
            st.markdown("### 📋 Document Details")
            st.markdown(f"""
            <div class="feature-card">
                <p><strong>📖 Title:</strong> {metadata.get('title', 'Unknown')}</p>
                <p><strong>👤 Author:</strong> {metadata.get('author', 'Unknown')}</p>
                <p><strong>📚 Subject:</strong> {metadata.get('subject', 'N/A')}</p>
                <p><strong>📄 File:</strong> {st.session_state.current_doc}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Document preview
            with st.expander("👀 Document Preview"):
                preview_text = current_doc_data["text"][:1000] + "..." if len(current_doc_data["text"]) > 1000 else current_doc_data["text"]
                st.text_area("Content Preview:", preview_text, height=300, disabled=True)
    
    else:
        # Welcome screen
        st.markdown("""
<div class="feature-card">
    <h3>🚀 Welcome to StudyMate Pro!</h3>
    <p>Your AI-powered study companion. Upload a PDF document to get started.</p>
    


- 📄 **PDF Processing:** Extract and analyze text from PDF documents  
- 🤖 **AI Q&A:** Ask questions and get intelligent answers using IBM Granite  
- ❓ **MCQ Generation:** Create practice questions automatically  
- 📝 **Study Notes:** Take and organize your study notes  
- 🔍 **Smart Search:** Find relevant information quickly  

<p>👈 Upload a PDF file using the sidebar to begin your study session!</p>
</div>
""", unsafe_allow_html=True)


# Run the main function
if __name__ == "__main__":
    main()