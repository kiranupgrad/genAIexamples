"""
Streamlit GUI for Log Analysis Multi-Agent RAG System
A modern chat interface for analyzing log files using NVIDIA AI
"""

import streamlit as st
import os
import tempfile
import bat_ai
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="🔍 Log Analysis AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern dark theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@300;400;500;600;700&display=swap');
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid #2d2d44;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #00d4ff !important;
    }
    
    h1 {
        background: linear-gradient(90deg, #00d4ff, #7b2cbf, #ff006e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-weight: 700 !important;
    }
    
    /* Chat message containers */
    .user-message {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d4a6f 100%);
        border-left: 4px solid #00d4ff;
        padding: 1rem 1.5rem;
        border-radius: 0 12px 12px 0;
        margin: 0.8rem 0;
        font-family: 'Space Grotesk', sans-serif;
        color: #e8e8e8;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.1);
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #1a1a2e 0%, #252542 100%);
        border-left: 4px solid #7b2cbf;
        padding: 1rem 1.5rem;
        border-radius: 0 12px 12px 0;
        margin: 0.8rem 0;
        font-family: 'JetBrains Mono', monospace;
        color: #c8c8d8;
        font-size: 0.9rem;
        line-height: 1.6;
        box-shadow: 0 4px 15px rgba(123, 44, 191, 0.1);
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #252542 100%);
        border: 2px dashed #3d3d5c;
        border-radius: 12px;
        padding: 1rem;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #00d4ff;
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.2);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #7b2cbf 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.4);
    }
    
    /* Text input */
    .stTextInput > div > div > input {
        background: #1a1a2e;
        border: 2px solid #3d3d5c;
        border-radius: 8px;
        color: #e0e0e0;
        font-family: 'Space Grotesk', sans-serif;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #00d4ff;
        box-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
    }
    
    /* Chat input */
    .stChatInput > div {
        background: #1a1a2e !important;
        border: 2px solid #3d3d5c !important;
        border-radius: 12px !important;
    }
    
    .stChatInput textarea {
        color: #e0e0e0 !important;
        font-family: 'Space Grotesk', sans-serif !important;
    }
    
    /* Status indicators */
    .status-ready {
        background: linear-gradient(90deg, #00ff88, #00d4ff);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        color: #0a0a0f;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    
    .status-waiting {
        background: linear-gradient(90deg, #ff6b6b, #ffa500);
        padding: 0.5rem 1rem;
        border-radius: 20px;
        color: #0a0a0f;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    
    /* Info box */
    .info-box {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d4a6f 100%);
        border: 1px solid #3d5a80;
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-color: #00d4ff !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: #1a1a2e;
        border-radius: 8px;
        color: #e0e0e0 !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #00d4ff !important;
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Divider */
    hr {
        border-color: #3d3d5c;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "file_path" not in st.session_state:
        st.session_state.file_path = None
    if "file_name" not in st.session_state:
        st.session_state.file_name = None
    if "analysis_count" not in st.session_state:
        st.session_state.analysis_count = 0


def process_log_analysis(question: str, file_path: str) -> str:
    """Process the log analysis using the multi-agent RAG system"""
    inputs = {"question": question, "path": file_path}
    generation = None
    
    for output in bat_ai.app.stream(inputs):
        for key, value in output.items():
            # Only update generation if this node produced one
            if isinstance(value, dict) and value.get("generation"):
                generation = value.get("generation")
    
    if generation:
        # Handle both string and object with content attribute
        if hasattr(generation, 'content'):
            return generation.content.strip()
        elif isinstance(generation, str):
            return generation.strip()
        else:
            return str(generation).strip()
    return "Unable to generate analysis. Please try again."


def display_chat_message(role: str, content: str, timestamp: str = None):
    """Display a chat message with custom styling"""
    if role == "user":
        st.markdown(f"""
        <div class="user-message">
            <strong>🧑‍💻 You</strong> {f'<span style="float:right;opacity:0.6;font-size:0.8rem">{timestamp}</span>' if timestamp else ''}
            <br><br>{content}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="assistant-message">
            <strong>🤖 AI Assistant</strong> {f'<span style="float:right;opacity:0.6;font-size:0.8rem">{timestamp}</span>' if timestamp else ''}
            <br><br>{content}
        </div>
        """, unsafe_allow_html=True)


def main():
    init_session_state()
    
    # Sidebar
    with st.sidebar:
        st.markdown("# 🔍 Log Analysis AI")
        st.markdown("---")
        
        # File upload section
        st.markdown("### 📁 Upload Log File")
        uploaded_file = st.file_uploader(
            "Choose a log file",
            type=["log", "txt", "json", "csv"],
            help="Upload your log file to analyze"
        )
        
        if uploaded_file is not None:
            # Save uploaded file to temp location
            temp_dir = tempfile.mkdtemp()
            file_path = os.path.join(temp_dir, uploaded_file.name)
            
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.session_state.file_path = file_path
            st.session_state.file_name = uploaded_file.name
            
            st.markdown(f"""
            <div class="status-ready">✓ File Ready</div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"**File:** `{uploaded_file.name}`")
            st.markdown(f"**Size:** `{uploaded_file.size / 1024:.2f} KB`")
        else:
            st.markdown(f"""
            <div class="status-waiting">⏳ Awaiting Upload</div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Quick actions
        st.markdown("### ⚡ Quick Actions")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.analysis_count = 0
                st.rerun()
        
        with col2:
            if st.button("📋 New File", use_container_width=True):
                st.session_state.file_path = None
                st.session_state.file_name = None
                st.session_state.messages = []
                st.session_state.analysis_count = 0
                st.rerun()
        
        st.markdown("---")
        
        # Sample questions
        st.markdown("### 💡 Sample Questions")
        sample_questions = [
            "Find all error messages in the log",
            "What are the most common failure events?",
            "Summarize the critical issues found",
            "List all warning messages",
            "What timestamps show failures?",
        ]
        
        for q in sample_questions:
            if st.button(f"📌 {q}", key=f"sample_{q}", use_container_width=True):
                if st.session_state.file_path:
                    st.session_state.pending_question = q
                    st.rerun()
                else:
                    st.warning("Please upload a file first!")
        
        st.markdown("---")
        
        # Stats
        st.markdown("### 📊 Session Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Analyses", st.session_state.analysis_count)
        with col2:
            st.metric("Messages", len(st.session_state.messages))
        
        st.markdown("---")
        st.markdown("""
        <div style="text-align:center;opacity:0.6;font-size:0.8rem">
            Powered by NVIDIA AI<br>
            🚀 Multi-Agent RAG System
        </div>
        """, unsafe_allow_html=True)
    
    # Main content area
    st.markdown("# 🔍 Log Analysis AI Assistant")
    st.markdown("*Intelligent log file analysis powered by NVIDIA AI and Multi-Agent RAG*")
    
    st.markdown("---")
    
    # Status bar
    if st.session_state.file_path:
        st.success(f"📂 **Active File:** `{st.session_state.file_name}` — Ready for analysis!")
    else:
        st.info("👈 **Upload a log file** from the sidebar to get started")
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for message in st.session_state.messages:
            display_chat_message(
                message["role"],
                message["content"],
                message.get("timestamp", "")
            )
    
    # Handle pending question from sample buttons
    if hasattr(st.session_state, 'pending_question') and st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None
        
        # Add user message
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "timestamp": timestamp
        })
        
        # Process and add response
        with st.spinner("🔄 Analyzing log file..."):
            response = process_log_analysis(question, st.session_state.file_path)
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now().strftime("%H:%M")
        })
        st.session_state.analysis_count += 1
        st.rerun()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your log file...", disabled=not st.session_state.file_path):
        # Add user message
        timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "timestamp": timestamp
        })
        
        # Display user message immediately
        display_chat_message("user", prompt, timestamp)
        
        # Process with spinner
        with st.spinner("🔄 Analyzing log file with AI agents..."):
            try:
                response = process_log_analysis(prompt, st.session_state.file_path)
            except Exception as e:
                response = f"❌ Error during analysis: {str(e)}"
        
        # Add assistant response
        response_timestamp = datetime.now().strftime("%H:%M")
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": response_timestamp
        })
        st.session_state.analysis_count += 1
        
        # Display response
        display_chat_message("assistant", response, response_timestamp)
        st.rerun()
    
    # Footer with instructions when no file is uploaded
    if not st.session_state.file_path and len(st.session_state.messages) == 0:
        st.markdown("---")
        st.markdown("""
        <div class="info-box">
            <h3 style="color:#00d4ff;margin-top:0">🚀 Getting Started</h3>
            <ol style="color:#c8c8d8">
                <li><strong>Upload</strong> a log file using the sidebar</li>
                <li><strong>Ask questions</strong> about your logs in natural language</li>
                <li><strong>Get insights</strong> powered by NVIDIA AI multi-agent RAG</li>
            </ol>
            <p style="color:#888;font-size:0.9rem">
                Supported formats: <code>.log</code>, <code>.txt</code>, <code>.json</code>, <code>.csv</code>
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Feature highlights
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div style="background:linear-gradient(135deg,#1a1a2e,#252542);padding:1.5rem;border-radius:12px;text-align:center;border:1px solid #3d3d5c">
                <div style="font-size:2.5rem">🔎</div>
                <h4 style="color:#00d4ff">Smart Search</h4>
                <p style="color:#888;font-size:0.85rem">Hybrid retrieval with BM25 & semantic search</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background:linear-gradient(135deg,#1a1a2e,#252542);padding:1.5rem;border-radius:12px;text-align:center;border:1px solid #3d3d5c">
                <div style="font-size:2.5rem">🤖</div>
                <h4 style="color:#7b2cbf">Multi-Agent</h4>
                <p style="color:#888;font-size:0.85rem">Intelligent agents for retrieval, grading & generation</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div style="background:linear-gradient(135deg,#1a1a2e,#252542);padding:1.5rem;border-radius:12px;text-align:center;border:1px solid #3d3d5c">
                <div style="font-size:2.5rem">⚡</div>
                <h4 style="color:#ff006e">NVIDIA Powered</h4>
                <p style="color:#888;font-size:0.85rem">Leveraging NVIDIA NIM for blazing fast inference</p>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

