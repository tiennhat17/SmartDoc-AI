import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# --- CẤU HÌNH GIAO DIỆN (Section 5.1) ---
st.set_page_config(page_title="SmartDoc AI", page_icon="📄", layout="wide")

# Custom CSS cho giao diện chuyên nghiệp [cite: 459]
st.markdown("""
    <style>
    /* Màu nền chính của ứng dụng */
    .stApp {
        background-color: #0E1117; /* Màu đen xám sâu */
        color: #FFFFFF;
    }
    
    /* Màu nền của Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1A1C23;
        color: white;
    }

    /* Tùy chỉnh các Tab (Trò chuyện / Quản lý tài liệu) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        color: #808495; /* Màu chữ tab khi chưa chọn */
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #FF4B4B;
    }

    /* Tùy chỉnh Input Field */
    .stTextInput input {
        background-color: #262730;
        color: white;
        border: 1px solid #464646;
    }
    
    /* Tùy chỉnh nút bấm */
    .stButton>button {
        background-color: #FF4B4B;
        color: white;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Khởi tạo Session State để lưu trữ dữ liệu hội thoại [cite: 484]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

# --- HÀM XỬ LÝ TÀI LIỆU (Section 3.2.1) ---
def process_pdf(uploaded_file):
    with st.status("Đang xử lý tài liệu...", expanded=True) as status:
        # 1. Lưu file tạm để loader đọc được
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        # 2. Trích xuất văn bản bằng PDFPlumber [cite: 414]
        st.write("🔍 Đang đọc nội dung PDF...")
        loader = PDFPlumberLoader(tmp_path)
        docs = loader.load()
        
        # 3. Chia nhỏ văn bản thành các Chunks (Section 3.3.2) [cite: 429]
        st.write("✂️ Đang phân tách văn bản...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=100
        )
        chunks = text_splitter.split_documents(docs)
        
        # 4. Tạo Embeddings sử dụng Multilingual MPNet [cite: 436]
        st.write("🧬 Đang tạo Vector Embeddings (MPNet-base-v2)...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            model_kwargs={'device': 'cpu'}
        )
        
        # 5. Lưu trữ vào FAISS Vector Store [cite: 439]
        st.write("💾 Đang khởi tạo cơ sở dữ liệu vector...")
        vector_db = FAISS.from_documents(chunks, embeddings)
        
        os.remove(tmp_path)
        status.update(label="✅ Xử lý hoàn tất!", state="complete", expanded=False)
        return vector_db

# --- HÀM TỰ ĐỘNG NHẬN DIỆN TIẾNG VIỆT (Section 3.4) ---
def is_vietnamese(text):
    vietnamese_chars = 'áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ'
    return any(char in text.lower() for char in vietnamese_chars)

# --- GIAO DIỆN CHÍNH ---
def main():
    # Sidebar: Cấu hình và Quản lý [cite: 459]
    with st.sidebar:
        st.title("⚙️ Cấu hình")
        if st.session_state.vector_db:
            st.success("✅ Dữ liệu đã nạp")
        else:
            st.warning("⚠️ Chưa có tài liệu")
            
        if st.button("🗑️ Xóa toàn bộ dữ liệu", use_container_width=True):
            st.session_state.messages = []
            st.session_state.vector_db = None
            st.rerun()

    st.title("📄 SmartDoc AI")
    st.caption("Hệ thống hỏi đáp thông minh dựa trên tài liệu cá nhân [cite: 256]")

    tab_chat, tab_docs = st.tabs(["💬 Trò chuyện", "📚 Quản lý tài liệu"])

    # Tab Quản lý tài liệu: Nơi tải PDF [cite: 460]
    with tab_docs:
        uploaded_file = st.file_uploader("Tải lên file PDF của bạn", type=["pdf"])
        if uploaded_file:
            if st.button("Bắt đầu phân tích tài liệu", type="primary"):
                st.session_state.vector_db = process_pdf(uploaded_file)
                st.rerun()

    # Tab Trò chuyện: Giao diện Hỏi & Đáp [cite: 461]
    with tab_chat:
        # Hiển thị lịch sử hội thoại
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Nhập câu hỏi từ người dùng [cite: 399]
        if prompt := st.chat_input("Nhập câu hỏi tại đây..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Phản hồi từ Assistant
            with st.chat_message("assistant"):
                if st.session_state.vector_db:
                    # 1. Tìm kiếm ngữ cảnh liên quan (Top-3 kết quả) [cite: 401, 440]
                    search_results = st.session_state.vector_db.similarity_search(prompt, k=3)
                    context = "\n\n".join([doc.page_content for doc in search_results])
                    
                    # 2. Xây dựng Prompt linh hoạt theo ngôn ngữ (Listing 6) [cite: 442]
                    if is_vietnamese(prompt):
                        template = """Bạn là trợ lý ảo thông minh chuyên phân tích tài liệu. 
    NHIỆM VỤ: Sử dụng NGỮ CẢNH dưới đây để trả lời câu hỏi của người dùng.
    QUY ĐỊNH: 
    1. Chỉ trả lời bằng TIẾNG VIỆT (VIETNAMESE). Tuyệt đối không dùng tiếng Trung.
    2. Nếu thông tin không có trong ngữ cảnh, hãy nói "Tôi không tìm thấy thông tin này trong tài liệu".
    3. Trả lời ngắn gọn, súc tích.

    NGỮ CẢNH: {context}
    CÂU HỎI: {question}
    TRẢ LỜI BẰNG TIẾNG VIỆT:"""
                    else:
                        template = """You are an intelligent assistant. Use the following CONTEXT to answer the question.
    RULE: Answer only in ENGLISH.
    
    CONTEXT: {context}
    QUESTION: {question}
    ANSWER IN ENGLISH:"""
                    # 3. Gọi mô hình Qwen2.5:7b qua Ollama [cite: 441, 458]
                    llm = OllamaLLM(model="qwen2.5:7b", temperature=0.7)
                    
                    # Stream câu trả lời để tạo hiệu ứng chữ chạy mượt mà
                    response_placeholder = st.empty()
                    full_response = ""
                    
                    final_prompt = template.format(context=context, question=prompt)
                    
                    for chunk in llm.stream(final_prompt):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                else:
                    st.error("Lỗi: Vui lòng nạp tài liệu ở tab 'Quản lý tài liệu' trước!")

if __name__ == "__main__":
    main()