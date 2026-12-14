# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""


import streamlit as st
import re
import csv
import os
from datetime import datetime
from io import BytesIO

from pypdf import PdfReader
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. 網頁基本設定
# ==========================================

st.set_page_config(
    page_title="智慧合約審查機器人",
    page_icon="📑",
    layout="wide"
)

st.title("📑 Privacy & Contract Bot")
st.subheader("智慧合約風險檢查機器人")

st.write(
    "上傳合約或貼上條款，"
    "系統將協助尋找風險條款及回答相關問題。"
)

st.info("本系統使用本地文字檢索，不會呼叫外部 AI API。")


# ==========================================
# 2. 讀取不同格式的合約
# ==========================================

def read_file(uploaded_file):

    file_name = uploaded_file.name.lower()
    file_data = uploaded_file.getvalue()

    try:

        if file_name.endswith(".txt"):

            try:
                text = file_data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = file_data.decode("big5")

        elif file_name.endswith(".pdf"):

            reader = PdfReader(BytesIO(file_data))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif file_name.endswith(".docx"):

            document = Document(BytesIO(file_data))

            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            )

        else:
            return None

        return text

    except Exception as e:

        st.error(f"檔案讀取失敗：{e}")
        return None


# ==========================================
# 3. 切片建庫（Indexing）
# ==========================================

def split_text(text, max_length=450):

    # 將文字依照空行切分
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    # 如果沒有空行，改用一般換行切分
    if len(paragraphs) <= 1:

        paragraphs = [
            p.strip()
            for p in text.split("\n")
            if p.strip()
        ]

    chunks = []

    for paragraph in paragraphs:

        if len(paragraph) <= max_length:

            chunks.append(paragraph)

        else:

            sentences = re.split(
                r"(?<=[。！？；])",
                paragraph
            )

            current = ""

            for sentence in sentences:

                if len(current) + len(sentence) > max_length:

                    if current:
                        chunks.append(current.strip())

                    current = sentence

                else:
                    current += sentence

            if current.strip():
                chunks.append(current.strip())

    return chunks


# ==========================================
# 4. 建立 TF-IDF 檢索資料庫
# ==========================================

def build_database(chunks):

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(chunks)

    return vectorizer, matrix


# ==========================================
# 5. 風險條款檢查
# ==========================================

risk_rules = {

    "違約與賠償": [
        "違約金",
        "賠償責任",
        "損害賠償",
        "違約責任",
        "賠償金額"
    ],

    "免責與責任限制": [
        "免責",
        "不負任何責任",
        "概不負責",
        "責任限制",
        "不承擔責任"
    ],

    "自動續約": [
        "自動續約",
        "自動延長",
        "自動展延",
        "續約",
        "期滿自動"
    ],

    "單方變更": [
        "單方變更",
        "單方面修改",
        "有權修改",
        "保留修改權",
        "自行調整"
    ],

    "解約限制": [
        "提前解約",
        "終止契約",
        "解約費用",
        "不得解約",
        "解約",
        "解除契約"
    ],

    "個人資料與隱私": [
        "個人資料",
        "蒐集個資",
        "第三方提供",
        "資料利用",
        "隱私權"
    ]
}


def scan_risks(chunks):

    results = []

    for index, chunk in enumerate(chunks):

        for category, keywords in risk_rules.items():

            found = [
                word for word in keywords
                if word in chunk
            ]

            if found:

                results.append({
                    "number": index + 1,
                    "category": category,
                    "keywords": found,
                    "content": chunk
                })

    return results


# ==========================================
# 6. 互動問答（RAG Query）
# ==========================================

def search_contract(
    question,
    chunks,
    vectorizer,
    matrix
):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        matrix
    ).flatten()

    # 找出相似度最高的前三個段落
    top_indices = scores.argsort()[::-1][:3]

    results = []

    for index in top_indices:

        if scores[index] > 0:

            results.append({
                "number": index + 1,
                "score": scores[index],
                "content": chunks[index]
            })

    return results


# ==========================================
# 7. 使用者介面：匯入合約
# ==========================================

st.header("一、匯入合約")

uploaded_file = st.file_uploader(
    "請選擇合約檔案",
    type=["txt", "pdf", "docx"]
)

if uploaded_file:

    if st.session_state.get("loaded_file") != uploaded_file.name:

        file_text = read_file(uploaded_file)

        if file_text:

            st.session_state["contract_text"] = file_text
            st.session_state["loaded_file"] = uploaded_file.name

            # 更換合約時清除舊資料庫
            st.session_state.pop("chunks", None)
            st.session_state.pop("vectorizer", None)
            st.session_state.pop("matrix", None)

            st.success("合約讀取成功！")


contract_text = st.text_area(
    "也可以直接貼上合約文字：",
    key="contract_text",
    height=220,
    placeholder="請在此貼上合約或條款內容..."
)


# ==========================================
# 8. 建立資料庫及風險檢查
# ==========================================

if st.button("開始分析合約", type="primary"):

    if not contract_text.strip():

        st.warning("請先匯入或貼上合約內容。")

    else:

        with st.spinner("正在建立資料庫並檢查條款..."):

            chunks = split_text(contract_text)

            if not chunks:

                st.error("無法取得有效的合約文字。")

            else:

                vectorizer, matrix = build_database(chunks)

                risks = scan_risks(chunks)

                st.session_state["chunks"] = chunks
                st.session_state["vectorizer"] = vectorizer
                st.session_state["matrix"] = matrix
                st.session_state["risks"] = risks

                st.success("合約分析完成！")


# ==========================================
# 9. 顯示切片結果
# ==========================================

if "chunks" in st.session_state:

    chunks = st.session_state["chunks"]

    st.header("二、切片建庫結果")

    st.write(f"成功建立 {len(chunks)} 個文字段落。")

    with st.expander("查看完整段落資料庫"):

        for index, chunk in enumerate(chunks):

            st.markdown(f"**第 {index + 1} 段**")

            st.write(chunk)

            st.divider()


# ==========================================
# 10. 顯示風險檢查結果
# ==========================================

if "risks" in st.session_state:

    st.header("三、自動風險檢索")

    risks = st.session_state["risks"]

    if risks:

        st.write(f"共找到 {len(risks)} 筆待檢視項目。")

        for risk in risks:

            with st.expander(
                f"第 {risk['number']} 段｜{risk['category']}"
            ):

                st.write(
                    "相關關鍵字：",
                    "、".join(risk["keywords"])
                )

                st.write("合約原文：")

                st.info(risk["content"])

                st.caption(
                    "此項目僅代表出現相關關鍵字，"
                    "不代表該條款必然違法或無效。"
                )

    else:

        st.success("目前沒有找到符合預設關鍵字的段落。")


# ==========================================
# 11. 使用者互動問答
# ==========================================

if "chunks" in st.session_state:

    st.header("四、合約互動問答")

    question = st.text_input(
        "請輸入您想了解的問題：",
        placeholder="例如：提前解約需要支付多少費用？"
    )

    if st.button("搜尋合約答案"):

        if question.strip():

            results = search_contract(
                question,
                st.session_state["chunks"],
                st.session_state["vectorizer"],
                st.session_state["matrix"]
            )

            if results:

                st.subheader("檢索結果")

                best_score = results[0]["score"]

                if best_score < 0.08:

                    st.warning(
                        "找到的段落可能與問題關聯較低，"
                        "請確認原文或嘗試不同問法。"
                    )

                else:

                    st.success("已找到相關合約段落。")

                for result in results:

                    st.markdown(
                        f"**第 {result['number']} 段｜"
                        f"相似度：{result['score']:.2%}**"
                    )

                    st.info(result["content"])

            else:

                st.warning(
                    "沒有找到相關內容，"
                    "請嘗試更換問題或確認合約文字。"
                )


# ==========================================
# 12. 使用者回饋
# ==========================================

if "chunks" in st.session_state:

    st.header("五、使用者體驗回饋")

    with st.form("feedback_form"):

        rating = st.slider(
            "請為本次使用體驗評分",
            min_value=1,
            max_value=5,
            value=3
        )

        opinion = st.text_area(
            "您對系統有什麼建議？",
            placeholder="請輸入您的意見..."
        )

        submitted = st.form_submit_button("送出回饋")

        if submitted:

            file_exists = os.path.exists("feedback.csv")

            with open(
                "feedback.csv",
                "a",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                writer = csv.writer(file)

                if not file_exists:
                    writer.writerow([
                        "時間",
                        "評分",
                        "使用者建議"
                    ])

                writer.writerow([
                    datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    rating,
                    opinion
                ])

            st.success("感謝您的回饋！")

    if os.path.exists("feedback.csv"):
        with open("feedback.csv", "rb") as file:
            st.download_button(
                label="下載使用者回饋紀錄",
                data=file,
                file_name="feedback.csv",
                mime="text/csv"
            )

# ==========================================
# 13. 系統說明
# ==========================================

st.divider()

st.caption(
    "Privacy & Contract Bot｜智慧合約風險檢查機器人"
)

st.caption(
    "本系統僅提供文字檢索及初步風險提示，"
    "不構成法律意見，也不保證涵蓋所有風險。"
)
