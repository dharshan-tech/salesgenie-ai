
import streamlit as st
import sqlite3
import requests
import pandas as pd
import re
from pathlib import Path
from urllib.parse import quote
from google import genai

# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Sales AI Assistant",
    page_icon="💬",
    layout="wide"
)

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #090919, #171044, #092b46);
    color: #ffffff;
}

/* General text */
.stApp p,
.stApp label,
.stApp li,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #ffffff !important;
}
.stChatInput textarea,
.stTextInput input {
    color: #ffffff !important;
    background-color: #21194a !important;
}

/* Placeholder text */
.stChatInput textarea::placeholder {
    color: #d0c7ff !important;
}

/* Main title */
h1, h2, h3 {
    color: #ffffff !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171044, #102b50);
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid #d8d8d8;
    border-radius: 18px;
    padding: 15px;
    margin-bottom: 12px;
    color: #000000 !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] div,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] li {
    color: #000000 !important;
}
/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7138ff, #00bfff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #ff4ecd, #7138ff);
    color: white;
    border: none;
}

/* Chat input */
[data-testid="stChatInput"] {
    border: 1px solid #8b5cf6;
    border-radius: 15px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(100, 80, 220, 0.18);
    padding: 18px;
    border-radius: 15px;
    border: 1px solid rgba(150, 130, 255, 0.3);
}
/* Database schema readability */
[data-testid="stCodeBlock"],
[data-testid="stCodeBlock"] pre,
[data-testid="stCodeBlock"] code {
    background-color: #21194a !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)


DB_PATH = Path(__file__).parent / "sales_company.db"
MODEL = "gemini-3.5-flash-lite"
OLLAMA_URL = "http://localhost:11434/api/chat"

MAX_ROWS = 200

# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_connection():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    db_uri = "file:" + quote(
        str(DB_PATH.resolve()).replace("\\", "/"),
        safe="/:"
    ) + "?mode=ro"

    conn = sqlite3.connect(
        db_uri,
        uri=True,
        check_same_thread=False
    )

    conn.execute("PRAGMA query_only = ON")

    return conn


# ==================================================
# DATABASE SCHEMA
# ==================================================

def get_schema():

    conn = get_connection()

    try:
        tables = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
        """).fetchall()

        schema = ""

        for table in tables:

            table_name = table[0]

            columns = conn.execute(
                f'PRAGMA table_info("{table_name}")'
            ).fetchall()

            column_names = [
                column[1] for column in columns
            ]

            schema += (
                f"\nTable: {table_name}\n"
                f"Columns: {', '.join(column_names)}\n"
            )

        return schema

    finally:
        conn.close()


# ==================================================
# GEMINI AI CONNECTION
# ==================================================

def ask_ollama(prompt):

    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "temperature": 0.1
        }
    )

    return response.text.strip()

# ==================================================
# GENERATE SQL
# ==================================================

def generate_sql(question):

    schema = get_schema()

    prompt = f"""
You are an expert SQLite database analyst.

DATABASE SCHEMA:
{schema}

IMPORTANT DATABASE RELATIONSHIPS:
- customers.customer_id = orders.customer_id
- employees.employee_id = orders.employee_id
- orders.order_id = order_items.order_id
- products.product_id = order_items.product_id

IMPORTANT COLUMN RULES:
- orders table alias o has NO quantity column.
- orders table alias o has NO unit_price column.
- order_items table alias oi contains quantity and unit_price.
- Always use oi.quantity and oi.unit_price for revenue.
- Never use o.quantity or o.unit_price.
- Use oi as the alias for order_items.
BUSINESS RULES:
- Revenue = SUM(order_items.quantity * order_items.unit_price)
- Completed revenue must filter orders.status = 'Completed'.
- Customer city is customers.city.
- Employee city is employees.city.
- Use only the tables and columns in the schema.
- Do not assume columns that do not exist.

USER QUESTION:
{question}

STRICT RULES:
1. Return exactly one valid SQLite SELECT query.
2. Use oi as the ONLY alias for order_items.
3. Use oi.quantity and oi.unit_price for revenue.
4. Never add an extra closing parenthesis at the end.
5. Never wrap the complete SQL query in parentheses.
6. Never generate INSERT, UPDATE, DELETE, DROP,
   ALTER, CREATE, ATTACH or DETACH.
7. No explanations or Markdown.
8. Use JOINs when necessary.
9. Use appropriate GROUP BY and ORDER BY.
10. For top questions, use LIMIT.
11. Return SQL only.
SQL:
"""

    raw_sql = ask_ollama(prompt)

    return clean_sql(raw_sql)


# ==================================================
# VALIDATE SQL
# ==================================================

def clean_sql(raw_sql):

    sql = raw_sql.strip()

    # Remove Markdown formatting
    sql = re.sub(
        r"```(?:sql)?",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = sql.replace("```", "").strip()

    # Extract SELECT query
    match = re.search(
        r"\b(SELECT|WITH)\b",
        sql,
        re.IGNORECASE
    )

    if not match:
        raise ValueError("AI did not generate a valid SELECT query.")

    sql = sql[match.start():].strip()

    # Remove trailing semicolons and unwanted closing brackets
    sql = sql.rstrip(";").strip()

    while sql.endswith(")"):
        if sql.count(")") > sql.count("("):
            sql = sql[:-1].rstrip()
        else:
            break

    # Block multiple statements
    if ";" in sql:
        raise ValueError("Multiple SQL statements are not allowed.")

    # Block dangerous SQL commands
    forbidden = re.search(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|"
        r"ATTACH|DETACH|REPLACE|VACUUM|PRAGMA)\b",
        sql,
        re.IGNORECASE
    )

    if forbidden:
        raise ValueError("Only read-only SELECT queries are allowed.")

    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise ValueError("Invalid SQL query.")

    return sql

# ==================================================
# EXECUTE DATABASE QUERY
# ==================================================

def execute_sql(sql):

    conn = get_connection()

    try:

        cursor = conn.execute(sql)

        if cursor.description is None:
            raise ValueError(
                "The query did not return a result."
            )

        columns = [
            description[0]
            for description in cursor.description
        ]

        rows = cursor.fetchmany(MAX_ROWS + 1)

        truncated = len(rows) > MAX_ROWS

        rows = rows[:MAX_ROWS]

        result = pd.DataFrame(
            rows,
            columns=columns
        )

        return result, truncated

    finally:
        conn.close()


# ==================================================
# GENERATE NATURAL LANGUAGE ANSWER
# ==================================================

def generate_answer(question, result):

    if result.empty:
        return (
            "I couldn't find any matching records "
            "in the database. Try changing your question."
        )

    data = result.head(30).to_string(index=False)

    prompt = f"""
You are a professional sales analytics AI assistant.

USER QUESTION:
{question}

DATABASE RESULTS:
{data}

INSTRUCTIONS:
1. Answer the user's question directly.
2. Use only the database results provided.
3. Explain important numbers clearly.
4. Use natural, simple English.
5. Format lists and important figures neatly.
6. Never invent information.
7. If there are many records, summarize them.
8. Do not show SQL queries.
9. Do not claim that you performed actions
   that were not performed.

Write the final answer:
"""

    return ask_ollama(prompt)
    
# ==================================================
# AUTOMATIC CHART GENERATION
# ==================================================

def display_chart(result):

    if result.empty:
        return

    numeric_columns = [
        col for col in result.select_dtypes(include="number").columns
        if not re.search(r"(^|_)id($|_)", col.lower())
    ]

    categorical_columns = result.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if numeric_columns and categorical_columns:

        st.subheader("📊 Data Visualization")

        st.bar_chart(
            result,
            x=categorical_columns[0],
            y=numeric_columns[0],
            use_container_width=True
        )


# ==================================================
# GENERATE FOLLOW-UP QUESTIONS
# ==================================================

def generate_suggestions(question, answer):

    prompt = f"""
You are a sales analytics assistant.

Previous question:
{question}

Previous answer:
{answer}

Suggest exactly 3 useful follow-up questions
that the user can ask about the sales database.

Suggestions must:
- Be short and clear.
- Be related to the previous answer.
- Use only available database topics.
- Be written in natural English.
- Be different from the previous question.

Return only the 3 questions, one per line.
Do not use numbers or explanations.
"""

    response = ask_ollama(prompt)

    suggestions = [
        line.strip().lstrip("0123456789.-) ")
        for line in response.splitlines()
        if line.strip()
    ]

    return suggestions[:3]


# ==================================================
# PROCESS USER QUESTION
# ==================================================

def process_question(question):

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🧠"):
        try:

            with st.spinner("AI is analysing your question..."):

                sql = generate_sql(question)
            with st.spinner("Checking the sales database..."):

                result, truncated = execute_sql(sql)

            with st.spinner("Preparing your answer..."):

                answer = generate_answer(
                    question,
                    result
                )

            st.markdown(answer)
            display_chart(result)

            st.caption(
                f"{len(result)} records returned"
            )

            if not result.empty:

                with st.expander("View database results"):

                    st.dataframe(
                        result,
                        use_container_width=True
                    )

            if truncated:
                st.warning(
                    "Showing only the first "
                    f"{MAX_ROWS} records."
                )

            with st.spinner("Preparing follow-up questions..."):

                try:
                    suggestions = generate_suggestions(
                        question,
                        answer
                    )
                except Exception:
                    suggestions = []

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "data": result.to_dict(orient="records"),
                "columns": list(result.columns),
                "suggestions": suggestions,
                "truncated": truncated
            })
        except Exception as e:
            error_message = f"Gemini AI Error: {e}"
            st.error(error_message)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_message
            })

# ==================================================
# MAIN CHATBOT INTERFACE
# ==================================================

st.title("💬 Sales AI Assistant")

st.write(
    "Your intelligent assistant for customer, "
    "employee, product and sales analytics."
)

with st.sidebar:

    st.title("⚙️ Settings")

    st.success("Local AI Connected")

    st.write(f"**AI Model:** {MODEL}")
    st.write("**Database:** sales_company.db")

    st.divider()

    st.subheader("📊 Available Analytics")

    st.markdown("""
    - Customer analytics
    - Employee performance
    - Product performance
    - Order analysis
    - Revenue analytics
    - City-wise analysis
    """)

    st.divider()

    st.subheader("🗄️ Database Schema")

    try:
        st.code(
            get_schema(),
            language=None,
            wrap_lines=True
        )
    except Exception as error:
        st.error(str(error))

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()


# ==================================================
# SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==================================================
# CHAT INPUT AND FOLLOW-UP HANDLING
# ==================================================

question = st.chat_input(
    "Ask about customers, products, orders or revenue..."
)

if st.session_state.pending_question:

    question = st.session_state.pending_question

    st.session_state.pending_question = None


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    process_question(question)


# ==================================================
# DISPLAY CHAT HISTORY
# ==================================================

for index, message in enumerate(st.session_state.messages):

    with st.chat_message(
        message["role"],
        avatar="🤖" if message["role"] == "assistant" else "👤"
    ):
        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and "data" in message
        ):

            if message["data"]:

                with st.expander("View database results"):

                    st.dataframe(
                        pd.DataFrame(
                            message["data"],
                            columns=message["columns"]
                        ),
                        use_container_width=True
                    )

            if message.get("truncated"):
                st.caption(
                    f"Results limited to {MAX_ROWS} rows."
                )

            suggestions = message.get(
                "suggestions",
                []
            )

            if suggestions:

                st.markdown("**💡 Suggested follow-up questions**")

                for suggestion_index, suggestion in enumerate(suggestions):

                    if st.button(
                        suggestion,
                        key=f"suggestion_{index}_{suggestion_index}",
                        use_container_width=True
                    ):

                        st.session_state.pending_question = suggestion
                        st.rerun()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Powered by Python • SQLite • Streamlit • Ollama"
)
