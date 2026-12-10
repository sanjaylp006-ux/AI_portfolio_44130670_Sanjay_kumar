import streamlit as st
import pandas as pd
import json
import os
from pathlib import Path
from groq import Groq

# --------------------------------
# 1. Page settings
# --------------------------------

st.set_page_config(
    page_title="Sales Data Q&A Chatbot",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Data Q&A Chatbot")
st.write("Ask questions about your sales data in simple English.")

# --------------------------------
# 2. Get Groq API key safely
# --------------------------------

try:
    api_key = st.secrets.get("GROQ_API_KEY")
except Exception:
    api_key = None

if not api_key:
    api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Please check your secrets.toml file.")
    st.stop()

client = Groq(api_key=api_key)

# --------------------------------
# 3. Load sales data
# --------------------------------

required_columns = [
    "order_id",
    "order_date",
    "region",
    "product_category",
    "units",
    "unit_price",
    "salesperson"
]

uploaded_file = st.file_uploader(
    "Upload your sales CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    csv_path = Path("data/sales_transactions.csv")

    if not csv_path.exists():
        st.warning("Please upload your sales_transactions.csv file.")
        st.stop()

    df = pd.read_csv(csv_path)

# --------------------------------
# 4. Validate the dataset
# --------------------------------

if df.empty:
    st.error("The uploaded CSV file is empty.")
    st.stop()

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

df["order_date"] = pd.to_datetime(
    df["order_date"],
    errors="coerce"
)

df["units"] = pd.to_numeric(
    df["units"],
    errors="coerce"
)

df["unit_price"] = pd.to_numeric(
    df["unit_price"],
    errors="coerce"
)

df["revenue"] = df["units"] * df["unit_price"]

st.success(f"Successfully loaded {len(df)} sales records.")

st.subheader("Sales Data Preview")
st.dataframe(df.head(10), use_container_width=True)

# --------------------------------
# 5. Read the AI instructions
# --------------------------------

prompt_path = Path("prompts/query_prompt.txt")

if prompt_path.exists():
    with open(prompt_path, "r", encoding="utf-8") as file:
        system_prompt = file.read()
else:
    system_prompt = (
        "Convert the user's sales question into a valid JSON query plan. "
        "Return JSON only."
    )

# --------------------------------
# 6. Convert question into JSON
# --------------------------------

def get_query_plan(question):

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0
    )

    answer = response.choices[0].message.content

    # Extract JSON if the AI adds extra formatting
    start = answer.find("{")
    end = answer.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI did not return valid JSON.")

    return json.loads(answer[start:end + 1])

# --------------------------------
# 7. Calculate the answer using Pandas
# --------------------------------

def calculate_answer(data, plan):

    if plan.get("unavailable") is True:
        return None, None

    result = data.copy()

    # Apply filters
    filters = plan.get("filters") or {}

    for column, condition in filters.items():

        if column not in result.columns:
            raise ValueError(f"Unknown column: {column}")

        if isinstance(condition, dict):

            for operator, value in condition.items():

                if operator == "gt":
                    result = result[result[column] > value]

                elif operator == "gte":
                    result = result[result[column] >= value]

                elif operator == "lt":
                    result = result[result[column] < value]

                elif operator == "lte":
                    result = result[result[column] <= value]

                elif operator == "eq":
                    result = result[result[column] == value]

                elif operator == "contains":
                    result = result[
                        result[column].astype(str).str.contains(
                            str(value), case=False, na=False
                        )
                    ]

        else:
            result = result[
                result[column].astype(str).str.lower()
                == str(condition).lower()
            ]

    operation = plan.get("operation")
    column = plan.get("column")

    if column is not None and column not in result.columns:
        raise ValueError(f"Unknown column: {column}")

    if operation == "sum":
        answer = result[column].sum()

    elif operation == "average":
        answer = result[column].mean()

    elif operation == "count":
        answer = len(result)

    elif operation == "maximum":
        answer = result[column].max()

    elif operation == "minimum":
        answer = result[column].min()

    elif operation == "filter":
        answer = f"{len(result)} matching records"

    elif operation == "group_by":

        group_column = plan.get("group_by")

        if group_column not in result.columns:
            raise ValueError("Invalid group_by column.")

        if column:
            result = (
                result.groupby(group_column)[column]
                .sum()
                .reset_index()
            )
        else:
            result = (
                result.groupby(group_column)
                .size()
                .reset_index(name="count")
            )

        answer = "Grouped results"

    else:
        raise ValueError("Unsupported operation.")

    # Apply sorting when requested
    sort_order = plan.get("sort_order")

    if sort_order in ["ascending", "descending"]:

        if operation == "group_by":
            sort_column = column if column else "count"
        else:
            sort_column = column

        if sort_column and sort_column in result.columns:
            result = result.sort_values(
                by=sort_column,
                ascending=(sort_order == "ascending")
            )

    # Apply result limit
    limit = plan.get("limit")

    if isinstance(limit, int) and 0 < limit <= 100:
        result = result.head(limit)

    return answer, result

# --------------------------------
# 8. Ask AI to explain the result
# --------------------------------

def explain_result(question, plan, answer, result):

    if isinstance(answer, (int, float)):
        answer_text = str(round(float(answer), 2))
    else:
        answer_text = str(answer)

    if result is not None:
        result_text = result.head(10).to_string(index=False)
    else:
        result_text = "No result table."

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful sales assistant. Explain the "
                    "provided Pandas result in 1 or 2 simple sentences. "
                    "Do not change or invent any numbers. Then suggest "
                    "exactly 2 useful follow-up questions."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Manager's question: {question}\n"
                    f"Computed answer: {answer_text}\n"
                    f"Result preview:\n{result_text}\n"
                    "Explain this result and suggest 2 follow-up questions."
                )
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content

# --------------------------------
# 9. Chat interface
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your sales data...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Understanding your question..."):

                plan = get_query_plan(question)

                st.subheader("AI Query Plan")
                st.json(plan)

                answer, result = calculate_answer(df, plan)

                if plan.get("unavailable") is True:
                    explanation = (
                        "This data does not contain that information."
                    )

                elif result is not None and result.empty:
                    explanation = (
                        "No matching sales records were found."
                    )

                else:
                    explanation = explain_result(
                        question, plan, answer, result
                    )

                st.markdown(explanation)

                if result is not None:
                    st.subheader("Calculated Result")
                    st.dataframe(
                        result,
                        use_container_width=True
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": explanation
                })

        except Exception as error:
            st.error(f"Something went wrong: {error}")

# --------------------------------
# 10. Responsible AI note
# --------------------------------

st.divider()

st.caption(
    "Responsible AI: All sales calculations are performed using "
    "Pandas. AI does not guess sales numbers. Do not upload "
    "personal or confidential data."
)