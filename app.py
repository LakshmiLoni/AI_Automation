import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Load dataset
df = pd.read_csv("Pricing.csv")

# Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=api_key
)

st.title("🏠 Real Estate Agentic Bot")
st.write("Ask questions about the housing dataset")

# Dataset preview
with st.expander("Dataset Preview"):
    st.dataframe(df.head())

question = st.text_input("Ask your question")

if question:

    schema = str(df.dtypes)

    prompt = f"""
You are a data analyst.

Dataset columns and types:
{schema}

Write ONLY Python pandas code to answer the question.

Rules:
- Use dataframe name df
- Store the final answer in a variable called result
- Do not include explanations

Question:
{question}
"""

    response = llm.invoke(prompt)
    code = response.content

    try:
        # Clean code block formatting
        code = code.replace("```python", "").replace("```", "").strip()

        # Execution environment
        local_vars = {
            "df": df,
            "pd": pd
        }

        # Execute generated code
        exec(code, {}, local_vars)

        result = local_vars.get("result")

        st.subheader("Result")
        st.write(result)

        # AI Explanation
        summary_prompt = f"Explain this result briefly:\n{result}"
        summary = llm.invoke(summary_prompt)

        st.subheader("Summary")
        st.write(summary.content)

    except Exception as e:
        st.error("Error executing generated code")
        st.write(e)