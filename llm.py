from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

def generate_answer(prompt):
    response = llm.invoke(prompt)
    return response.content
