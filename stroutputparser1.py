from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
    temperature=0.1
)

model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(
    template="""Generate report on this topic {topic}""",
    input_variables=['topic']
)

template2 = PromptTemplate(
    template="Summarize in exactly 5 lines:\n{text}",
    input_variables=['text']
)

parser = StrOutputParser()

chain = (
    template1 | model | parser | template2 | model | parser
)

result = chain.invoke({'topic': 'Supervised Learning'})
print(result)