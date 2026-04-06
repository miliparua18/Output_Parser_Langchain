from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from typing import TypedDict, Annotated, Optional
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)

#1st prompt -> detailed report

template1 = PromptTemplate(
    template="give a detailed report on  {topic}",
    input_variables=['topic']

)
#2nd prompt -> summary 
template2 = PromptTemplate(
    template="give me a  5 line summary on  {text}",
    input_variables=['text']
)


prompt1 = template1.invoke({'topic': 'Black hole'})
result = model.invoke(prompt1)
prompt2 = template2.invoke({'text': result.content})


result1 = model.invoke(prompt2)


print(result1.content)