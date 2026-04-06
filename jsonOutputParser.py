from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnableLambda
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN"),
    temperature=0.1
)

model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template = PromptTemplate(
    template="""give me the name,age of the frictional person \n  {format_instruction}""",
    input_variables=[],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

#prompt = template.format()
#result = model.invoke(prompt)
#final_result = parser.parse(result.content)

chain = template | model | parser

final_result = chain.invoke({})
print(final_result)
print(type(final_result))