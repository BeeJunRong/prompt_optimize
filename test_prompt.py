from langchain_core.language_models.fake import FakeListLLM
from langchain.prompts import PromptTemplate
from reflector import Reflector, ReflectorConfig
reflector = Reflector(llm=FakeListLLM(responses=["[PASS]"]))
try:
    print(reflector.reflect("Q", "A"))
except Exception as e:
    print("ERROR:", e)
