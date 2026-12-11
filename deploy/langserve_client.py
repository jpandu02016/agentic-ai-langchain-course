"""Call the LangServe server as if the chain were local (RemoteRunnable)."""
from langserve import RemoteRunnable

rag = RemoteRunnable("http://localhost:8001/rag/")
print(rag.invoke("How long is the tent warranty?"))
for chunk in rag.stream("What does Trail Club membership cost?"):
    print(chunk, end="", flush=True)
print()
