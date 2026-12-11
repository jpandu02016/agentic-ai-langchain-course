"""Session 2 - Example 1: the Runnable interface, with NO language model at all.

Every LangChain building block is a "Runnable": it has invoke, batch, stream
(and async versions). Plain Python functions become Runnables with RunnableLambda.
Run:  python -m course.s2.ex01_runnables
"""
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

add_one = RunnableLambda(lambda x: x + 1)
double = RunnableLambda(lambda x: x * 2)

print("invoke :", add_one.invoke(5))              # 6
print("batch  :", add_one.batch([1, 2, 3]))       # [2, 3, 4]

# The pipe operator | joins Runnables into a sequence (output of left -> input of right).
pipeline = add_one | double
print("pipe   :", pipeline.invoke(5))              # (5 + 1) * 2 = 12
print("type   :", type(pipeline).__name__)         # RunnableSequence

# A plain function in a pipe is converted to a RunnableLambda automatically.
pipeline2 = add_one | (lambda x: f"The answer is {x}")
print("auto   :", pipeline2.invoke(1))

# RunnableParallel runs several Runnables on the SAME input and returns a dict.
both = RunnableParallel(plus_one=add_one, times_two=double)
print("par    :", both.invoke(10))                 # {'plus_one': 11, 'times_two': 20}

# A dict inside a pipe is converted to RunnableParallel automatically.
fanout = add_one | {"original_plus_one": RunnablePassthrough(), "doubled": double}
print("dict   :", fanout.invoke(1))                # {'original_plus_one': 2, 'doubled': 4}

# RunnablePassthrough.assign adds new keys to a dict, keeping the old ones.
enrich = RunnablePassthrough.assign(total=lambda d: d["price"] * d["qty"])
print("assign :", enrich.invoke({"price": 20.0, "qty": 3}))


# Generators can stream: yield pieces one at a time.
def spell_out(word: str):
    for letter in word:
        yield letter.upper() + " "


print("stream :", end=" ")
for piece in RunnableLambda(spell_out).stream("tent"):
    print(piece, end="")
print()

# Every Runnable can describe its own structure as a graph (Mermaid text).
# Paste the output into https://mermaid.live to see the picture.
print("graph  :")
print(fanout.get_graph().draw_mermaid())
