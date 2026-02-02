from rag_chain import app
import sys

try:
    print("Running query...")
    result = app.invoke({"question": "What is the price of SmartWatch Pro X?"})
    print("Result:", result)
except Exception as e:
    print("Error:", e)
    import traceback
    traceback.print_exc()
