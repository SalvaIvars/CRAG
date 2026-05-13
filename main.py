from graph import app

result = app.invoke({"question": question, "path": []})

print(result["generation"])