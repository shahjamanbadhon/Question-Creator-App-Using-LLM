import os
import csv
import uvicorn
import aiofiles
from fastapi import FastAPI, Form, Request, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.concurrency import run_in_threadpool

from src.helper import llm_pipeline

app = FastAPI(title="Question Creator App")

# Static files and Templates setup
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request=request, 
        name="index.html"
    )


@app.post("/upload")
async def upload_pdf(pdf_file: UploadFile = File(...)):
    base_folder = 'static/docs'
    os.makedirs(base_folder, exist_ok=True)
    
    pdf_filename = os.path.join(base_folder, pdf_file.filename)

    # Efficient chunked streaming for file saving
    async with aiofiles.open(pdf_filename, 'wb') as f:
        while chunk := await pdf_file.read(1024 * 1024):  # 1MB chunks
            await f.write(chunk)
 
    return JSONResponse(content={"msg": "success", "pdf_filename": pdf_filename})


def get_csv(file_path: str) -> str:
    """Heavy synchronous task processing LLM calls and saving to CSV."""
    answer_generation_chain, ques_list = llm_pipeline(file_path)
    base_folder = 'static/output'
    os.makedirs(base_folder, exist_ok=True)
    
    output_file = os.path.join(base_folder, "QA.csv")
    
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(["Question", "Answer"])

        for question in ques_list:
            print("Question: ", question)
            
            res = answer_generation_chain.invoke({"query": question})
            answer = res.get("result", res) if isinstance(res, dict) else res
            
            print("Answer: ", answer)
            print("-" * 50 + "\n\n")

            csv_writer.writerow([question, answer])
            
    return output_file


@app.post("/analyze")
async def analyze_pdf(pdf_filename: str = Form(...)):
    # Run heavy blocking LLM pipeline in a background thread pool to prevent blocking Event Loop
    output_file = await run_in_threadpool(get_csv, pdf_filename)
    return JSONResponse(content={"output_file": output_file})


if __name__ == "__main__":
    uvicorn.run("app:app", host='0.0.0.0', port=8080, reload=True)