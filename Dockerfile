
# 1.Python runtime as a parent image
FROM python:3.10-slim

# 2. Set the working directory in the container
WORKDIR /code

# 3. Copy the requirements file and install dependencies
# This is done first to leverage Docker's layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 4. Copy the files
COPY ./app ./app
COPY ./scripts ./scripts
COPY ./data ./data

# 5. Run the data ingestion script to build the vector store
RUN python scripts/ingest.py

# 6. Expose the port the app runs on
# App Runner and other services often expect port 8080.
EXPOSE 8080

# 7. command to run application
# --host 0.0.0.0 to make it accessible from outside the container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]