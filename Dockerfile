# Dockerfile

# 1. Use an official Python runtime as a parent image
FROM python:3.10-slim

# 2. Set the working directory in the container
WORKDIR /code

# 3. Copy the requirements file and install dependencies
# This is done first to leverage Docker's layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# 4. Copy the rest of your application code into the container
COPY ./app ./app
COPY ./scripts ./scripts
COPY ./data ./data

# 5. Run the data ingestion script to build the vector store
# This is a crucial step! The vector store will be part of the container image.
RUN python scripts/ingest.py

# 6. Expose the port the app runs on
# App Runner and other services often expect port 8080.
EXPOSE 8080

# 7. Define the command to run your application
# Use --host 0.0.0.0 to make it accessible from outside the container.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]