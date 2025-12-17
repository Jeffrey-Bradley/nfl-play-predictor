# Start with a suitable base image (e.g., Python slim)
FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Copy your requirements file and install dependencies first (for layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Note: we will generate the model inside the container by running `python model.py`.
# Do NOT copy large model files into the image; generate them at container start instead.

# Copy the rest of your API code (only Python sources)
# Note: this copies .py files from the build context root into /app
COPY *.py ./

RUN python model.py

# copy any pickle files (plain or gzip-compressed)
# COPY *.pickle.gz ./


EXPOSE 8080

# Define the command to run your API
CMD ["sh", "-c", "uvicorn web:app --host 0.0.0.0 --port 8080"]