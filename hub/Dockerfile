FROM python:3.12-slim

# Folder inside container where our blob code lives
WORKDIR /app/blob

# Copy everything from the host blob folder into /app/blob
# (Assumes your host blob folder is ./blob relative to this Dockerfile)
COPY blob/ .

# If you have dependencies, you could add:
# COPY blob/requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# Start the watcher robot by default
CMD ["python3", "watcher.py"]
