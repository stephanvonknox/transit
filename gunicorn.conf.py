"""Gunicorn configuration for production — used by deploy.sh."""
import multiprocessing

# Workers: 2 is safe on a small VPS; increase if CPU-bound workload grows
workers = 2
worker_class = "uvicorn.workers.UvicornWorker"
bind = "0.0.0.0:8000"

# Give analyzers time to finish; matches FastAPI's 60 s timeout + overhead
timeout = 90
keepalive = 5

# Logging
accesslog  = "-"
errorlog   = "-"
loglevel   = "info"

# Graceful restart
graceful_timeout = 30

# Limit request line to prevent oversized headers
limit_request_line   = 8190
limit_request_fields = 100
