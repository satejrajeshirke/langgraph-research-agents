FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY research_agents ./research_agents
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "research_agents.app:api", "--host", "0.0.0.0", "--port", "8000"]
