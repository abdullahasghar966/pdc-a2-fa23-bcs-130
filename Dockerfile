FROM python:3.11-slim
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy flask gunicorn pillow
COPY app/app.py /srv/app.py
COPY model.pt metrics.json /srv/
EXPOSE 8000
CMD ["gunicorn", "-b", "0.0.0.0:8000", "-w", "1", "--threads", "2", "--timeout", "120", "app:app"]
