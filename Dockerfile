FROM pytorch/pytorch:latest

COPY ./app /app

WORKDIR /app

RUN /bin/bash -c "pip install uv"
RUN /bin/bash -c "uv sync"

CMD ["tail", "-f", "/dev/null"]
