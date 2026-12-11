FROM python:3.12-slim AS model
WORKDIR /app
COPY requirements.txt churn.py ./
COPY serving/export_model.py ./serving/
RUN pip install --no-cache-dir -r requirements.txt && python serving/export_model.py

FROM golang:1.26.12-bookworm AS go-build
WORKDIR /src
COPY serving/go/go.mod ./
COPY serving/go/*.go ./
RUN CGO_ENABLED=0 go build -trimpath -o /churn-go .

FROM scratch
COPY --from=model /app/serving/generated/model.json /model.json
COPY --from=go-build /churn-go /churn-go
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/churn-go", "--addr", "0.0.0.0:8080", "--model", "/model.json"]
