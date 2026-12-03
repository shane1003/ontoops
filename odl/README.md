# ODL converter container

Wraps the opendataloader-pdf JAR behind one HTTP endpoint.

- `POST /api/v1/parser-odl`, multipart field `file` (PDF) → ODL JSON body
- `GET /health`

```bash
docker build -t odl:local .
docker run -d --name odl --network host --restart unless-stopped odl:local
curl -s http://localhost:48672/health
curl -s -F "file=@/path/to/document.pdf" http://localhost:48672/api/v1/parser-odl -o odl.json
```

Timeout 120s and JVM heap 1g are constants in `server.py`.
