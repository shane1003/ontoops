# HermiT reasoner container

Runs HermiT (through owlready2) behind one HTTP endpoint. ontoagent's tbox-verify asks it whether a drafted TBox and ABox are consistent.

- `POST /api/v1/reason`, body N-Triples (`Content-Type: application/n-triples`) → `{"consistent": true}` or `{"consistent": false}`; a HermiT or Java failure is HTTP 500 with the error text as `detail`
- `GET /health`

```bash
docker build -t hermit:local .
docker run -d --name hermit --network host --restart unless-stopped hermit:local
curl -s http://localhost:48673/health
curl -s -H "Content-Type: application/n-triples" --data-binary @ontology.nt http://localhost:48673/api/v1/reason
```

ontoagent reads the address from `HERMIT_ENDPOINT` (default `http://localhost:48673`); an empty value skips the check.
