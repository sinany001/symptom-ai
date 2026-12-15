# SymptomAI frontend

React + Vite client for the SymptomAI API. See the main [README](../README.md) for setup.

```bash
cp .env.example .env   # VITE_API_URL=http://127.0.0.1:8000
npm ci
npm run dev            # http://localhost:5173
npm test               # Vitest unit tests
npm run lint
npm run build
```

- `src/api.js`: fetch wrapper, error formatting, password rules
- `src/App.jsx`: login/registration, symptom analysis, AI summary, history
