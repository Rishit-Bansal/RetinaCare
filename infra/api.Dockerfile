# syntax=docker/dockerfile:1.7
# Backend API (Node 22 + Express, plain JavaScript, SQLite via the built-in node:sqlite). Build context: repository root.
#   docker build -f infra/api.Dockerfile -t rop-api .
# The repo layout is kept inside the image (/repo/api, /repo/data, /repo/models) because the API
# resolves DATABASE_FILE, STORAGE_DIR, MODEL_CARD_PATH and DEMO_IMAGES_PATH relative to the repo root (api/..).
# Screening support only. Not a diagnosis.
FROM node:22-slim
ENV NODE_ENV=production \
    PORT=4000 \
    DATABASE_FILE=/repo/data/db/app.sqlite \
    STORAGE_DIR=/repo/data/uploads
WORKDIR /repo/api
COPY api/package.json api/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --omit=dev; else npm install --omit=dev; fi
COPY api/ ./
RUN mkdir -p /repo/data/db /repo/data/uploads /repo/models \
 && chown -R node:node /repo/data

USER node
EXPOSE 4000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD node -e "fetch('http://127.0.0.1:4000/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

# Create the database tables if needed, then start the server (exec so signals reach node).
CMD ["sh", "-c", "npm run db:migrate && exec node --disable-warning=ExperimentalWarning src/index.js"]
