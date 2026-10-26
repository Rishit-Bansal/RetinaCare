# syntax=docker/dockerfile:1.7
# Backend API (Node 22 + Express + Prisma). Build context: repository root.
#   docker build -f infra/api.Dockerfile -t rop-api .
# The repo layout is kept inside the image (/repo/api, /repo/data, /repo/models) because the API
# resolves STORAGE_DIR, MODEL_CARD_PATH and DEMO_IMAGES_PATH relative to the repo root (api/..).
# Screening support only. Not a diagnosis.

# ---------- build stage: dependencies, Prisma client, TypeScript build ----------
FROM node:22-slim AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /repo/api
COPY api/package.json api/package-lock.json* ./
COPY api/prisma ./prisma
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY api/ ./
RUN npx prisma generate && npm run build

# ---------- runtime stage ----------
FROM node:22-slim AS runtime
# openssl: required by the Prisma query engine on Debian slim images.
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssl ca-certificates \
 && rm -rf /var/lib/apt/lists/*
ENV NODE_ENV=production \
    PORT=4000 \
    STORAGE_DIR=/repo/data/uploads
WORKDIR /repo/api
# Full node_modules are kept: prisma CLI (migrate deploy on start) and tsx (npm run db:seed for `make demo`).
COPY --from=build --chown=node:node /repo/api /repo/api
RUN mkdir -p /repo/data/uploads /repo/models \
 && chown -R node:node /repo/data

USER node
EXPOSE 4000

HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD node -e "fetch('http://127.0.0.1:4000/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

# Apply pending migrations, then start the server (exec so signals reach node).
CMD ["sh", "-c", "npx prisma migrate deploy && exec node dist/index.js"]
