# syntax=docker/dockerfile:1.7
# Web app: Vite production build served by nginx, which also proxies /api -> api:4000.
# Build context: repository root.   docker build -f infra/web.Dockerfile -t rop-web .
# Screening support only. Not a diagnosis.

# ---------- build stage ----------
FROM node:22-slim AS build
WORKDIR /repo/web
COPY web/package.json web/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

# ---------- runtime stage ----------
FROM nginx:1.27-alpine AS runtime
COPY infra/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /repo/web/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
  CMD wget -q -O /dev/null http://127.0.0.1/healthz || exit 1
