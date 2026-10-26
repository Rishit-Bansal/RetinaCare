/**
 * Run a command with the API environment applied: loads api/.env (existing variables win) and fills in
 * the validated defaults (e.g. DATABASE_URL=postgresql://rop:rop@localhost:5433/rop), so that
 * `npm run db:migrate` works without any .env file.
 *
 * Usage: tsx scripts/with-env.ts <command> [args...]   e.g. tsx scripts/with-env.ts prisma migrate deploy
 */
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { API_ROOT, loadConfig, loadDotEnv } from '../src/config';

function main(): number {
  const [cmd, ...args] = process.argv.slice(2);
  if (!cmd) {
    console.error('usage: tsx scripts/with-env.ts <command> [args...]');
    return 2;
  }
  loadDotEnv();
  const config = loadConfig();
  const env: NodeJS.ProcessEnv = { ...process.env, DATABASE_URL: config.databaseUrl };
  // Prefer the locally installed binary (node_modules/.bin), e.g. prisma. On Windows the key may be "Path".
  const localBin = path.join(API_ROOT, 'node_modules', '.bin');
  const pathKey = Object.keys(env).find((k) => k.toUpperCase() === 'PATH') ?? 'PATH';
  env[pathKey] = `${localBin}${path.delimiter}${env[pathKey] ?? ''}`;
  const res = spawnSync(cmd, args, { stdio: 'inherit', env, cwd: API_ROOT, shell: process.platform === 'win32' });
  if (res.error) {
    console.error(res.error.message);
    return 1;
  }
  return res.status ?? 1;
}

process.exit(main());
