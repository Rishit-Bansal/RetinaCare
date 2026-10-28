import { DatabaseSync } from 'node:sqlite';
import { describe, expect, it } from 'vitest';
import { transaction } from '../src/db.js';

describe('transaction()', () => {
  it('rolls back and leaves no open transaction even where DatabaseSync#isTransaction does not exist (Node < 22.16)', () => {
    const real = new DatabaseSync(':memory:');
    real.exec('CREATE TABLE t (x INTEGER)');
    // A wrapper without isTransaction, as on Node 22.13-22.15.
    const db = { exec: (sql) => real.exec(sql), prepare: (sql) => real.prepare(sql) };
    expect(() => transaction(db, (d) => {
      d.prepare('INSERT INTO t (x) VALUES (1)').run();
      throw new Error('IMAGE_REPLACED');
    })).toThrow('IMAGE_REPLACED');
    expect(real.prepare('SELECT COUNT(*) AS n FROM t').get().n).toBe(0);
    // A second transaction must start normally (no "cannot start a transaction within a transaction").
    transaction(db, (d) => d.prepare('INSERT INTO t (x) VALUES (2)').run());
    expect(real.prepare('SELECT COUNT(*) AS n FROM t').get().n).toBe(1);
  });
});
