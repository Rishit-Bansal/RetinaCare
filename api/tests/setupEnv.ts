/** Runs before each test file: test mode and the database started by globalSetup. */
process.env.NODE_ENV = 'test';
if (process.env.ROP_TEST_DATABASE_URL) process.env.DATABASE_URL = process.env.ROP_TEST_DATABASE_URL;
