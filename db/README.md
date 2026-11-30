# Database

The academic records database: 28 tables of synthetic data with deliberate
data-quality traps.

## Files

| File | What it is |
|---|---|
| `schema.sql` | The 28 table definitions. A text file — running it is what creates the tables. |
| `generate.py` | Fills the tables with synthetic data (Faker, fixed seed). *Not written yet.* |
| `rls.sql` | Row-level security policies. Applied in Phase 6 (V5). *Not written yet.* |

## Start the database

PostgreSQL runs in Docker, so nothing is installed on the machine directly.

1. **Start Docker Desktop** and wait for it to say "Engine running".

2. **Start the database container:**

   ```bash
   docker compose up -d
   ```

3. **Create the tables:**

   ```bash
   docker compose exec -T db psql -U academic -d academic < db/schema.sql
   ```

4. **Check it worked** — this should print 28:

   ```bash
   docker compose exec db psql -U academic -d academic -c \
     "SELECT count(*) FROM information_schema.tables WHERE table_schema='public';"
   ```

## Connection details

| Setting | Value |
|---|---|
| Host | `localhost` |
| Port | `5433` |
| Database | `academic` |
| User | `academic` |
| Password | `academic` |

Port 5433 rather than the usual 5432, so this cannot clash with a PostgreSQL
installed directly on the machine later.

Connection string:

```
postgresql://academic:academic@localhost:5433/academic
```

These credentials are deliberately trivial. The database holds only synthetic
data and is never exposed outside the machine.

## Useful commands

```bash
# open a SQL prompt
docker compose exec db psql -U academic -d academic

# list the tables
docker compose exec db psql -U academic -d academic -c "\dt"

# see one table's columns and comments
docker compose exec db psql -U academic -d academic -c "\d+ enrolments"

# stop the database (data is kept)
docker compose down

# wipe everything and start over
docker compose down -v
```

## Rebuilding from scratch

`schema.sql` begins with `DROP SCHEMA public CASCADE`, so re-running it wipes
all tables and recreates them. Safe to run as often as needed while the schema
is still being designed.
