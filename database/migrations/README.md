# Migrations

This project uses a single DDL file (`database/schema/postgres_schema.sql`) applied directly,
since the schema was built once for this portfolio project rather than evolved over multiple
releases. In a real production project, schema changes after the initial release would go here
as sequentially-numbered migration files (e.g. via Alembic or a similar tool), rather than
hand-editing the base schema.
