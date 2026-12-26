'''Read-only interface. Configure libpq service aliases locally.'''
from types import SimpleNamespace
import polars as pl
def connect(db):
    import psycopg
    if db not in ('mimiciv','eicu'):
        raise ValueError('Unknown database')
    return psycopg.connect(service=db,options='-c default_transaction_read_only=on')
audit=SimpleNamespace(connect=connect)
def read(conn, sql, params=None):
    cur=conn.execute(sql,params)
    return pl.DataFrame(cur.fetchall(),schema=[d.name for d in cur.description],orient='row',infer_schema_length=None)
