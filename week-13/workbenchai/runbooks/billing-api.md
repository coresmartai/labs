# billing-api: disk full on readiness probe

- Clear rotated logs under /var/log/billing, then re-check readiness.
- If the disk fills again within an hour, this is not a one-off spike - see logrotate.md.
