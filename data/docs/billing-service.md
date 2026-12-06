# Billing Ledger Service (svc-billing-ledger)

> Sample internal document for a fictional company (Larkspur Systems).

## What it does

`svc-billing-ledger` records every charge, refund and credit as an append-only ledger entry. Invoices are computed from the ledger nightly at 02:00 UTC. The service is owned by the Payments team; its on-call rotation is `payments-primary`.

## Rate limits

Internal callers are limited to 200 requests per second per service account, with bursts up to 400. Requests over the limit receive HTTP 429 with a `Retry-After` header. Batch jobs must use the `/v2/entries:batch` endpoint, which accepts up to 500 entries per call.

## Error codes

- **ERR-4031**: the ledger entry's currency does not match the account's billing currency. Convert the amount upstream; the ledger never converts currencies.
- **ERR-4090**: duplicate idempotency key. The original entry was already recorded; treat this as success and do not retry with a new key.
- **ERR-5002**: the ledger database is in read-only failover mode. Retry with exponential backoff, starting at 2 seconds, for up to 10 minutes.

## Data retention

Ledger entries are kept for 10 years to meet financial audit requirements. Entries are never deleted; corrections are made with reversing entries.
