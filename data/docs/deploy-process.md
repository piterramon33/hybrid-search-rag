# Deploy Process

> Sample internal document for a fictional company (Larkspur Systems). Replace this folder with your own docs.

## Overview

All production services are deployed through the `shipit` pipeline. Engineers never deploy from a laptop. A deploy is a promotion of an already-built container image through three environments: `dev`, `staging` and `prod`.

## Deploy windows

Production deploys are allowed Monday to Thursday between 09:00 and 16:00 UTC. Friday deploys need written approval from the on-call engineering manager in the #deploy-approvals channel. During a declared change freeze (end of quarter, Black Friday week) only P1 hotfixes may ship.

## Promotion rules

1. Every merge to `main` builds an image and deploys it to `dev` automatically.
2. Promotion to `staging` requires green integration tests and one approving review.
3. Promotion to `prod` requires the staging canary to stay healthy for 30 minutes. Healthy means error rate below 0.5% and p95 latency within 10% of the previous release.
4. `prod` rollouts are progressive: 5% of traffic, then 25%, then 100%, with a 10 minute bake time between steps.

## Rollback

Any engineer can roll back. Run `shipit rollback <service> --to previous` or press "Revert" in the shipit UI. A rollback skips the bake time and completes in under 3 minutes. After a rollback, open an incident ticket even if customer impact was zero, and link the failing release.

## Feature flags

Risky changes must ship behind a flag in `flagd`. Flags older than 90 days are reported weekly in #flag-cleanup and must be removed or justified by the owning team.
