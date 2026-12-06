# Engineering Onboarding

> Sample internal document for a fictional company (Larkspur Systems).

## First week

On day one you receive a laptop, an SSO account and access to Slack and the code host. Your manager assigns an onboarding buddy who answers questions during your first 30 days. By the end of week one you should have shipped one small change to `dev` through the normal pipeline.

## Access requests

Production access is not granted by default. Request it in the access portal under "prod-readonly" after you complete the security training module. Write access to production databases requires a second approval from the data platform team and expires after 8 hours.

## On-call

New engineers shadow two on-call shifts before joining a rotation. Shifts last one week, Monday 10:00 to Monday 10:00 local time. On-call engineers receive a stipend and a day off after any week with more than three overnight pages.

## Development environment

Use the `devbox` CLI to create a cloud development environment: `devbox up <repo>`. Devboxes shut down after 2 hours of inactivity to save cost. Local Docker setups are allowed but not supported by the platform team.
