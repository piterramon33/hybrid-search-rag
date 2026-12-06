# Incident Response Runbook

> Sample internal document for a fictional company (Larkspur Systems).

## Severity levels

- **P1**: full outage of a customer-facing product, data loss, or a security breach. Page immediately, 24/7.
- **P2**: major feature degraded for many customers, or a P1 risk within hours. Page during business hours, ticket otherwise.
- **P3**: minor degradation with a workaround. Ticket only, fix within 5 business days.

## Declaring an incident

Anyone can declare an incident by typing `/incident declare` in Slack. The bot creates a channel named `#inc-<date>-<short-name>`, opens a ticket and pages the on-call engineer for the affected service. When in doubt, declare: downgrading later is free.

## Roles

The **incident commander (IC)** coordinates and makes decisions; the IC does not debug. The **communications lead** posts customer updates on the status page every 30 minutes for P1 and every 60 minutes for P2. The **subject matter experts** investigate and fix.

## Escalation

If the on-call engineer does not acknowledge a P1 page within 5 minutes, PagerDuty escalates to the secondary on-call. After 15 minutes without acknowledgement it escalates to the engineering manager of the service, and after 30 minutes to the VP of Engineering.

## After the incident

A blameless postmortem is required for every P1 and P2. The draft is due within 3 business days and is reviewed in the weekly reliability meeting. Action items get an owner and a due date in the ticket tracker.
