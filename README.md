# Freight Broker Fraud Detection (Double Brokering)

## Problem
A small freight brokerage loses months of profit to double‑brokering scams: fraudsters pose as carriers, accept loads, then repost to real truckers at lower rates. The broker ends up paying twice, while insurers raise bonding costs.

## Solution
We built an XGBoost model that scores carriers before load assignment using features: MC age, power units, payment terms, email domain, location consistency, FMCSA complaints, load acceptance hour, and turnaround time. The model flags high‑risk carriers with 85% recall, enabling pre‑emptive screening and saving thousands per incident.# Freight-Broker-Fraud-Detection-Suite
