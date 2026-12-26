#!/usr/bin/env sh
# Block a model deployment when the site's recent data are not fit for purpose.
set -e
dhmaudit run fhir --root ./site42_bulk_export --out audit_site42 --site-id site42
dhmaudit gate audit_site42 --profile ai_risk_prediction --min-verdict conditional
echo "Data readiness gate passed"
