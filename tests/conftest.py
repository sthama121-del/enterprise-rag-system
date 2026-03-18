"""
tests/conftest.py — Shared Test Fixtures
=========================================
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_telecom_doc():
    return """# Databricks ETL Pipeline Troubleshooting Guide

## Overview
This runbook describes procedures for diagnosing failures in the
Databricks ETL pipeline used for telecom billing batch jobs.

## Timeout Errors
When the billing batch job exceeds the configured timeout (default: 4 hours),
the pipeline terminates with error code ERR_BILLING_TIMEOUT_4503.

Steps to resolve:
1. Check cluster utilisation in Databricks workspace
2. Review job run history for recent changes
3. Scale up cluster if data volume has increased
4. Contact infrastructure team if scaling doesn't resolve

## Schema Errors
The ETL pipeline expects CDR files in CSV format.
Error codes:
- ERR_SCHEMA_MISMATCH: Column names don't match expected schema
- ERR_DATATYPE_INVALID: Data type mismatch
- ERR_NULL_KEY: Primary key field is null

## Escalation
- Tier 1: NOC team (24/7)
- Tier 2: Data Engineering (business hours)
- Tier 3: Platform Engineering (on-call)
"""


@pytest.fixture
def sample_finance_doc():
    return """# Credit Card Payment Policy

## Payment Due Dates
Customers must pay their minimum payment by the statement due date each month.
The due date is printed on the monthly statement.

## Late Payment Consequences
If a customer misses a payment:
1. A late fee of $29 is assessed (first occurrence)
2. A late fee of $40 is assessed (subsequent occurrences within 6 billing cycles)
3. The promotional APR may be revoked if payment is 60+ days late
4. The account may be reported to credit bureaus after 30 days past due

## Grace Period
Customers have a 25-day grace period from statement closing date.
No interest is charged on purchases if the full balance is paid by the due date.

## Payment Methods
- Online banking portal
- Mobile application
- Phone payment (1-800-XXX-XXXX)
- Mail (allow 7-10 business days for processing)

## Hardship Program
Customers experiencing financial difficulty may qualify for:
- Reduced minimum payment
- Temporary interest rate reduction
- Payment deferral (up to 3 months)
Contact customer service at 1-800-XXX-XXXX to inquire.
"""
